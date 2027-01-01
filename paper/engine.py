"""模拟交易引擎：前向逐日推进的纸面账户。

与回测的区别：回测是历史区间的净值模拟；模拟盘是从某一天（默认最新数据日）
开始建立真实账簿（份额、现金、交易流水、成本），之后每来一天新行情就推进一天，
调仓周期最后一个交易日收盘出信号，下一交易日收盘成交，只按整数股成交，两次成交间股数不变，分红记入现金。
QQQ 对照沿用账簿的无费买入持有基准，不从基准收益扣除建仓成本。

另外提供 replay()：用同一引擎从任意历史日期推进到今天，用于立刻看到
「如果半年前/一年前开始按这套策略做，到今天会是什么结果」。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

import config as cfg
from data import store as data_store, universe
from data.store import Panel
from execution import cash_dividends, rebalance_shares
from runner import default_params
from strategies import SPECS, run_strategy
from strategies.base import Context, rebalance_dates
from . import store as pstore


def _params(conf: Dict) -> Dict:
    return {**default_params(conf["strategy_key"]), "rebalance_freq": conf["rebalance_freq"],
            **(conf.get("overrides") or {})}


def signal_weights(panel: Panel, conf: Dict) -> pd.DataFrame:
    """只生成已确认的期末信号；面板尾行可能仍在当前调仓周期中。"""
    params = _params(conf)
    confirmed = rebalance_dates(panel.dates, params["rebalance_freq"])[:-1]
    ctx = Context(panel=panel, params=params, universe=universe.full_universe(),
                  rebalance_dates=confirmed)
    return run_strategy(conf["strategy_key"], ctx).weights


def _price(panel: Panel, ticker: str, date: pd.Timestamp) -> float:
    """未复权收盘价；分红另行记入现金。"""
    if ticker not in panel.close.columns:
        return np.nan
    v = panel.close[ticker].loc[:date]
    v = v.where(np.isfinite(v) & (v > 0)).ffill()
    if not len(v) or not np.isfinite(v.iloc[-1]):
        return np.nan
    return float(v.iloc[-1])


def _monthly_flow(state: Dict, date: pd.Timestamp, prev: Optional[pd.Timestamp]) -> float:
    """起始月不追加；从次月起，每月首个交易日收盘前入金。"""
    amount = float(state.get("monthly_contribution", 0) or 0)
    if amount <= 0 or prev is None:
        return 0.0
    month = date.to_period("M")
    if month == pd.Timestamp(state["start_date"]).to_period("M") \
            or month == prev.to_period("M"):
        return 0.0
    return amount


def create_state(conf: Dict, panel: Panel, start_date: Optional[str] = None) -> Dict:
    start = pd.Timestamp(start_date or conf.get("start_date") or panel.last_date)
    if start not in panel.dates:
        earlier = panel.dates[panel.dates <= start]
        if not len(earlier):
            raise ValueError("起始日期早于可用行情")
        start = earlier[-1]
    capital = float(conf["initial_capital"])
    contribution = float(conf.get("monthly_contribution", 0) or 0)
    if not np.isfinite(contribution) or contribution < 0:
        raise ValueError("每月追加金额必须为非负有限数值")
    shares: Dict[str, float] = {}
    cash = capital

    def open_position(ticker: str, weight: float) -> None:
        """起始持仓同样取整数股，买不满的部分留作现金。"""
        nonlocal cash
        px = _price(panel, ticker, start)
        if np.isfinite(px) and px > 0:
            n = float(np.floor(capital * weight / px + 1e-9))
            if n > 0:
                shares[ticker] = n
                cash -= n * px

    mode = conf.get("initial_mode", "current_holdings")
    if mode == "current_holdings":
        for t, w in cfg.CURRENT_HOLDINGS.items():
            open_position(t, float(w))
    elif mode == "strategy":
        # 用截至 start 的最近一个「已确认」调仓信号构造起始持仓，只用 <= start 的数据。
        sub = Panel(*(df.loc[:start] for df in (panel.adj_close, panel.close, panel.volume)))
        try:
            sig = signal_weights(sub, conf)
        except Exception:  # noqa: BLE001  历史不足或策略异常时退化为全现金起步
            sig = None
        if sig is not None and len(sig):
            for t, w in sig.iloc[-1].items():
                if not np.isfinite(w) or w <= 0:
                    continue
                open_position(str(t), float(w))
    cash = max(float(cash), 0.0)
    base_prices = {t: _price(panel, t, start) for t in shares}

    state = {
        "strategy_key": conf["strategy_key"],
        "rebalance_freq": conf["rebalance_freq"],
        "initial_capital": capital,
        "initial_mode": conf.get("initial_mode", "current_holdings"),
        "monthly_contribution": contribution,
        "contributions": 0.0, "contribution_log": [],
        "units": capital, "qqq_units": capital, "hold_units": capital,
        "start_date": str(start.date()),
        "last_date": str(start.date()),
        "cash": float(cash),
        "shares": shares,
        "initial_shares": dict(shares),
        "initial_cash": float(cash),
        "dividends": 0.0, "hold_dividends": 0.0,
        "qqq_unit": 1.0,  # QQQ 对照的累计净值（分红再投），逐日连乘，不受复权价重算影响
        "overrides": dict(conf.get("overrides") or {}),
        "base_prices": base_prices,
        "nav_history": [{"date": str(start.date()), "nav": capital, "cash": cash,
                         "qqq": capital, "hold": capital, "cost": 0.0,
                         "twr": capital, "qqq_twr": capital, "hold_twr": capital}],
        "trades": [],
    }
    return state


def _trade(state: Dict, prices: pd.Series, weights: pd.Series, date: pd.Timestamp,
           signal_date: pd.Timestamp, params: Dict) -> float:
    shares = state["shares"]
    held = pd.Series(shares, dtype=float).reindex(prices.index, fill_value=0.0)
    w = weights.reindex(prices.index, fill_value=0.0).fillna(0.0)
    valid = np.isfinite(prices) & (prices > 0)
    if not valid[held.ne(0) | w.ne(0)].all() or shares.keys() - set(prices.index):
        return 0.0  # 本期有必要标的缺收盘价，不用陈旧估值成交
    px = prices[valid]
    fee = float(params.get("fee_per_order", cfg.FEE_PER_ORDER))
    commission = float(params.get("commission", cfg.COMMISSION))
    slippage = float(params.get("slippage", cfg.SLIPPAGE))
    if not np.isfinite([commission, slippage]).all() or min(commission, slippage) < 0:
        raise ValueError("佣金与滑点必须为非负有限数值")
    post, cash, order = rebalance_shares(
        held[valid].to_numpy(), px.to_numpy(), state["cash"], w[valid].to_numpy(),
        fee_per_order=fee, rate=commission + slippage, band=float(params.get("rebalance_band", 0)),
    )
    cost = 0.0
    for i in np.flatnonzero(order):
        t, price = px.index[i], float(px.iloc[i])
        amount = float(order[i]) * price
        if post[i] == 0:
            shares.pop(t, None)
        else:
            shares[t] = float(post[i])
        prop, slip = abs(amount) * commission, abs(amount) * slippage
        cost += fee + prop + slip
        state["trades"].append({
            "date": str(date.date()), "signal_date": str(signal_date.date()), "ticker": t,
            "side": "买入" if amount > 0 else "卖出", "shares": abs(float(order[i])),
            "price": price, "amount": amount, "fee_usd": fee,
            "proportional_fee_usd": prop, "slippage_usd": slip,
        })
    state["cash"] = cash
    return cost


def step(state: Dict, panel: Panel, date: pd.Timestamp, sig: pd.DataFrame,
         dividends: pd.DataFrame) -> None:
    """分红入账并按当天收盘价估值；月首入金后只执行上一交易日的已确认期末信号。"""
    row = panel.close.loc[date]
    cache: Dict[str, float] = {}

    def px_of(t: str) -> float:
        if t not in cache:
            v = row.get(t, np.nan)
            if not np.isfinite(v) or v <= 0:
                v = _price(panel, t, date)
            cache[t] = float(v) if np.isfinite(v) else np.nan
        return cache[t]

    def pv(shares: Dict[str, float]) -> float:
        return sum(sh * px_of(t) for t, sh in shares.items() if np.isfinite(px_of(t)))

    def unit_of(name: str) -> Optional[float]:
        if name == "qqq":
            return state["qqq_unit"]
        return (pv(state["initial_shares"]) + state["initial_cash"]
                + state["hold_dividends"]) / state["initial_capital"]

    pos = panel.dates.get_loc(date)
    prev = panel.dates[pos - 1] if pos > 0 else None
    per_share = dividends.loc[date]
    received = sum(n * float(per_share.get(t, 0.0)) for t, n in state["shares"].items())
    state["cash"] = max(0.0, state["cash"] + received)
    state["dividends"] += received
    state["hold_dividends"] += sum(n * float(per_share.get(t, 0.0))
                                   for t, n in state["initial_shares"].items())
    if prev is not None:
        growth = panel.adj_close["QQQ"].loc[date] / panel.adj_close["QQQ"].loc[prev]
        if np.isfinite(growth) and growth > 0:
            state["qqq_unit"] *= float(growth)
    flow = _monthly_flow(state, date, prev)
    if flow:
        nav_pre = pv(state["shares"]) + state["cash"]
        qu, hu = unit_of("qqq"), unit_of("hold")
        if nav_pre > 0 and qu and qu > 0 and hu and hu > 0:
            # 按入金前单位净值增加份额：收益率不受外部现金流影响，对照同额入金
            state["contribution_log"].append({
                "date": str(date.date()), "amount": flow,
                "nav_before": round(nav_pre, 2),
                "unit_nav": round(nav_pre / state["units"], 6),
            })
            state["units"] += flow / (nav_pre / state["units"])
            state["qqq_units"] += flow / qu
            state["hold_units"] += flow / hu
            state["cash"] += flow
            state["contributions"] += flow

    cost = 0.0
    if prev is not None and prev in sig.index:
        params = _params(state)
        if len(rebalance_dates(panel.dates[pos - 1:pos + 1], params["rebalance_freq"])) == 2:
            cost = _trade(state, row, sig.loc[prev], date, prev, params)

    nav = pv(state["shares"]) + state["cash"]
    qqq_nav = state["qqq_units"] * unit_of("qqq")
    hold_nav = state["hold_units"] * unit_of("hold")
    twr = nav / state["units"] * state["initial_capital"]
    qqq_twr = qqq_nav / state["qqq_units"] * state["initial_capital"]
    hold_twr = hold_nav / state["hold_units"] * state["initial_capital"]
    state["nav_history"].append({
        "date": str(date.date()), "nav": round(nav, 2), "cash": round(state["cash"], 2),
        "qqq": round(qqq_nav, 2), "hold": round(hold_nav, 2), "cost": cost,
        "twr": round(twr, 2), "qqq_twr": round(qqq_twr, 2), "hold_twr": round(hold_twr, 2),
    })
    state["last_date"] = str(date.date())


def advance(state: Dict, panel: Panel, end_date: Optional[str] = None,
            persist: bool = True, sig: Optional[pd.DataFrame] = None) -> Dict:
    """从 last_date 之后逐日推进到最新（或 end_date）。"""
    state.setdefault("contributions", 0.0)
    state.setdefault("contribution_log", [])
    state.setdefault("units", float(state["initial_capital"]))
    state.setdefault("qqq_units", float(state["initial_capital"]))
    state.setdefault("hold_units", float(state["initial_capital"]))
    sig = sig if sig is not None else signal_weights(panel, state)
    dates = panel.dates[panel.dates > pd.Timestamp(state["last_date"])]
    if end_date:
        dates = dates[dates <= pd.Timestamp(end_date)]
    dividends = cash_dividends(panel.adj_close, panel.close)
    for d in dates:
        step(state, panel, d, sig, dividends)
    if persist:
        pstore.save_state(state)
    return {"advanced_days": int(len(dates)), "last_date": state["last_date"],
            "summary": summary(state)}


def advance_to_latest(panel: Optional[Panel] = None,
                      conf: Optional[Dict] = None) -> Dict:
    """每日更新入口：加载（或新建）模拟盘，推进到最新行情日。"""
    panel = panel or data_store.load_panel()
    conf = conf or pstore.load_config()
    if conf["strategy_key"] not in SPECS:
        raise ValueError("模拟盘策略已下架；历史账簿未修改，请先选择保留的策略并重建模拟盘。")
    state = pstore.load_state()
    created = False
    if state is None or state.get("strategy_key") != conf["strategy_key"] \
            or state.get("rebalance_freq") != conf["rebalance_freq"]:
        state = create_state(conf, panel)
        pstore.save_config(conf)
        pstore.save_state(state)
        created = True
    else:
        # 月供改动不重建账户：从下一个月首开始生效，历史账簿保持不变
        amount = float(conf.get("monthly_contribution", 0) or 0)
        if amount != float(state.get("monthly_contribution", 0) or 0):
            state["monthly_contribution"] = amount
            pstore.save_state(state)
    out = advance(state, panel)
    out["created"] = created
    return out


def replay(conf: Dict, start_date: str, end_date: Optional[str] = None,
           panel: Optional[Panel] = None) -> Tuple[Dict, pd.DataFrame]:
    """历史回放：从 start_date 推进到 end_date（默认最新数据日），不写入真实模拟盘。

    conf 里的 monthly_contribution 可设定每月追加金额：起始月不追加，从次月起月首入金。
    """
    panel = panel or data_store.load_panel()
    if end_date and pd.Timestamp(end_date) < pd.Timestamp(start_date):
        raise ValueError("回放终点不能早于回放起点")
    if end_date:
        cutoff = pd.Timestamp(end_date)
        if cutoff < panel.dates[0]:
            raise ValueError("回放终点早于可用行情")
        panel = Panel(*(df.loc[:cutoff] for df in
                        (panel.adj_close, panel.close, panel.volume)))
    state = create_state(conf, panel, start_date=start_date)
    if end_date and pd.Timestamp(end_date) < pd.Timestamp(state["start_date"]):
        raise ValueError("回放终点不能早于回放起点")
    # 用截止面板生成信号：截止日所在周期视为未完成，不产生临时期末信号成交。
    sig = signal_weights(panel, conf)
    advance(state, panel, end_date=end_date, persist=False, sig=sig)
    return state, pd.DataFrame(state["nav_history"])


def summary(state: Dict) -> Dict:
    nav = pd.DataFrame(state["nav_history"])
    if len(nav) < 1:
        return {}
    last = nav.iloc[-1]
    series = nav["twr"] if "twr" in nav else nav["nav"]
    qqq_series = nav["qqq_twr"] if "qqq_twr" in nav else nav["qqq"]
    hold_series = nav["hold_twr"] if "hold_twr" in nav else nav["hold"]
    days = len(nav) - 1
    ret = series.iloc[-1] / series.iloc[0] - 1
    qqq = qqq_series.iloc[-1] / qqq_series.iloc[0] - 1
    hold = hold_series.iloc[-1] / hold_series.iloc[0] - 1
    ann = (1 + ret) ** (252 / max(days, 1)) - 1 if days >= 20 else np.nan
    trades = state["trades"]
    fixed = sum(t.get("fee_usd", 0.0) for t in trades)
    slip = sum(t.get("slippage_usd", 0.0) for t in trades)
    prop = sum(t.get("proportional_fee_usd", 0.0) for t in trades)
    total = float(nav["cost"].sum())
    return {
        "start_date": state["start_date"], "last_date": state["last_date"],
        "days": days, "nav": float(last["nav"]), "cash": float(state["cash"]),
        "total_return": float(ret), "ann_return": float(ann) if np.isfinite(ann) else None,
        "qqq_return": float(qqq), "hold_return": float(hold),
        "excess_vs_qqq": float(ret - qqq), "excess_vs_hold": float(ret - hold),
        "qqq_benchmark_note": "QQQ 买入持有（未扣建仓手续费和滑点）",
        "cost_total": total, "trades": len(trades),
        "fixed_fees_usd": float(fixed), "slippage_usd": float(slip),
        "proportional_fee_usd": float(prop),
        "legacy_unitemized_cost_usd": max(0.0, round(total - fixed - slip - prop, 8)),
        "strategy_key": state["strategy_key"], "rebalance_freq": state["rebalance_freq"],
        "contributions_usd": float(state.get("contributions", 0)),
        "contribution_count": len(state.get("contribution_log", [])),
        "total_invested_usd": float(state["initial_capital"]) + float(state.get("contributions", 0)),
        "net_profit_usd": float(last["nav"]) - float(state["initial_capital"])
                          - float(state.get("contributions", 0)),
        "twr_nav": float(series.iloc[-1]),
        "dividends_usd": float(state["dividends"]),
    }


def holdings_table(state: Dict, panel: Panel) -> pd.DataFrame:
    date = pd.Timestamp(state["last_date"])
    rows = []
    nav = summary(state).get("nav", state["initial_capital"])
    trades = pd.DataFrame(state["trades"])
    for t, sh in state["shares"].items():
        px = _price(panel, t, date)
        value = sh * px if np.isfinite(px) else np.nan
        net_bought = (trades.loc[trades["ticker"] == t, "amount"].sum()
                      if len(trades) else 0.0)
        init_cost = state["initial_shares"].get(t, 0.0) * state["base_prices"].get(t, np.nan)
        cost_basis = (init_cost if np.isfinite(init_cost) else 0.0) + net_bought
        rows.append({"ticker": t, "shares": sh, "price": px, "value": value,
                     "weight": value / nav if np.isfinite(value) and nav else np.nan,
                     "net_bought": net_bought, "cost_basis": cost_basis,
                     "pnl": value - cost_basis if np.isfinite(value) else np.nan})
    df = pd.DataFrame(rows)
    return df.sort_values("value", ascending=False).reset_index(drop=True) if len(df) else df


def next_rebalance(panel: Panel, freq: str, last_date: str) -> Optional[str]:
    confirmed = rebalance_dates(panel.dates, freq)[:-1]
    executions = panel.dates[panel.dates.get_indexer(confirmed) + 1]
    future = executions[executions > pd.Timestamp(last_date)]
    return str(future[0].date()) if len(future) else None

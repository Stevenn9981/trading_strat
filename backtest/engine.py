"""T 日收盘后生成信号，T+1 收盘成交；按未复权收盘价以整数股成交，分红记入现金。

区间首日从现金开始，仅可使用此前已知的最新信号建仓。每笔实际成交
按成交额扣滑点和比例佣金，另扣固定费用。现金不计息，期末不强平。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

import config as cfg
from data.store import Panel
from execution import cash_dividends, rebalance, rebalance_shares
from strategies.base import SignalResult
from .metrics import compute_metrics


@dataclass
class BacktestResult:
    nav: pd.Series
    benchmark_nav: pd.Series
    drawdown: pd.Series
    benchmark_drawdown: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame            # 调仓信号日的目标权重
    effective_weights: pd.DataFrame  # 实际生效权重（T+1）
    turnover: pd.Series
    trades: pd.DataFrame
    monthly: pd.DataFrame
    metrics: Dict[str, float]
    diagnostics: pd.DataFrame
    params: Dict
    contributions: pd.Series       # 各交易日收盘外部入金，不含初始资金
    twr_nav: pd.Series             # 不含外部入金的策略绩效曲线，起点等于初始资金
    benchmark_twr_nav: pd.Series


def _unitized_nav(nav, pre_flow, flows):
    # 按入金前、交易前的单位价格增发份额；当日的交易费由入金后的全部份额承担。
    factor = np.ones(len(flows))
    funded = flows > 0
    factor[funded] = pre_flow[funded] / (pre_flow[funded] + flows[funded])
    return nav * np.r_[1.0, np.cumprod(factor)]


def _benchmark_account(prices, tradable, flows, capital, costs):
    shares, cash = 0.0, capital
    values, pre_flow = np.empty(len(flows)), np.empty(len(flows))
    count, total_cost = 0, 0.0
    pending = True
    for i, price in enumerate(prices):
        holding = shares * price
        pre_flow[i] = holding + cash
        cash += flows[i]
        pending = pending or flows[i] > 0
        if pending and tradable[i]:
            post, cash, delta = rebalance([holding], cash, [1.0], **costs)
            if delta[0] != 0:
                count += 1
                total_cost += costs["fee_per_order"] + abs(delta[0]) * costs["rate"]
                shares = post[0] / price
            pending = False
        values[i] = shares * price + cash
    return values, pre_flow, count, total_cost


def run_backtest(
    panel: Panel,
    signal: SignalResult,
    params: Optional[Dict] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> BacktestResult:
    p = {**{
        "initial_capital": cfg.INITIAL_CAPITAL,
        "monthly_contribution": 0.0,
        "fee_per_order": cfg.FEE_PER_ORDER,
        "commission": cfg.COMMISSION,
        "slippage": cfg.SLIPPAGE,
        "benchmark": cfg.BENCHMARK,
        "risk_free": cfg.RISK_FREE,
    }, **(params or {})}
    capital = float(p["initial_capital"])
    fixed, commission, slip = map(float, (p["fee_per_order"], p["commission"], p["slippage"]))
    if not np.isfinite(capital) or capital <= 0 or min(commission, slip) < 0:
        raise ValueError("初始资金必须为正，费率不能为负")
    costs = {"fee_per_order": fixed, "rate": commission + slip}
    band = float(p.get("rebalance_band", 0.0))

    prices = panel.adj_close.sort_index().loc[start:end]
    if prices.empty:
        raise RuntimeError("回测区间内没有行情，请调整日期或更新数据")
    idx, symbols = prices.index, prices.columns
    contribution = float(p["monthly_contribution"])
    if not np.isfinite(contribution) or contribution < 0:
        raise ValueError("每月入金必须为非负有限数值")
    months = idx.to_period("M")
    flows = np.r_[0.0, (months[1:] != months[:-1]) * contribution]
    pre_flow = np.empty(len(idx))
    quotes = prices.to_numpy(dtype=float)
    closes = panel.close.reindex(index=idx, columns=symbols)
    raw = closes.to_numpy(dtype=float)
    tradable = np.isfinite(quotes) & (quotes > 0) & np.isfinite(raw) & (raw > 0)
    marks = prices.where(tradable).ffill()  # 复权价只用于买入持有基准（分红再投）
    closes = closes.where(tradable)
    dividends = cash_dividends(marks, closes.ffill()).to_numpy()
    px = closes.ffill().fillna(0.0).to_numpy()

    signals = signal.weights.reindex(columns=symbols).fillna(0.0).copy()
    signals.index = pd.DatetimeIndex(signals.index)
    signals = signals.sort_index()
    if signals.index.has_duplicates:
        raise ValueError("每个信号日只能有一个目标组合")
    prior = signals.loc[signals.index < idx[0]].tail(1)
    during = signals.loc[signals.index.isin(idx)]
    target = pd.concat([prior, during])
    # 末个交易日的信号（可能只是未结束周期的临时建议）没有下一根收盘价，不能成交。
    orders = {i + 1: w for i, w in zip(idx.get_indexer(during.index), during.to_numpy())
              if i + 1 < len(idx)}
    if not prior.empty:
        orders[0] = prior.iloc[0].to_numpy()

    shares, cash, dividend_total = np.zeros(len(symbols)), capital, 0.0
    values = np.empty(len(idx))
    actual = np.empty((len(idx), len(symbols)))
    turnover = np.zeros(len(idx))
    records = []
    for i, date in enumerate(idx):
        received = float(shares @ dividends[i])
        dividend_total += received
        cash = max(0.0, cash + received)
        held = shares * px[i]
        pre_flow[i] = held.sum() + cash
        cash += flows[i]
        before = pre_flow[i] + flows[i]
        w = orders.get(i)
        # 现有持仓或目标持仓中有标的缺报价时，不用前值成交，整次跳过。
        if w is not None and before > 0 and tradable[i, (held > 0) | (w > 0)].all():
            old_weights = held / before
            act = (shares > 0) | (w > 0)
            order = np.zeros(len(symbols))
            shares[act], cash, order[act] = rebalance_shares(
                shares[act], px[i][act], cash, w[act], band=band, **costs)
            held, delta = shares * px[i], order * px[i]
            after = held.sum() + cash
            turnover[i] = np.abs(delta).sum() / before
            for j in np.flatnonzero(delta):
                amount = delta[j]
                old, new = old_weights[j], held[j] / after if after > 0 else 0.0
                records.append((date.date(), symbols[j], abs(order[j]), px[i, j],
                                old, new, new - old, amount,
                                fixed, abs(amount) * slip, abs(amount) * commission))
        values[i] = held.sum() + cash
        actual[i] = held / values[i] if values[i] > 0 else 0.0

    bench_sym = p["benchmark"]
    if bench_sym not in symbols:
        bench_sym = "SPY" if "SPY" in symbols else symbols[0]
    b = symbols.get_loc(bench_sym)
    if not tradable[0, b]:
        raise ValueError(f"基准 {bench_sym} 在首日没有有效收盘价")
    benchmark, b_pre_flow, b_count, b_cost = _benchmark_account(
        marks[bench_sym].to_numpy(), tradable[:, b], flows, capital, costs)

    dates = idx.insert(0, idx[0] - pd.Timedelta(days=1))
    nav = pd.Series(np.r_[capital, values], index=dates)
    benchmark_nav = pd.Series(np.r_[capital, benchmark], index=dates)
    twr = _unitized_nav(nav, pre_flow, flows)
    b_twr = _unitized_nav(benchmark_nav, b_pre_flow, flows)
    net = twr.pct_change(fill_method=None).iloc[1:]
    dd, bdd = twr / twr.cummax() - 1, b_twr / b_twr.cummax() - 1
    eff = pd.DataFrame(actual, index=idx, columns=symbols)
    turn = pd.Series(turnover, index=idx)
    trades = pd.DataFrame.from_records(records, columns=[
        "date", "ticker", "shares", "price", "old_weight", "new_weight", "change", "amount",
        "fee_usd", "slippage_usd", "proportional_fee_usd",
    ])
    metrics = compute_metrics(twr, b_twr, net, turn, eff, float(p["risk_free"]))
    fixed_total = float(trades["fee_usd"].sum())
    slip_total = float(trades["slippage_usd"].sum())
    prop_total = float(trades["proportional_fee_usd"].sum())
    deposits = float(flows.sum())
    invested = capital + deposits
    metrics.update(start=str(idx[0].date()), trade_count=len(trades), fixed_fees_usd=fixed_total,
                   slippage_usd=slip_total, proportional_fee_usd=prop_total,
                   dividends_usd=dividend_total,
                   transaction_cost_usd=fixed_total + slip_total + prop_total,
                   contribution_count=int(np.count_nonzero(flows)), contributions_usd=deposits,
                   total_invested_usd=invested, final_value=float(values[-1]),
                   net_profit_usd=float(values[-1] - invested), benchmark_final_value=float(benchmark[-1]),
                   benchmark_net_profit_usd=float(benchmark[-1] - invested),
                   benchmark_trade_count=b_count, benchmark_transaction_cost_usd=float(b_cost))
    monthly = pd.DataFrame({
        "strategy": twr.resample("ME").last().pct_change(),
        "benchmark": b_twr.resample("ME").last().pct_change(),
    }).dropna(how="all")
    diagnostics = signal.diagnostics
    if "date" in diagnostics.columns:
        diagnostics = diagnostics.loc[pd.to_datetime(diagnostics["date"]).isin(target.index)]
    return BacktestResult(
        nav=nav, benchmark_nav=benchmark_nav, drawdown=dd, benchmark_drawdown=bdd,
        daily_returns=net, weights=target, effective_weights=eff,
        turnover=turn, trades=trades, monthly=monthly, metrics=metrics,
        diagnostics=diagnostics, params=p, contributions=pd.Series(flows, index=idx),
        twr_nav=twr, benchmark_twr_nav=b_twr,
    )


def current_holdings(result: BacktestResult, panel: Panel, capital: Optional[float] = None) -> pd.DataFrame:
    """截至回测结束的最新目标（非成交持仓），用给定资金和当日未复权价折算，股数向下取整。"""
    cap = float(result.params["initial_capital"] if capital is None else capital)
    if not np.isfinite(cap) or cap < 0:
        raise ValueError("建议持仓的参考资金必须为非负有限数")
    w = result.weights.iloc[-1] if not result.weights.empty else pd.Series(dtype=float)
    w = w[w > 1e-6].sort_values(ascending=False)
    date = result.nav.index[-1]
    out = w.rename_axis("ticker").to_frame("weight")
    out["amount"] = w * cap
    out["price"] = panel.close.reindex(index=[date], columns=w.index).iloc[0]
    out["shares"] = np.floor(out["amount"] / out["price"].where(out["price"] > 0) + 1e-9)
    return out.reset_index()

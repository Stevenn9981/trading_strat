"""Streamlit 选股策略平台：行情、策略、回测、当期选股与每日更新。

启动：streamlit run app.py --server.port 8501
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USFederalHolidayCalendar

import config as cfg
import timefmt
from backtest import current_holdings
from data import fetcher, store, universe
from execution import rebalance
from paper import engine as paper_engine, store as paper_store
from runner import available_start, default_params, evaluate
from strategies import ORDER, SPECS, rebalance_dates

st.set_page_config(page_title="美股 ETF 选股策略平台", layout="wide", page_icon="chart_with_upwards_trend")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1500px;}
  .kpi {background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px;}
  .kpi .lab {font-size:12px;color:#64748b;margin-bottom:4px;}
  .kpi .val {font-size:23px;font-weight:650;color:#0f172a;line-height:1.2;}
  .kpi .sub {font-size:11px;color:#94a3b8;margin-top:3px;}
  .card {background:#f1f5f9;border-left:4px solid #2563eb;border-radius:8px;padding:12px 16px;margin-bottom:12px;}
  .note {font-size:12px;color:#64748b;}
  h1 {font-size:28px !important;}
</style>
""", unsafe_allow_html=True)

PLOT_LAYOUT = dict(template="plotly_white", hovermode="x unified",
                   margin=dict(l=50, r=20, t=70, b=80),
                   legend=dict(orientation="h", yanchor="top", y=-0.15,
                               xanchor="left", x=0, bgcolor="rgba(255,255,255,0.85)"))
BLUE, GREY, RED, GREEN = "#2563eb", "#94a3b8", "#ef4444", "#16a34a"
TODAY_BJ = datetime.now(timefmt.BEIJING).date()   # 默认终点：当天（北京时间）


# ------------------------------------------------------------------ 数据缓存
@st.cache_data(ttl=1800, show_spinner=False)
def cached_panel():
    return store.load_panel()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_universe():
    return universe.full_universe()


@st.cache_data(ttl=3600, show_spinner="正在回测...")
def cached_evaluate(key: str, params_json: str):
    return evaluate(key, json.loads(params_json))


@st.cache_data(ttl=3600, show_spinner="正在回放模拟交易...")
def cached_replay(conf_json: str, start: str, end: Optional[str] = None):
    state_rp, nav_rp = paper_engine.replay(json.loads(conf_json), start, end_date=end)
    return paper_engine.summary(state_rp), nav_rp, state_rp


def fmt_pct(x, digits=2):
    return f"{100 * x:.{digits}f}%" if x is not None and np.isfinite(x) else "-"


def trade_table(trades):
    table = trades.copy()
    for c in ("old_weight", "new_weight"):
        if c in table:
            table[c] = table[c].map(fmt_pct)
    if "change" in table:
        table["change"] = table["change"].map(lambda v: f"{100 * v:+.2f}")
    for c in ("amount", "fee_usd", "slippage_usd", "proportional_fee_usd"):
        if c in table:
            table[c] = table[c].map(lambda v: f"{v:,.2f}" if pd.notna(v) else "—")
    return table.rename(columns={
        "date": "成交日", "signal_date": "信号日", "ticker": "代码", "side": "方向",
        "price": "成交复权价", "shares": "份额", "old_weight": "成交前权重", "new_weight": "成交后权重",
        "change": "变动（百分点）", "amount": "成交额 (USD，买正卖负)", "fee_usd": "固定手续费 (USD)",
        "slippage_usd": "滑点 (USD)", "proportional_fee_usd": "附加佣金 (USD)",
    })


def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="lab">{label}</div>'
                f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


class _MarketCalendar(AbstractHolidayCalendar):
    """近似美股休市日：联邦假日中剔除美股照常开市的两天，补上 Good Friday。"""
    rules = [r for r in USFederalHolidayCalendar.rules
             if r.name not in ("Columbus Day", "Veterans Day")] + [GoodFriday]


def rebalance_schedule(freq: str) -> dict:
    """预计下一个周期末信号日与其后的成交日；未来日历为近似，最终以实际行情为准。"""
    last = panel.dates[-1]
    start, end = last + pd.Timedelta(days=1), last + pd.Timedelta(days=120)
    holidays = _MarketCalendar().holidays(start=start, end=end)
    future = pd.DatetimeIndex(pd.bdate_range(start, end=end).difference(holidays))[:45]
    ends = rebalance_dates(pd.DatetimeIndex(panel.dates).append(future), freq)
    confirmed = rebalance_dates(panel.dates, freq)[:-1]
    upcoming = ends[ends > last]
    signal_date = upcoming[0] if len(upcoming) else None
    after = future[future > signal_date] if signal_date is not None else future[:0]
    return {"last_signal": confirmed[-1] if len(confirmed) else None,
            "signal": signal_date, "execution": after[0] if len(after) else None}


def format_show(df, ren):
    """目标持仓表的统一显示格式（金额、股数、动量等列）。"""
    show = df.rename(columns=ren)
    for c in ["目标权重", "6M动量", "12M动量", "短动量", "长动量", "年化波动", "偏离MA20"]:
        if c in show: show[c] = show[c].map(lambda v: fmt_pct(v) if pd.notna(v) else "-")
    for c in ["目标金额", "最新价", "信号日收盘价"]:
        if c in show: show[c] = show[c].map(lambda v: f"${v:,.2f}" if pd.notna(v) else "-")
    if "参考股数" in show: show["参考股数"] = show["参考股数"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    if "综合评分" in show: show["综合评分"] = show["综合评分"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "-")
    if "RSI" in show: show["RSI"] = show["RSI"].map(lambda v: f"{v:.1f}" if pd.notna(v) else "-")
    return show


def label_types(df):
    """把短债、债券与黄金从普通 ETF 中单独标出；黄金不算防御资产。"""
    bonds = df["ticker"].isin(cfg.DEFENSIVE_ASSETS)
    df.loc[bonds, "类型"] = "ETF/债券"
    df.loc[df["ticker"].isin(["SGOV", "SHV"]), "类型"] = "ETF/短债"
    df.loc[df["ticker"].isin(cfg.GOLD_ASSETS), "类型"] = "ETF/黄金"
    return df


def split_weights(w):
    """按代码索引的权重拆成（风险资产, 短债/债券, 黄金, 现金）。"""
    bond = w[w.index.isin(cfg.DEFENSIVE_ASSETS)].sum()
    gold = w[w.index.isin(cfg.GOLD_ASSETS)].sum()
    return w.sum() - bond - gold, bond, gold, max(0., 1. - w.sum())


def signal_holdings(signal, panel, capital, when):
    """指定信号日的目标权重，按该日未复权收盘价与侧栏账户规模折算（非成交持仓）。"""
    w = signal.weights.loc[when]
    w = w[w > 1e-6].sort_values(ascending=False)
    out = w.rename_axis("ticker").to_frame("weight")
    out["amount"] = w * float(capital)
    price = panel.close.reindex(index=[when], columns=w.index).iloc[0]
    out["price"] = price
    out["shares"] = (out["amount"] / out["price"].where(out["price"] > 0)).round(2)
    out = out.reset_index()
    names = cached_universe().set_index("ticker")["company"].to_dict()
    types = cached_universe().set_index("ticker")["asset_type"].to_dict()
    out.insert(1, "名称", out["ticker"].map(names))
    out.insert(2, "类型", out["ticker"].map(types).map({"stock": "纳指100成分", "etf": "ETF"}))
    return label_types(out)


def signal_history(signal, trades, panel):
    """全部调仓信号日的选股摘要：主要风险标的、风险/短债/黄金/现金占比、下一交易日实际成交笔数。"""
    counts = {}
    if not trades.empty:
        counts = {pd.Timestamp(k).normalize(): int(v)
                  for k, v in trades.groupby("date").size().to_dict().items()}
    dates = pd.DatetimeIndex(panel.dates)
    rows = []
    for d, w in signal.weights.iterrows():
        w = w[w > 1e-6]
        risk = w[~w.index.isin(cfg.DEFENSIVE_ASSETS + cfg.GOLD_ASSETS)].sort_values(ascending=False)
        risk_w, bond_w, gold_w, cash_w = split_weights(w)
        pos = dates.searchsorted(pd.Timestamp(d)) + 1
        exec_day = dates[pos].normalize() if pos < len(dates) else None
        rows.append({
            "信号日": d.date(),
            "主要风险标的": "、".join(f"{t} {fmt_pct(v, 1)}" for t, v in risk.head(3).items()) or "—",
            "风险资产": fmt_pct(risk_w),
            "短债/债券": fmt_pct(bond_w),
            "黄金": fmt_pct(gold_w),
            "现金": fmt_pct(cash_w),
            "成交笔数": counts.get(exec_day, 0) if exec_day is not None else 0,
        })
    return pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)


def account_view(state, navdf):
    """把账簿净值历史补成可展示口径：累计投入、净盈亏、剔除入金的 TWR 与对照。"""
    df = navdf.copy()
    df["date"] = pd.to_datetime(df["date"])
    cap = float(state["initial_capital"])
    invested = pd.Series(cap, index=df.index, dtype=float)
    for item in state.get("contribution_log", []):
        invested.loc[df["date"] >= pd.Timestamp(item["date"])] += float(item["amount"])
    df["invested"] = invested
    for src, fallback in (("twr", "nav"), ("qqq_twr", "qqq"), ("hold_twr", "hold")):
        df[src] = df[src].fillna(df[fallback]) if src in df else df[fallback]
    df["net_profit"] = df["nav"] - df["invested"]
    return df


def monthly_table(df):
    """逐月汇总：月末资产、当月入金、TWR 收益、净盈亏与费用。"""
    prev_inv, prev_twr = df["invested"].iloc[0], df["twr"].iloc[0]
    rows = []
    for period, part in df.groupby(df["date"].dt.to_period("M")):
        last = part.iloc[-1]
        rows.append({
            "月份": str(period), "月末资产": last["nav"], "累计投入": last["invested"],
            "当月入金": last["invested"] - prev_inv,
            "当月收益 (TWR)": last["twr"] / prev_twr - 1 if prev_twr else 0.0,
            "月末净盈亏": last["net_profit"], "当月费用": part["cost"].sum(),
        })
        prev_inv, prev_twr = last["invested"], last["twr"]
    return pd.DataFrame(rows)


def account_charts(df, title):
    """账户资产构成（含累计投入阶梯与 TWR）+ 累计净盈亏面积图。"""
    fig = go.Figure()
    for name, col, color, width, dash in (
        ("账户资产", "nav", BLUE, 2.4, None),
        ("累计投入本金", "invested", GREY, 1.8, "dot"),
        ("剔除入金 TWR 净值", "twr", GREEN, 1.8, "dash"),
        ("QQQ 持有（同额入金）", "qqq", RED, 1.4, "dot"),
        ("起始持仓不动（同额入金）", "hold", "#8b5cf6", 1.4, "dash"),
    ):
        fig.add_trace(go.Scatter(x=df["date"], y=df[col], name=name,
                                 line=dict(color=color, width=width, dash=dash,
                                           shape="hv" if col == "invested" else "linear")))
    fig.update_layout(**PLOT_LAYOUT, title=f"{title}：账户资产 vs 累计投入",
                      yaxis_title="账户价值 (USD)")
    profit = go.Figure(go.Scatter(x=df["date"], y=df["net_profit"], name="累计净盈亏",
                                  fill="tozeroy", line=dict(color=BLUE, width=1.8)))
    profit.update_layout(**PLOT_LAYOUT, title=f"{title}：累计净盈亏（资产 − 累计投入）",
                         yaxis_title="USD")
    return fig, profit


def show_month_detail(df, state):
    """逐月明细表 + 入金明细表。"""
    mt = monthly_table(df)
    view = mt.copy()
    for c in ["月末资产", "累计投入", "当月入金", "月末净盈亏", "当月费用"]:
        view[c] = view[c].map(lambda v: f"${v:,.2f}")
    view["当月收益 (TWR)"] = view["当月收益 (TWR)"].map(fmt_pct)
    st.markdown("**逐月明细**（月末资产与累计投入含入金；当月收益按 TWR 剔除入金）")
    st.dataframe(view, width="stretch", hide_index=True)
    log = state.get("contribution_log", [])
    if log:
        flows = pd.DataFrame(log).rename(columns={
            "date": "入金日", "amount": "入金金额", "nav_before": "入金前资产", "unit_nav": "入金前单位净值"})
        flows["入金金额"] = flows["入金金额"].map(lambda v: f"${v:,.2f}")
        flows["入金前资产"] = flows["入金前资产"].map(lambda v: f"${v:,.2f}")
        st.markdown(f"**入金明细**（共 {len(flows)} 次，合计 ${sum(x['amount'] for x in log):,.0f}）")
        st.dataframe(flows, width="stretch", hide_index=True)


try:
    panel = cached_panel()
except Exception as exc:  # noqa: BLE001
    st.error(f"行情面板不可用：{exc}")
    st.info("请先运行 `python3 daily_update.py` 拉取行情数据。")
    st.stop()

uni = cached_universe()
auto_start = available_start(panel)
status = store.status()

# ------------------------------------------------------------------ 侧栏
with st.sidebar:
    st.header("策略与参数")
    key = st.selectbox("选股策略", ORDER, format_func=lambda k: f"{SPECS[k].badge} | {SPECS[k].name}")
    spec = SPECS[key]
    d = default_params(key)
    freq = st.radio("调仓频率", ["2W", "ME"], horizontal=True, index=["2W", "ME"].index(d["rebalance_freq"]),
                    format_func=lambda f: "双周" if f == "2W" else "月度")
    st.caption(cfg.REBALANCE_LABELS[freq])

    with st.expander("账户与回测", expanded=True):
        capital = st.number_input("账户规模 / 初始本金 (USD)", 1000, 10_000_000,
                                 int(d["initial_capital"]), 500,
                                 help="回测与「回测·当期选股」金额试算的共同口径；改这里会改变回测结果。")
        funding = st.radio("回测入金场景", ["不追加", "每月追加"], horizontal=True)
        monthly_contribution = 0
        if funding == "每月追加":
            monthly_contribution = st.number_input("每月追加本金 (USD)", min_value=1, value=1000, step=100)
            st.caption("首月不追加；从次月起，每月首个交易日收盘时入金。策略只在原调仓日按阈值成交；"
                       "基准同期入金并在收盘增持。此设置仅影响回测。")
        start = st.date_input("回测起点", pd.Timestamp(auto_start).date(),
                              min_value=pd.Timestamp(panel.dates[0]).date(),
                              max_value=pd.Timestamp(panel.dates[-1]).date())
        end = st.date_input("回测终点", TODAY_BJ,
                            min_value=pd.Timestamp(panel.dates[0]).date(),
                            max_value=TODAY_BJ)
        if end < start:
            st.error("回测终点不能早于回测起点")
            st.stop()
        st.caption("回测终点默认为当天（北京时间）；行情只到最新交易日，晚于数据日的终点等价于最新行情日。"
                   "选择历史终点后，只用截止日及之前的行情与已确认信号；"
                   "截止日产生的预览信号仍需下一交易日成交，不会在终点执行。")
        benchmarks = [sym for sym in ("QQQ", "SPY", "VTI", "DIA", "QQQM") if sym in panel.adj_close]
        benchmark = st.selectbox("基准", benchmarks, index=benchmarks.index(d["benchmark"]) if d["benchmark"] in benchmarks else 0)

    p = dict(d)
    if "satellite_basket" in d:
        with st.expander("选股参数"):
            p["top_n"] = st.slider("卫星持仓数", 1, len(d["satellite_basket"]), int(d["top_n"]))
            p["momentum_lookback"] = st.slider("动量回看 (交易日)", 21, 252, int(d["momentum_lookback"]), 21)
            p["vol_lookback"] = st.slider("波动率窗口", 21, 126, int(d["vol_lookback"]), 21)
            p["ma_window"] = st.slider("QQQ 择时均线", 50, 250, int(d["ma_window"]), 10)
            methods = {"inverse_vol": "逆波动率", "risk_parity": "风险平价", "equal": "等权"}
            p["weighting"] = st.selectbox("加权方式", list(methods), index=list(methods).index(d["weighting"]),
                                          format_func=methods.get)
            p["max_weight"] = st.slider("单标的上限", 0.10, 0.70, float(d["max_weight"]), 0.05)
            p["max_ann_vol"] = st.slider("年化波动上限", 0.30, 1.20, float(d["max_ann_vol"]), 0.05)
            if "target_vol" in d:
                p["target_vol"] = st.slider("目标年化波动", 0.08, 0.30, float(d["target_vol"]), 0.01,
                                            help="目标越高，通常保留的风险资产越多；调节后请比较扣费后的收益和回撤。")
            p["buffer_mult"] = st.slider("持仓缓冲系数", 1.0, 2.5, float(d["buffer_mult"]), 0.1)
            p["regime_filter"] = st.checkbox("QQQ 跌破均线时降仓", bool(d["regime_filter"]))
            p["exposure_floor"] = st.slider("弱市保留仓位", 0.0, 1.0, float(d["exposure_floor"]), 0.05)
            p["defensive_asset"] = st.selectbox("短债/债券标的", cfg.DEFENSIVE_ASSETS,
                                                index=cfg.DEFENSIVE_ASSETS.index(d["defensive_asset"]))

    with st.expander("成本与口径"):
        p["fee_per_order"] = st.number_input("每笔固定手续费 (USD)", min_value=0.0,
                                             value=float(d["fee_per_order"]), step=0.50)
        p["commission"] = st.number_input("附加比例佣金 (%)", 0.0, 1.0, 100 * d["commission"], 0.01) / 100
        p["slippage"] = st.number_input("单边滑点 (%)", 0.0, 2.0, 100 * d["slippage"], 0.01) / 100
        p["rebalance_band"] = st.number_input(
            "调仓阈值（百分点）", 0.0, 100.0, 100 * d["rebalance_band"], 0.5,
            help="持仓名单不变且所有 ETF 的实际权重与目标权重之差均小于阈值时，整组跳过。"
                 "达到阈值或名单变化即触发调仓；0 表示不设阈值。") / 100
        p["risk_free"] = st.number_input("无风险利率(年化)", 0.0, 0.10, float(d["risk_free"]), 0.005, format="%.3f")
        st.caption("周期末收盘生成信号，下一交易日收盘成交；调仓间份额不变，权重随价格漂移。"
                   "买卖每只 ETF 各算一笔，首次建仓也计费。佣金和滑点按实际成交金额计，现金不计费。")

    p.update({"rebalance_freq": freq, "initial_capital": float(capital),
              "monthly_contribution": float(monthly_contribution), "benchmark": benchmark,
              "start_date": str(start), "end_date": str(end)})

    st.divider()
    st.subheader("数据状态")
    st.caption(f"最新行情日（交易日）{status['panel_date']} · {status['cached_symbols']} 个标的")
    st.caption(f"上次更新 {timefmt.beijing(status['last_update'])}"
               f"（失败 {status['last_update_failed']}）")
    st.caption("休市与周末无新交易日时，最新行情日不会变化；「上次更新」才是最后一次抓取完成时间。")
    schedule = rebalance_schedule(freq)
    if schedule["signal"] and schedule["execution"]:
        st.caption(f"下次调仓（预计）：{schedule['signal'].date()} 收盘出信号 → "
                   f"{schedule['execution'].date()} 收盘成交"
                   f"（{'双周' if freq == '2W' else '月度'}口径；按美股假日估算，以实际行情为准）")
    if status["local_price_files"] == 0:
        st.caption("云端只读行情：由 GitHub Actions 每日写回仓库，此处不提供更新按钮。")
    if status["local_price_files"] > 0 and st.button("更新今日行情", width="stretch", type="primary"):
        with st.spinner("正在拉取最新行情..."):
            bar = st.progress(0.0)
            def cb(i, total, sym, stt):
                bar.progress(i / total, f"{i}/{total} {sym}")
            r = fetcher.update_prices(uni["ticker"].tolist(), callback=cb)
            new_panel = store.build_panel()
            try:
                paper_engine.advance_to_latest(new_panel)
            except Exception:  # noqa: BLE001
                pass
            st.cache_data.clear()
            bar.empty()
        st.success(f"更新完成：成功 {r['ok']} / {r['symbols']}，失败 {len(r['failed'])}")
        st.rerun()
    st.caption("每日收盘后由自动任务执行 `daily_update.py` 刷新行情与回测结果。")
    if status["local_price_files"] == 0:
        st.caption("云端只读模式：单标的行情缓存在容器中不持久；此处「更新今日行情」与模拟盘重建只影响当前会话，"
                   "持久化数据以 GitHub Actions 每日写回仓库的面板与账簿为准。")

# ------------------------------------------------------------------ 主区
result, signal = cached_evaluate(key, json.dumps(p, sort_keys=True, default=str))
m = result.metrics
st.title("美股 ETF 选股策略平台（纯 ETF 池）")
st.markdown(f'<div class="card"><b>{spec.badge} · {spec.name}（风险：{spec.risk}）</b><br/>'
            f'{spec.summary}<br/><span class="note">推荐理由：{spec.rationale}</span></div>',
            unsafe_allow_html=True)

col = st.columns(6)
with col[0]: kpi("年化收益（TWR）", fmt_pct(m["cagr"]), f"基准 {fmt_pct(m['benchmark_cagr'])}")
with col[1]: kpi("最大回撤（TWR）", fmt_pct(m["max_drawdown"]), f"基准 {fmt_pct(m['benchmark_max_drawdown'])}")
with col[2]: kpi("Sharpe", f"{m.get('sharpe', 0):.2f}", f"Sortino {m.get('sortino', 0):.2f}")
with col[3]: kpi("年化波动", fmt_pct(m.get("ann_vol")), f"Beta {m.get('beta', 0):.2f}")
with col[4]: kpi("累计收益（TWR）", fmt_pct(m["total_return"]), f"基准 {fmt_pct(m['benchmark_total_return'])}")
with col[5]: kpi("超额年化", fmt_pct(m.get("excess_cagr")), f"Calmar {m.get('calmar', 0):.2f}")
funds = st.columns(4)
with funds[0]: kpi("累计投入本金", f"${m['total_invested_usd']:,.2f}", f"其中追加 ${m['contributions_usd']:,.2f}")
with funds[1]: kpi("策略期末资产", f"${m['final_value']:,.2f}", "含追加本金，已扣成本")
with funds[2]: kpi(f"基准 {benchmark} 期末资产", f"${m['benchmark_final_value']:,.2f}", "与策略同期、同额入金")
with funds[3]: kpi("策略净盈亏", f"${m['net_profit_usd']:,.2f}", "期末资产 − 累计投入本金")
st.caption(f"回测区间 {m.get('start')} ~ {m.get('end')}｜初始本金 ${capital:,.0f}｜每月追加 ${monthly_contribution:,.0f}｜"
           f"{'双周' if freq == '2W' else '月度'}调仓｜年化换手 {m.get('annual_turnover', 0):.1f} 倍｜"
           f"平均持仓 {m.get('avg_holdings', 0):.1f} 只")
st.caption(f"策略实际成交 {m['trade_count']} 笔｜固定手续费 ${m['fixed_fees_usd']:,.2f}｜"
           f"滑点 ${m['slippage_usd']:,.2f}｜附加佣金 ${m['proportional_fee_usd']:,.2f}｜"
           f"累计成本 ${m['transaction_cost_usd']:,.2f}（已扣入净值）")

with st.expander("页签与设置说明（哪里能改什么）"):
    st.markdown("""
**三条互不相干的线**：侧栏 = 回测口径（控制主区 KPI 和四个「回测·」页签）；
`current_holdings.json` = 真实账户的持仓占比（只用于调仓差额试算）；
「模拟盘」/「历史回放」= 各自独立的账户参数，不影响回测。

| 位置 | 作用 | 可以改 | 不能改 / 不影响 |
| --- | --- | --- | --- |
| 侧栏 | 回测口径 | 策略、频率、账户规模、每月追加、回测起止日、基准、策略参数与成本（仅本次会话覆盖） | 不改策略代码、模拟盘或真实账户 |
| 回测·收益曲线 / 回测·绩效 | 展示回测结果 | 曲线口径、对数坐标 | 结果由侧栏决定 |
| 回测·当期选股 | 最新 + 历史调仓日目标权重、调仓差额 | 「编辑当前持仓」里的占比与现金比例；历史信号日下拉 | 策略权重只读；金额按侧栏账户规模折算 |
| 回测·成交记录 / 数据与状态 / 策略详解 | 历史成交、股票池与数据状态、策略规则与参数 | 无（纯展示） | — |
| 模拟盘 | 前向逐日推进的纸面账户 | 账户配置（起始日、策略、频率、资金、月供）、建立/重建 | 不改回测；云端改动为临时 |
| 历史回放 | 假设更早开始的推演 | 起止日、策略、频率、起始持仓、每月追加 | 不改回测与模拟盘，只算一次 |

策略产生的目标权重是比例，账户规模只在折算金额与计算每笔 $2 固定费时起作用。
""")

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
    ["回测·收益曲线", "回测·绩效", "回测·当期选股", "回测·成交记录", "数据与状态", "策略详解",
     "模拟盘", "历史回放"])

# ------------------------------------------------------------ 收益与资产曲线
with tab1:
    view = st.radio("曲线口径", ["时间加权净值", "账户资产（美元）"], horizontal=True)
    logy = st.checkbox("对数坐标", False)
    fig = go.Figure()
    if view == "时间加权净值":
        strategy_line, benchmark_line = result.twr_nav / capital, result.benchmark_twr_nav / capital
        title, axis = "策略与基准的时间加权净值", "单位净值（起始 = 1）"
        st.caption("时间加权净值剔除外部入金、保留实际交易成本；例如 1.10 表示累计盈利 10%。")
    else:
        strategy_line, benchmark_line = result.nav, result.benchmark_nav
        title, axis = "策略与基准的账户资产", "账户资产 (USD)"
        invested = capital + result.contributions.reindex(strategy_line.index, fill_value=0.0).cumsum()
        fig.add_trace(go.Scatter(x=invested.index, y=invested, name="累计投入本金",
                                 line=dict(color=GREEN, width=1.4, dash="dash", shape="hv")))
        st.caption("账户资产含追加本金，资金到账会抬高曲线，不代表投资收益。资产与累计投入本金之差为净盈亏。")
    fig.add_trace(go.Scatter(x=strategy_line.index, y=strategy_line, name="策略",
                             line=dict(color=BLUE, width=2.4)))
    fig.add_trace(go.Scatter(x=benchmark_line.index, y=benchmark_line, name=f"基准 {benchmark}",
                             line=dict(color=GREY, width=1.8, dash="dot")))
    fig.update_layout(**PLOT_LAYOUT, title=title, yaxis_title=axis)
    if logy:
        fig.update_yaxes(type="log")
    st.plotly_chart(fig, width="stretch")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=result.drawdown.index, y=100 * result.drawdown, name="策略回撤",
                              fill="tozeroy", line=dict(color=RED, width=1.4)))
    fig2.add_trace(go.Scatter(x=result.benchmark_drawdown.index, y=100 * result.benchmark_drawdown,
                              name=f"{benchmark} 回撤", line=dict(color=GREY, width=1.2, dash="dot")))
    fig2.update_layout(**PLOT_LAYOUT, title="时间加权净值回撤（剔除入金）", yaxis_title="回撤 (%)")
    st.plotly_chart(fig2, width="stretch")

    monthly = result.monthly.copy()
    if len(monthly):
        monthly["year"] = monthly.index.year
        monthly["month"] = monthly.index.month
        heat = monthly.pivot_table(index="year", columns="month", values="strategy") * 100
        heat.columns = [f"{c}月" for c in heat.columns]
        fig3 = go.Figure(go.Heatmap(z=heat.values, x=list(heat.columns),
                                    y=[str(y) for y in heat.index],
                                    colorscale=[[0, RED], [0.5, "#ffffff"], [1, GREEN]],
                                    zmid=0, text=np.round(heat.values, 1),
                                    texttemplate="%{text}", hoverongaps=False,
                                    colorbar=dict(title="%")))
        fig3.update_layout(**PLOT_LAYOUT, title="策略月度时间加权收益 (%)",
                           yaxis=dict(type="category", title="年份"))
        st.plotly_chart(fig3, width="stretch")

# ------------------------------------------------------------ 绩效指标
with tab2:
    st.caption("收益、波动、回撤及月度指标均按剔除外部入金的时间加权净值（TWR）计算，追加本金不计入收益。")
    rows = [
        ("累计收益", "total_return", "benchmark_total_return", "pct"),
        ("年化收益 CAGR", "cagr", "benchmark_cagr", "pct"),
        ("年化波动", "ann_vol", None, "pct"),
        ("最大回撤", "max_drawdown", "benchmark_max_drawdown", "pct"),
        ("Sharpe", "sharpe", None, "num"),
        ("Sortino", "sortino", None, "num"),
        ("Calmar", "calmar", None, "num"),
        ("月度胜率", "monthly_win_rate", None, "pct"),
        ("最好月份", "best_month", None, "pct"),
        ("最差月份", "worst_month", None, "pct"),
        ("Beta（相对基准）", "beta", None, "num"),
        ("年化 Alpha", "alpha", None, "pct"),
        ("超额年化", "excess_cagr", None, "pct"),
        ("年化换手", "annual_turnover", None, "num"),
        ("平均持仓数", "avg_holdings", None, "num"),
        ("平均投资比例", "avg_invested", None, "pct"),
    ]
    def f(v, kind):
        return fmt_pct(v) if kind == "pct" else ("-" if v is None else f"{v:.2f}")
    table = pd.DataFrame([{"指标": lab, "策略": f(m.get(k), t),
                           f"基准 {benchmark}": f(m.get(bk), t) if bk else "-"} for lab, k, bk, t in rows])
    st.dataframe(table, width="stretch", hide_index=True)
    st.markdown("""
    <div class="note">
    Sharpe/Sortino 以年化收益减无风险利率除以年化波动（或下行波动）计算；Calmar = 年化收益 / 最大回撤；
    换手按实际买卖金额之和除以成交前净值计算并年化。策略使用复权收盘价（含分红再投），现金不计息。
    策略按原定信号、调仓日和阈值成交，入金不单独触发交易。基准首日收盘建仓，有追加入金时再按收盘价增持；
    若当日缺报价，基准现金等到下个有效收盘价再投资。两者所有成交均扣固定手续费、滑点和所设附加佣金，期末不强制卖出。
    </div>""", unsafe_allow_html=True)

# ------------------------------------------------------------ 当期选股
with tab3:
    st.caption("本页只读展示最新与历史调仓日的目标权重，金额按侧栏「账户规模 / 初始本金」折算；"
               "往下滚动到「当前持仓 → 目标持仓（调仓差额）」，可编辑真实账户的持仓占比并试算买卖差额。")
    last_trade = result.trades["date"].max() if not result.trades.empty else "暂无"
    if schedule["signal"] and schedule["execution"]:
        st.info(f"**下次调仓（预计）**：{schedule['signal'].date()} 收盘出信号 → "
                f"{schedule['execution'].date()} 收盘成交"
                f"（侧栏当前{'双周' if freq == '2W' else '月度'}口径）。"
                f"上次确认信号 {schedule['last_signal'].date() if schedule['last_signal'] is not None else '—'}，"
                f"最近一次实际成交 {last_trade}。"
                "预计日期按美股假日日历估算，遇特殊休市以实际行情为准；周期未结束前的目标只是预览。")
    hold = current_holdings(result, panel, float(capital))
    names = uni.set_index("ticker")["company"].to_dict()
    types = uni.set_index("ticker")["asset_type"].to_dict()
    hold.insert(1, "名称", hold["ticker"].map(names))
    hold.insert(2, "类型", hold["ticker"].map(types).map({"stock": "纳指100成分", "etf": "ETF"}))
    hold = label_types(hold)
    signal_date = signal.weights.index[-1]
    last_diag = signal.diagnostics.loc[signal.diagnostics["date"] == signal_date] \
        if not signal.diagnostics.empty else pd.DataFrame()
    num_cols = [c for c in ["score", "momentum_6m", "momentum_12m", "momentum_short",
                            "momentum_long", "ann_vol", "rsi", "dev_ma20"] if c in last_diag.columns]
    if len(last_diag):
        hold = hold.merge(last_diag[["ticker"] + num_cols], on="ticker", how="left")
    ren = {"ticker": "代码", "weight": "目标权重", "amount": "目标金额", "price": "最新价",
           "shares": "参考股数", "score": "综合评分", "momentum_6m": "6M动量",
           "momentum_12m": "12M动量", "momentum_short": "短动量", "momentum_long": "长动量",
           "ann_vol": "年化波动", "rsi": "RSI", "dev_ma20": "偏离MA20"}
    show = format_show(hold, ren)

    c1, c2 = st.columns([1.15, 1])
    with c1:
        if signal_date == result.nav.index[-1]:
            st.subheader(f"最新目标预览（信号日 {signal_date.date()}）")
            st.caption("在选定终点尚无下一交易日收盘成交。此表仅供预览，未完成周期内的目标仍可能变化，不是已成交持仓。")
        else:
            st.subheader(f"最新目标配置（信号日 {signal_date.date()}）")
            st.caption("周期末确认信号，下一交易日收盘评估调仓；是否成交以交易流水为准。")
        st.dataframe(show, width="stretch", hide_index=True)
        risk_w, bond_w, gold_w, cash_w = split_weights(hold.set_index("ticker")["weight"])
        st.markdown(f'<div class="card">侧栏账户规模 ${capital:,.0f} · '
                    f'<b>风险资产 {fmt_pct(risk_w)}</b> · <b>短债/债券 {fmt_pct(bond_w)}</b> · '
                    f'<b>黄金 {fmt_pct(gold_w)}</b> · '
                    f'<b>现金 {fmt_pct(cash_w)}</b>。<br/><span class="note">'
                    f'目标金额与参考股数按侧栏账户规模折算（参考股数用最新收盘价），均未预扣交易成本，也非实际持仓；'
                    f'回测与此处金额试算共用同一口径。'
                    f'</span></div>', unsafe_allow_html=True)
    with c2:
        fig = go.Figure(go.Bar(x=hold["weight"] * 100, y=hold["ticker"], orientation="h",
                               marker_color=BLUE, text=[f"{100*w:.1f}%" for w in hold["weight"]],
                               textposition="auto"))
        fig.update_layout(**PLOT_LAYOUT, title="目标权重分布 (%)", yaxis=dict(autorange="reversed"),
                          xaxis_title="权重 (%)", height=max(320, 42 * len(hold)))
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("历史调仓日选股")
    st.caption("选择任一调仓信号日，查看当日的目标权重与选中标的；金额按该日未复权收盘价与侧栏账户规模折算，"
               "是目标而非已成交持仓。阈值再平衡会跳过小幅漂移，所以不是每个信号日都有成交。")
    hist_dates = list(signal.weights.index)[::-1]
    hc1, hc2 = st.columns([1, 3])
    with hc1:
        picked = st.selectbox("调仓信号日", hist_dates, key="hist_signal_date",
                              format_func=lambda d: f"{d.date()}" + ("（最新）" if d == signal_date else ""))
    ph = signal_holdings(signal, panel, float(capital), picked)
    if not signal.diagnostics.empty and "date" in signal.diagnostics.columns:
        pdiag = signal.diagnostics.loc[signal.diagnostics["date"] == picked]
        if len(pdiag):
            ph = ph.merge(pdiag[["ticker"] + num_cols], on="ticker", how="left")
    pshow = format_show(ph, {**ren, "price": "信号日收盘价"}) \
        if "price" in ph.columns else format_show(ph, ren)
    p_risk, p_bond, p_gold, p_cash = split_weights(ph.set_index("ticker")["weight"])
    with hc2:
        st.dataframe(pshow, width="stretch", hide_index=True)
        st.markdown(f'<div class="card"><b>{picked.date()} 目标</b> · '
                    f'风险资产 {fmt_pct(p_risk)} · 短债/债券 {fmt_pct(p_bond)} · 黄金 {fmt_pct(p_gold)} · 现金 {fmt_pct(p_cash)}'
                    f'<br/><span class="note">金额与参考股数按该日收盘价折算，未预扣交易成本；'
                    f'是否成交以「最近成交 / 全部交易流水」为准。</span></div>', unsafe_allow_html=True)
    with st.expander("全部调仓日一览（按信号日倒序）"):
        st.dataframe(signal_history(signal, result.trades, panel), width="stretch", hide_index=True)
        st.caption("「成交笔数」按信号日的下一交易日收盘成交归集（首次建仓不计入）；0 表示该信号日被阈值跳过或尚无下一交易日成交。")

    st.subheader("当前持仓 → 目标持仓（调仓差额）")
    cur_cfg = cfg.load_current_holdings()
    with st.expander("编辑当前持仓（仅用于本页试算）"):
        st.caption("默认取自 `current_holdings.json`（初始为持仓截图录入值）。保存后立即影响本页试算与"
                   "「股票池与数据」的持仓标记。Streamlit Cloud 容器是临时的，重启会回到仓库里的版本；"
                   "要长期生效，请在 GitHub 网页编辑 `current_holdings.json`，或用下方按钮从模拟盘账簿导入"
                   "（账簿由每日 Actions 写回仓库）。")
        edit = pd.DataFrame({"代码": list(cur_cfg["holdings"]),
                             "权重 (%)": [100 * w for w in cur_cfg["holdings"].values()]})
        edited = st.data_editor(edit, num_rows="dynamic", width="stretch", hide_index=True,
                                key="cur_holdings_editor",
                                column_config={"权重 (%)": st.column_config.NumberColumn(
                                    "权重 (%)", min_value=0.0, max_value=100.0, format="%.2f")})
        cash_pct = st.number_input("现金权重 (%)", 0.0, 100.0,
                                   100 * cur_cfg["cash_weight"], 0.1, key="cur_cash_pct")
        b1, b2, b3 = st.columns(3)
        if b1.button("保存当前持仓", key="cur_save"):
            h = {str(r["代码"]).strip().upper(): float(r["权重 (%)"]) / 100
                 for _, r in edited.iterrows()
                 if str(r["代码"]).strip() and pd.notna(r["权重 (%)"]) and float(r["权重 (%)"]) > 0}
            total = sum(h.values()) + cash_pct / 100
            if total > 1 + 1e-6:
                st.error(f"持仓与现金合计 {100 * total:.2f}%，不能超过 100%")
            elif not h:
                st.error("至少保留一个持仓")
            else:
                cfg.save_current_holdings(h, cash_pct / 100)
                st.cache_data.clear()
                st.rerun()
        if b2.button("恢复默认值", key="cur_reset"):
            cfg.CURRENT_HOLDINGS_FILE.unlink(missing_ok=True)
            st.cache_data.clear()
            st.rerun()
        if b3.button("从模拟盘账簿导入", key="cur_import"):
            pstate = paper_store.load_state()
            if pstate:
                htab = paper_engine.holdings_table(pstate, panel)
                nav_now = paper_engine.summary(pstate).get("nav", 0)
                h = htab.set_index("ticker")["weight"].dropna().to_dict() if len(htab) and nav_now else {}
                cfg.save_current_holdings({str(k): float(v) for k, v in h.items()},
                                          float(pstate["cash"]) / nav_now if nav_now else 0.0)
                st.cache_data.clear()
                st.rerun()
            else:
                st.warning("尚无模拟盘账簿，无法导入。")
    cur = pd.Series(cur_cfg["holdings"], name="当前权重")
    cash_cur = cur_cfg["cash_weight"]
    tgt = hold.set_index("ticker")["weight"].rename("目标权重")
    diff = pd.concat([cur, tgt], axis=1).fillna(0.0)
    _, _, orders = rebalance(diff["当前权重"].to_numpy() * capital, cash_cur * capital,
                             diff["目标权重"].to_numpy(), fee_per_order=p["fee_per_order"],
                             rate=p["commission"] + p["slippage"], band=p["rebalance_band"])
    diff["试算成交额 (USD)"] = orders
    diff.loc["现金"] = [cash_cur, cash_w, np.nan]
    diff["目标差（百分点）"] = (diff["目标权重"] - diff["当前权重"]) * 100
    for c in ["当前权重", "目标权重"]:
        diff[c] = diff[c].map(fmt_pct)
    diff["目标差（百分点）"] = diff["目标差（百分点）"].map(lambda v: f"{v:+.2f}")
    diff["试算成交额 (USD)"] = diff["试算成交额 (USD)"].map(lambda v: f"{v:+,.2f}" if pd.notna(v) else "—")
    st.dataframe(diff.rename_axis("标的").reset_index(), width="stretch", hide_index=True)
    buy, sell = orders[orders > 0].sum(), -orders[orders < 0].sum()
    order_count = np.count_nonzero(orders)
    st.caption(f"按侧栏账户规模 ${capital:,.0f} 与当前持仓配置（可在本节上方编辑）折算，非回测成交："
               f"买入 ${buy:,.2f}、卖出 ${sell:,.2f}，共 {order_count} 笔；"
               f"固定手续费 ${order_count * p['fee_per_order']:,.2f}，滑点 ${(buy + sell) * p['slippage']:,.2f}，"
               f"附加佣金 ${(buy + sell) * p['commission']:,.2f}。已考虑调仓阈值及可用现金；现金本身不是订单。")

    st.subheader("回测最近一次实际成交")
    if not result.trades.empty:
        last_date = result.trades["date"].max()
        last_trades = result.trades.loc[result.trades["date"] == last_date]
        fixed = last_trades["fee_usd"].sum()
        slip = last_trades["slippage_usd"].sum()
        extra = last_trades["proportional_fee_usd"].sum() if "proportional_fee_usd" in last_trades else 0.0
        st.caption(f"{last_date} · {len(last_trades)} 笔 · 成交总额 ${last_trades['amount'].abs().sum():,.2f} · "
                   f"总成本 ${fixed + slip + extra:,.2f}（固定手续费 ${fixed:,.2f}、滑点 ${slip:,.2f}、附加佣金 ${extra:,.2f}）")
        st.dataframe(trade_table(last_trades), width="stretch", hide_index=True)
    else:
        st.caption("本回测区间没有实际成交，也未收取交易费用。")

# ------------------------------------------------------------ 调仓记录
with tab4:
    st.subheader("历史调仓明细（最近 200 条）")
    if not result.trades.empty:
        st.dataframe(trade_table(result.trades.tail(200).iloc[::-1]), width="stretch", hide_index=True)
    else:
        st.info("暂无实际成交")
    fig = go.Figure(go.Bar(x=result.turnover.index, y=result.turnover * 100,
                           marker_color=GREY, name="换手率"))
    fig.update_layout(**PLOT_LAYOUT, title="每日实际成交额 / 成交前净值", yaxis_title="换手率 (%)")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------ 股票池与数据
with tab5:
    a, b = st.columns(2)
    with a:
        st.metric("美股 ETF 池", len(uni))
        st.metric("当前持仓标的", int(uni["held"].sum()))
        st.metric("已缓存行情标的", status["cached_symbols"])
        st.metric("最新行情日（交易日）", status["panel_date"] or "-")
    with b:
        st.markdown("""
        **股票池**：仅美股 ETF（50 只），已移除全部个股。包含宽基、行业主题、
        债券、黄金/另类、海外与单一国家 ETF，其中 QQQ、VXUS、EWY、GLDM、SGOV
        为你当前持仓的标的，已加入池中。池定义在 `config.ETF_POOL`，静态配置无需在线抓取成分。

        **数据源**：StockAnalysis 免费日线接口（近 5 年，含复权收盘价）为主源；
        Yahoo Finance chart v8 为备用源，用于尽力补更长历史（易被限流）。

        **每日自动更新**：收盘后运行 `daily_update.py`，拉取最新行情、合并进本地
        parquet 缓存、重建价格面板，并预计算每种策略的双周和月度回测，
        写入 `reports/latest.json`。侧栏按钮只更新行情与模拟盘。
        """)
    st.subheader("股票池明细")
    st.dataframe(uni.rename(columns={"ticker": "代码", "company": "名称", "sector": "行业/分类",
                                     "asset_type": "类型", "group": "分组", "defensive": "短债/债券",
                                     "held": "当前持仓"}),
                 width="stretch", hide_index=True, height=360)
    if cfg.LATEST_REPORT.exists():
        try:
            rep = json.loads(cfg.LATEST_REPORT.read_text())
        except (OSError, ValueError):
            st.caption("最近报告暂时无法读取，侧栏回测不受影响。")
        else:
            funded_report = rep.get("monthly_contribution_strategies", {})
            scenarios = "不追加 / 每月追加 $1,000" if funded_report else "不追加"
            st.caption(f"最近报告：{timefmt.beijing(rep.get('generated_at'))} · 最新行情日 {rep.get('panel_date')} · 场景：{scenarios}"
                       f" · 最近行情更新成功 {rep.get('update', {}).get('ok', '—')} 个标的")
            if funded_report:
                st.subheader("日报：不追加与每月追加 1,000 美元对照")
                st.caption("使用日报保存的默认参数，不随侧栏变更。金额单位为美元，净盈亏 = 期末资产 − 累计本金；"
                           "年化收益和最大回撤使用时间加权净值。")
                comparison = []
                for strategy_key in ORDER:
                    for report_freq in ("2W", "ME"):
                        for report_set in (rep.get("strategies", {}), funded_report):
                            entry = report_set.get(f"{strategy_key}|{report_freq}")
                            if not entry:
                                continue
                            rm = entry["metrics"]
                            comparison.append({
                                "策略": entry["name"], "调仓": "双周" if report_freq == "2W" else "月度",
                                "每月追加": entry["params"].get("monthly_contribution", 0),
                                "累计本金": rm.get("total_invested_usd"), "策略期末资产": rm.get("final_value"),
                                "策略净盈亏": rm.get("net_profit_usd"), "基准净盈亏": rm.get("benchmark_net_profit_usd"),
                                "年化收益 (%)": 100 * rm["cagr"], "最大回撤 (%)": 100 * rm["max_drawdown"],
                            })
                st.dataframe(pd.DataFrame(comparison).round(2), width="stretch", hide_index=True)
    if status["failed_tickers"]:
        st.warning(f"上次更新失败标的：{', '.join(status['failed_tickers'])}")

# ------------------------------------------------------------ 策略详解
PARAM_LABELS = {
    "rebalance_freq": "调仓检查频率：ME 月末 / 2W 双周", "rebalance_band": "权重偏差阈值（小数，0.10=10 个百分点）",
    "core_asset": "核心标的", "core_weight": "核心腿内部的核心占比",
    "satellite_weight": "卫星腿占组合的比例", "satellite_basket": "卫星候选篮子",
    "satellite_ma": "卫星腿趋势均线（交易日）", "momentum_lookback": "动量回看窗口（交易日）",
    "momentum_skip": "动量跳过最近 N 日", "long_momentum": "长动量窗口（诊断用）",
    "vol_lookback": "波动率窗口（交易日）", "ma_window": "大盘择时均线（交易日）",
    "weighting": "卫星加权方式", "max_weight": "单标的权重上限",
    "max_ann_vol": "标的可交易的最大年化波动", "min_history": "标的最少历史天数",
    "buffer_mult": "留任缓冲倍数", "regime_filter": "是否启用大盘择时降仓",
    "defensive_asset": "防御/现金替代标的", "exposure_floor": "弱市保留的风险仓位",
    "top_n": "卫星持仓数", "alpha_on": "状态向好时核心腿占比", "alpha_off": "状态转弱时核心腿占比",
    "state_ma": "状态均线（交易日）", "state_momentum": "状态动量窗口（交易日）",
    "market_asset": "判断市场状态的标的", "core_ma": "核心腿均线（交易日）",
    "vol_window": "波动预算窗口（交易日）", "momentum_vol_window": "动量腿波动窗口（交易日）",
    "target_vol": "目标年化波动", "risk_months": "满额暴露的月份",
    "off_season_exposure": "淡季（6–9 月）暴露倍数", "gold_share": "余款中 GLDM 的比例",
    "gold_ma": "黄金趋势均线（交易日；GLDM 未站上则黄金转 SGOV，0=关闭）",
    "fee_per_order": "每笔固定手续费 (USD)", "slippage": "单边滑点（小数）",
    "basket": "动量候选篮子", "gold_asset": "防御仓中的黄金标的",
    "vol_estimator": "波动估计方式（roll 普通 / down 下行）",
    "short_window": "下行波动的短窗口（交易日）", "short_weight": "下行波动短窗口权重",
    "target_hold": "目标迟滞阈值（目标权重变化不足此值时沿用上期，小数）",
}

STRATEGY_GUIDES = {
    "qqq_sector_alpha": {
        "intro": "固定 60% QQQ 核心 + 40% 单只科技动量卫星，核心不择时、不降仓。",
        "steps": [
            "篮子为 SMH/SOXX/VGT/XLK/IGV；用复权收盘价算 63 日动量 `P_T / P_(T-63) − 1`、100 日均线、63 日年化波动（日收益滚动标准差 × √252）、历史有效天数。",
            "合格条件（同时满足）：收盘价 > 100 日均线、63 日动量 > 0、历史 ≥ 252 日、年化波动 ≤ 60%。",
            "合格者按 63 日动量降序取第 1 名（`top_n=1`，`buffer_mult=1` 无留任缓冲）；一只都不合格时，卫星 40% 全部转 SGOV。",
            "权重：QQQ 固定 `1 − satellite_weight` = 60%；卫星 40% 按逆波动率 `1/vol` 归一化分配（单标的上限 60%），只选 1 只时即全额给它。",
            "可选开关（默认关）：`regime_filter` 打开后，QQQ 跌破 200 日均线时把风险仓位乘 50%，余下转 SGOV。",
        ],
        "params": ["rebalance_freq", "rebalance_band", "core_asset", "satellite_weight",
                   "satellite_basket", "momentum_lookback", "satellite_ma", "vol_lookback",
                   "min_history", "max_ann_vol", "top_n", "weighting", "max_weight",
                   "regime_filter", "ma_window", "exposure_floor"],
        "notes": "行业集中度高，收益依赖成长股行情；band=0，检查日只要目标变化就成交。核心腿始终承担纳指风险。",
    },
    "vol_target_alpha": {
        "intro": "核心腿与动量腿按市场状态混合，叠加日历暴露、8.5% 波动预算与带均线过滤的黄金配置。",
        "steps": [
            "**核心腿**：QQQ 占 60%、科技腿占 40%。QQQ 在 100 日均线上且历史 ≥ 252 日，60% 给 QQQ，否则给 SGOV；科技腿从 SMH/SOXX/VGT/XLK/IGV 按 63 日动量选最强 1 只（价 > 100 日均线、动量 > 0、历史 ≥ 252 日、126 日年化波动 ≤ 75%），按 `1/vol` 归一化，无合格转 SGOV。",
            "**动量腿**：从 19 只风险资产（QQQ/SPY/RSP/AVUV/IWM/VTI/VXUS、5 只科技、XLV/XLF/XLE/XLI、VNQ/EWY/EWJ；已移出 GLD/GLDM，黄金只在余款中配置）按 63 日动量选最强 1 只；筛选同上但波动用 63 日窗口，权重上限 60%，留任缓冲 1.5；余款与无合格时都转 SGOV。",
            "**状态混合**：QQQ 在 100 日均线上且 252 日动量 > 0 时，核心腿占 25%、动量腿 75%；否则核心腿占 95%、动量腿 5%。",
            "**日历**：信号日在 10、11、12、1、2、3、4、5 月满额暴露；6–9 月把整组权重乘 0.60。",
            "**波动预算**：把上述目标按日展开（前一日权重 × 当日收益）算组合收益，取 126 日滚动标准差 × √252 得已实现波动；`暴露 = min(1, 0.085 / 已实现波动)`，各权重乘该暴露。",
            "**余款配置**：剩余现金（含已有 SGOV）按 70% SGOV + 30% GLDM 分配；GLDM 未站上 100 日均线时，黄金部分全部转入 SGOV；最后由成交引擎按 10 个百分点阈值决定是否真的调仓。",
        ],
        "params": ["rebalance_freq", "rebalance_band", "core_weight", "alpha_on", "alpha_off",
                   "state_ma", "state_momentum", "market_asset", "momentum_lookback",
                   "vol_window", "momentum_vol_window", "target_vol", "risk_months",
                   "off_season_exposure", "gold_share", "gold_ma", "min_history", "max_ann_vol",
                   "max_weight", "buffer_mult"],
        "notes": "默认窗口（2023-01-03 至 2026-12-31，每月入金 $1000）年化 27.28%、最大回撤 -6.68%、Sharpe 2.33、Calmar 4.09、177 笔；费用加倍 26.31% / -6.74%，双周 24.16% / -8.13%，22 年长历史 9.22% / -22.68%。黄金趋势过滤是看到 2026 年黄金下跌后才加的，近四年的改善带事后成分；22 年里它让回撤由 -23.77% 略收窄到 -22.68%、年化由 9.59% 降到 9.22%，作用是控制风险而非提高收益。黄金的波动与回撤接近股票，不算防御资产。日历与状态开关有样本内拟合风险；目标波动是仓位缩放依据，不是亏损上限。默认月度检查，10 个百分点阈值会跳过小幅漂移。",
    },
    "adaptive_growth": {
        "intro": "控波族的中等暴露版本：状态自适应混合 + 日历暴露 + 下行波动预算 + 带均线过滤的黄金配置，"
                 "15% 回撤约束只作用于最近五年，按「每月入金 $1000 + 兼顾抗过拟合」口径选出。",
        "steps": [
            "**核心腿**：QQQ 占 60%、科技腿占 40%。QQQ 在 100 日均线上且历史 ≥ 252 日，60% 给 QQQ，否则给 SGOV；科技腿从 SMH/SOXX/VGT/XLK/IGV 按 63 日动量选最强 1 只（价 > 100 日均线、动量 > 0、历史 ≥ 252 日、126 日年化波动 ≤ 75%），按 `1/vol` 归一化，无合格转 SGOV。",
            "**动量腿**：从 19 只风险资产（QQQ/SPY/RSP/AVUV/IWM/VTI/VXUS、5 只科技、XLV/XLF/XLE/XLI、VNQ/EWY/EWJ；已移出 GLD/GLDM）按 63 日动量选最强 1 只；筛选同上但波动用 63 日窗口，权重上限 60%，留任缓冲 1.5；余款与无合格时都转 SGOV。",
            "**状态混合**：QQQ 在 100 日均线上且 252 日动量 > 0 时，全部交给动量腿（核心腿 0%）；否则核心腿占 95%、动量腿 5%。",
            "**日历**：信号日在 10、11、12、1、2、3、4、5 月满额暴露；6–9 月把整组权重乘 0.70。",
            "**下行波动预算**：把上述目标按日展开（前一日权重 × 当日收益）算组合收益，只取负收益部分，分别算 126 日与 21 日 `√(下行收益平方均值 × 252) × √2`，按 25% / 75% 加权得已实现下行波动；`暴露 = min(1, 0.12 / 下行波动)`，各权重乘该暴露。上涨波动不压仓位。",
            "**目标迟滞**：若本期目标权重相对上期目标的最大变化不足 6 个百分点，则整组沿用上期目标，避免小幅抖动触发调仓；只用已生成的当期与上期目标，不含未来数据。",
            "**余款配置**：剩余现金（含已有 SGOV）按 50% SGOV + 50% GLDM 分配；GLDM 未站上 100 日均线时，黄金部分全部转入 SGOV（在目标迟滞之后执行）；最后由成交引擎按 3 个百分点阈值决定是否真的调仓。",
        ],
        "params": ["rebalance_freq", "rebalance_band", "core_weight", "alpha_on", "alpha_off",
                   "state_ma", "state_momentum", "market_asset", "momentum_lookback",
                   "vol_window", "momentum_vol_window", "target_vol", "vol_estimator",
                   "short_window", "short_weight", "target_hold", "risk_months",
                   "off_season_exposure", "gold_share", "gold_ma", "min_history", "max_ann_vol",
                   "max_weight", "buffer_mult"],
        "notes": "15% 回撤约束只要求最近五年。默认窗口（2023-01-03 至 2026-12-31，每月入金 $1000）年化 47.67%、最大回撤 -10.64%、期末 $282,342、Sharpe 2.45、Calmar 4.48、156 笔；最近五年全窗口 36.53% / -10.63%，费用加倍 45.79% / -10.79%，双周 38.09% / -10.95%，22 年长历史 13.59% / -31.06%（不受本约束覆盖）。黄金趋势过滤是看到 2026 年黄金下跌后才加的，近四年的改善带事后成分；22 年里它让回撤由 -31.58% 略收窄到 -31.06%、年化由 13.77% 降到 13.59%，作用是控制风险而非提高收益。黄金的波动与回撤接近股票，不算防御资产。牛市不开核心腿使策略更依赖动量腿，参数多在近几年行情上选出，样本内拟合风险仍在；下行波动预算不是亏损上限。",
    },
}


def repro_steps(key: str) -> list:
    d = default_params(key)
    freq = "ME（每月最后一个交易日）" if d["rebalance_freq"] == "ME" else "2W（双周桶最后一个交易日）"
    band = 100 * d["rebalance_band"]
    return [
        "**数据**：`data_cache/panel_adj_close.parquet`，50 只 ETF 的复权收盘价，留 ≥ 252 个交易日预热。",
        f"**日历**：`rebalance_dates(panel.dates, freq)`，当前默认 `{freq}`；ME 按 (年,月) 分组取最后一个交易日，2W 按 (ISO 年, (ISO 周号−1)//2) 分桶取最后一个交易日。",
        "**算信号**：每个信号日 T 收盘后，只用 ≤ T 的数据按上面的规则算目标权重；面板最后一天的临时信号不成交。",
        f"**成交**：T+1 收盘按目标权重调仓，每笔 $2 固定费 + 单边 0.10% 滑点（`fee_per_order`={d['fee_per_order']:g}、`slippage`={d['slippage']:g}）；权重偏差阈值 {band:g} 个百分点，名单不变且偏差未达阈值时整次跳过；缺报价或资金不足也不硬性成交。",
        "**持有**：两次成交之间份额不变、权重随价格漂移；买入资金不足按比例缩量，现金不计息。",
        "**核对**：界面「当期选股」看最新目标、「调仓记录」看已成交；命令行用 `python daily_update.py --report-only` 或 `runner.evaluate(key, overrides)` 复算。",
    ]


with tab6:
    st.subheader("策略详解：规则、参数与复现")
    info = pd.DataFrame([{
        "策略": SPECS[k].name, "定位": SPECS[k].badge, "风险": SPECS[k].risk,
        "默认规则": SPECS[k].summary, "取舍": SPECS[k].rationale,
    } for k in ORDER])
    st.dataframe(info, width="stretch", hide_index=True)
    subtabs = st.tabs([f"{SPECS[k].badge}｜{SPECS[k].name}" for k in ORDER])
    for sub, k in zip(subtabs, ORDER):
        guide = STRATEGY_GUIDES[k]
        with sub:
            st.markdown(f"**{SPECS[k].badge} · 风险 {SPECS[k].risk}**　{guide['intro']}")
            st.markdown("**完整规则**（每个调仓信号日 T，只用 T 及之前的数据）")
            for i, line in enumerate(guide["steps"], 1):
                st.markdown(f"{i}. {line}")
            st.markdown("**默认参数**（侧栏可改，改动只影响当前回测）")
            d = default_params(k)
            st.dataframe(pd.DataFrame([{
                "参数": x, "默认值": str(d.get(x, "-")), "含义": PARAM_LABELS.get(x, ""),
            } for x in guide["params"]]), width="stretch", hide_index=True)
            st.markdown("**照此复现**")
            for i, line in enumerate(repro_steps(k), 1):
                st.markdown(f"{i}. {line}")
            st.caption(guide["notes"])
    st.caption("双周和月度只是同一策略的两种调仓频率。指标随区间、频率和成本变化，详见「绩效指标」页。")

# ------------------------------------------------------------ 模拟交易
with tab7:
    st.subheader("模拟交易盘（前向逐日推进）")
    pconf = paper_store.load_config()
    state = paper_store.load_state()
    if pconf["strategy_key"] not in SPECS:
        st.warning("原模拟盘策略已下架。历史记录未修改，请选择新策略后手动建立或重建账户。")
        pconf = {**pconf, "strategy_key": paper_store.default_config()["strategy_key"], "overrides": {}}
        if state is None:
            pconf["strategy_key"] = st.selectbox("新模拟盘策略", ORDER, format_func=lambda k: SPECS[k].name)
    summ = paper_engine.summary(state) if state else {}
    account = state or pconf
    if account["strategy_key"] in SPECS:
        paper_params = {**default_params(account["strategy_key"]), **(account.get("overrides") or {})}
        st.caption(f"模拟账户独立于侧栏回测：每只 ETF 每笔固定手续费 ${paper_params['fee_per_order']:.2f}，"
                   f"滑点 {fmt_pct(paper_params['slippage'])}，附加佣金 {fmt_pct(paper_params['commission'])}，"
                   f"调仓阈值 {100 * paper_params['rebalance_band']:g} 个百分点。"
                   "周期末信号在下一交易日收盘评估，未成交不收费。")
    st.caption("模拟盘使用复权收盘价，现金不计息。此处 QQQ 仅为不扣建仓成本的持有对照；"
               "“起始持仓不动”保持开户时的份额与现金，若以全现金开户则始终持有现金。"
               "二者不是回测页扣除建仓费的基准。")

    if state is None:
        mode = "当前持仓 + 现金" if pconf["initial_mode"] == "current_holdings" else "全现金"
        st.info(f"尚无模拟盘，点击按钮按配置以{mode}建立账户。")
        if st.button("建立模拟盘", type="primary"):
            paper_engine.advance_to_latest(panel, pconf)
            st.rerun()
    else:
        c = st.columns(4)
        with c[0]: kpi("模拟盘总资产", f"${summ.get('nav', 0):,.0f}", f"起始 ${state['initial_capital']:,.0f}")
        with c[1]: kpi("累计投入本金", f"${summ.get('total_invested_usd', state['initial_capital']):,.0f}",
                       f"入金 {summ.get('contribution_count', 0)} 次 / ${summ.get('contributions_usd', 0):,.0f}")
        with c[2]: kpi("累计净盈亏", f"${summ.get('net_profit_usd', 0):,.0f}", "资产 − 累计投入（已扣费用）")
        with c[3]: kpi("累计收益 (TWR)", fmt_pct(summ.get("total_return")),
                       f"年化 {fmt_pct(summ.get('ann_return'))}")
        c = st.columns(4)
        with c[0]: kpi("相对 QQQ", fmt_pct(summ.get("excess_vs_qqq")),
                       f"QQQ {fmt_pct(summ.get('qqq_return'))}")
        with c[1]: kpi("相对持仓不动", fmt_pct(summ.get("excess_vs_hold")),
                       f"不动 {fmt_pct(summ.get('hold_return'))}")
        with c[2]: kpi("运行交易日", f"{summ.get('days', 0)}",
                       f"{summ.get('start_date')} ~ {summ.get('last_date')}")
        with c[3]: kpi("交易 / 累计成本", f"{summ.get('trades', 0)} 笔",
                       f"${summ.get('cost_total', 0):,.2f}")
        st.caption(f"账簿成本：固定手续费 ${summ['fixed_fees_usd']:,.2f}、滑点 ${summ['slippage_usd']:,.2f}、"
                   f"附加佣金 ${summ['proportional_fee_usd']:,.2f}、旧流水未拆分成本 ${summ['legacy_unitemized_cost_usd']:,.2f}。")
        nxt = paper_engine.next_rebalance(panel, state["rebalance_freq"], state["last_date"])
        account_key = state["strategy_key"]
        account_name = SPECS[account_key].name if account_key in SPECS else f"{account_key}（已下架）"
        st.caption(f"当前策略：{account_name}｜"
                   f"{'双周' if state['rebalance_freq'] == '2W' else '月度'}调仓｜"
                   f"每月追加 ${float(state.get('monthly_contribution', 0) or 0):,.0f}｜"
                   f"下一次调仓：{nxt or '待新行情数据（已推进到最新交易日）'}")

        navdf = account_view(state, pd.DataFrame(state["nav_history"]))
        if len(navdf) > 1:
            f1, f2 = account_charts(navdf, "模拟盘")
            st.plotly_chart(f1, width="stretch")
            st.plotly_chart(f2, width="stretch")
        else:
            st.info("模拟盘刚建立，尚无新交易日数据。每日收盘后的自动任务会推进一天；"
                    "要看更长历史，请切到「历史回放」页。")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**当前持仓账簿**")
            ht = paper_engine.holdings_table(state, panel)
            if len(ht):
                hshow = ht.copy()
                hshow["weight"] = hshow["weight"].map(fmt_pct)
                for c in ["shares", "price", "value", "net_bought", "cost_basis", "pnl"]:
                    hshow[c] = hshow[c].round(2)
                st.dataframe(hshow.rename(columns={
                    "ticker": "代码", "shares": "份额", "price": "复权价", "value": "市值",
                    "weight": "权重", "net_bought": "净买入", "cost_basis": "成本基准",
                    "pnl": "浮动盈亏"}), width="stretch", hide_index=True)
            st.caption(f"现金 ${state['cash']:,.2f}；成交价按复权价计（含分红再投）。")
        with c2:
            st.markdown("**交易流水（最近 200 笔）**")
            tr = pd.DataFrame(state["trades"])
            if len(tr):
                st.dataframe(trade_table(tr.tail(200).iloc[::-1]), width="stretch", hide_index=True)
                st.caption("旧流水可能未记录逐笔费用分项，未按新费率回填。")
            else:
                st.caption("尚无实际成交。")

        with st.expander("模拟盘账户配置（独立于侧栏回测）"):
            nc_key = st.selectbox("策略", ORDER, index=ORDER.index(pconf["strategy_key"]),
                                  format_func=lambda k: SPECS[k].name, key="pc_key")
            nc_freq = st.radio("调仓频率", ["2W", "ME"], horizontal=True,
                               index=["2W", "ME"].index(pconf["rebalance_freq"]), key="pc_freq")
            nc_cap = st.number_input("初始资金 (USD)", 1000, 10_000_000,
                                     int(pconf["initial_capital"]), 500, key="pc_cap")
            nc_mode = st.selectbox("起始状态", ["current_holdings", "cash"],
                                   index=0 if pconf["initial_mode"] == "current_holdings" else 1,
                                   format_func=lambda x: "当前持仓 + 现金" if x == "current_holdings" else "全部现金",
                                   key="pc_mode")
            nc_start = st.date_input("模拟起始日（需重建生效）",
                                     pd.Timestamp(pconf.get("start_date") or panel.dates[-1]).date(),
                                     min_value=pd.Timestamp(panel.dates[0]).date(),
                                     max_value=pd.Timestamp(panel.dates[-1]).date(),
                                     key="pc_start",
                                     help="非交易日自动取此前最近交易日；设为最新行情日则从该日建仓。")
            nc_amount = st.number_input("每月追加 (USD)", min_value=0,
                                        value=int(float(state.get("monthly_contribution",
                                                                  pconf.get("monthly_contribution", 0)) or 0)),
                                        step=100, key="pc_amount",
                                        help="起始月不追加；从次月起每月首个交易日收盘前入金，现金参与当日调仓。")
            st.caption("「保存入金设定」不重建账户，历史账簿保持不变，从下一个月首开始生效；"
                       "「保存并重建」会清空账簿，按起始日、策略、频率与月供重新开始。"
                       "这些配置只作用于模拟盘，不改侧栏回测；云端容器写入为临时，长期生效需在 GitHub 网页编辑 `paper/config.json`。")
            b1, b2 = st.columns(2)
            with b1:
                if st.button("保存入金设定（不重建账户）"):
                    conf = {**pconf, "monthly_contribution": float(nc_amount)}
                    paper_store.save_config(conf)
                    state["monthly_contribution"] = float(nc_amount)
                    paper_store.save_state(state)
                    st.cache_data.clear()
                    st.rerun()
            with b2:
                if st.button("保存并重建模拟盘"):
                    newconf = {**pconf, "strategy_key": nc_key, "rebalance_freq": nc_freq,
                               "initial_capital": float(nc_cap), "initial_mode": nc_mode,
                               "monthly_contribution": float(nc_amount),
                               "start_date": str(nc_start)}
                    paper_store.save_config(newconf)
                    paper_store.clear()
                    paper_engine.advance_to_latest(panel, newconf)
                    st.cache_data.clear()
                    st.rerun()
        show_month_detail(navdf, state)

# ------------------------------------------------------------ 历史回放
with tab8:
    st.subheader("历史回放：如果更早开始按这个策略做")
    st.caption("用与模拟盘完全相同的账簿、成本与信号口径，把起点放到历史某一天，"
               "推进到选定截止日（默认当天，北京时间；晚于数据日等价于最新行情日）。"
               "起始日默认 2026-01-01，非交易日自动取此前最近交易日；"
               "起始持仓默认按所选策略在起始日之前最近一次已确认信号的目标权重建仓，避免被当前持仓主导早期曲线。"
               "这是基于历史数据的假设推演，不是真实前向交易；本页控件只影响这次推演，不改回测或模拟盘账簿。")
    rp_base = paper_store.load_config()
    r1, r2, r3, r4 = st.columns([1, 1, 1, 1])
    with r1:
        rp_start = st.date_input("回放起始日", pd.Timestamp("2026-01-01").date(),
                                 min_value=pd.Timestamp(panel.dates[0]).date(),
                                 max_value=pd.Timestamp(panel.dates[-1]).date())
    with r2:
        rp_end = st.date_input("回放截止日", TODAY_BJ,
                               min_value=pd.Timestamp(panel.dates[0]).date(),
                               max_value=TODAY_BJ)
    with r3:
        rp_key = st.selectbox("回放策略", ORDER, index=ORDER.index(rp_base["strategy_key"]),
                              format_func=lambda k: SPECS[k].name, key="rp_key")
    with r4:
        rp_freq = st.radio("回放调仓频率", ["2W", "ME"], horizontal=True,
                           index=["2W", "ME"].index(rp_base["rebalance_freq"]), key="rp_freq")
    r5, r6 = st.columns([1, 3])
    with r5:
        rp_mode = st.selectbox("起始持仓", ["strategy", "current_holdings", "cash"],
                               format_func=lambda x: {"strategy": "策略目标持仓（推荐）",
                                                      "current_holdings": "当前持仓 + 现金",
                                                      "cash": "全部现金"}[x],
                               key="rp_mode",
                               help="策略目标持仓：按起始日之前最近一次已确认调仓信号的目标权重建仓；"
                                    "当前持仓：从你的真实持仓起步，等第一次调仓才切换；全部现金：等首次调仓建仓。")
        rp_amount = st.number_input("每月追加 (USD)", min_value=0, value=0, step=100,
                                    help="起始月不追加；从次月起每月首个交易日入金。", key="rp_amount")
    with r6:
        st.caption("「策略目标持仓」只用起始日及之前的数据生成信号，不含未来信息；历史不足以生成信号时自动退化为全现金起步。"
                   "起始月不追加，从次月起每月首个交易日收盘前入金，现金参与当日调仓；"
                   "QQQ 持有与起始持仓不动对照同额入金。收益、年化与超额均剔除入金（TWR），"
                   "期末资产与净盈亏包含入金；不影响真实模拟盘账簿。")
    if rp_end < rp_start:
        st.error("回放截止日不能早于回放起始日")
    else:
        if st.button("运行历史回放", type="primary"):
            rp_conf = {**rp_base, "strategy_key": rp_key, "rebalance_freq": rp_freq,
                       "initial_mode": rp_mode, "monthly_contribution": float(rp_amount)}
            st.session_state["rp"] = (json.dumps(rp_conf, sort_keys=True, default=str),
                                      str(rp_start), str(rp_end), float(rp_amount))
        rp = st.session_state.get("rp")
        if rp and len(rp) == 4 and rp[1:] == (str(rp_start), str(rp_end), float(rp_amount)):
            s_rp, nav_rp, rp_state = cached_replay(rp[0], rp[1], rp[2])
            df_rp = account_view(rp_state, nav_rp)
            rc = st.columns(4)
            with rc[0]: kpi("回放期末资产", f"${s_rp.get('nav', 0):,.0f}",
                            f"回放期末 {s_rp.get('last_date')}")
            with rc[1]: kpi("累计投入本金", f"${s_rp.get('total_invested_usd', 0):,.0f}",
                            f"入金 {s_rp.get('contribution_count', 0)} 次 / ${s_rp.get('contributions_usd', 0):,.0f}")
            with rc[2]: kpi("累计净盈亏", f"${s_rp.get('net_profit_usd', 0):,.0f}",
                            "资产 − 累计投入（已扣费用）")
            with rc[3]: kpi("累计收益 (TWR)", fmt_pct(s_rp.get("total_return")),
                            f"年化 {fmt_pct(s_rp.get('ann_return'))}")
            rc = st.columns(4)
            with rc[0]: kpi("相对 QQQ", fmt_pct(s_rp.get("excess_vs_qqq")),
                            f"QQQ {fmt_pct(s_rp.get('qqq_return'))}")
            with rc[1]: kpi("相对持仓不动", fmt_pct(s_rp.get("excess_vs_hold")),
                            f"不动 {fmt_pct(s_rp.get('hold_return'))}")
            with rc[2]: kpi("交易 / 累计成本", f"{s_rp.get('trades', 0)} 笔",
                            f"${s_rp.get('cost_total', 0):,.2f}")
            with rc[3]: kpi("运行交易日", f"{s_rp.get('days', 0)}",
                            f"{s_rp.get('start_date')} ~ {s_rp.get('last_date')}")

            f1, f2 = account_charts(df_rp, "历史回放")
            st.plotly_chart(f1, width="stretch")
            st.caption("「累计投入本金」为阶梯线，每次月首入金跃升；它与账户资产的差额即累计净盈亏。"
                       "「剔除入金 TWR 净值」按初始本金折算，用于比较不含入金的收益轨迹；"
                       "两个对照同样按相同金额入金，因此可直接比较。")
            st.plotly_chart(f2, width="stretch")
            show_month_detail(df_rp, rp_state)

            h1, h2 = st.columns(2)
            with h1:
                st.markdown("**回放期末持仓账簿**")
                ht = paper_engine.holdings_table(rp_state, panel)
                if len(ht):
                    hshow = ht.copy()
                    hshow["weight"] = hshow["weight"].map(fmt_pct)
                    for col in ["shares", "price", "value", "pnl"]:
                        hshow[col] = hshow[col].round(2)
                    st.dataframe(hshow[["ticker", "shares", "price", "value", "weight", "pnl"]].rename(columns={
                        "ticker": "代码", "shares": "份额", "price": "复权价",
                        "value": "市值", "weight": "权重", "pnl": "浮动盈亏"}),
                        width="stretch", hide_index=True)
            with h2:
                st.markdown("**成交流水（最近 200 笔）**")
                tr = pd.DataFrame(rp_state["trades"])
                if len(tr):
                    st.dataframe(trade_table(tr.tail(200).iloc[::-1]), width="stretch", hide_index=True)
                else:
                    st.caption("回放区间内无实际成交。")
            st.caption(f"成本拆分：固定手续费 ${s_rp.get('fixed_fees_usd', 0):,.2f}、"
                       f"滑点 ${s_rp.get('slippage_usd', 0):,.2f}、"
                       f"附加佣金 ${s_rp.get('proportional_fee_usd', 0):,.2f}。"
                       "信号在周期末确认、下一交易日收盘成交，缺报价或阈值未达时整次跳过。")
        else:
            st.caption("设定日期、策略、起始持仓与每月追加金额后点击「运行历史回放」查看结果。")

st.divider()
st.caption(f"最新行情日（交易日）{status['panel_date']}｜上次更新 {timefmt.beijing(status['last_update'])}｜"
           f"行情缓存 {status['cached_symbols']} 个标的｜本平台仅供研究使用，不构成投资建议。")

"""49 只 ETF 池的离线对照实验。不修改生产策略、缓存或模拟账户。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import run_backtest
from data import fetcher, store
from runner import build_context, default_params
from strategies import SignalResult, run_strategy

NEW_ETFS = ("AVUV", "RSP", "VTIP")
STYLE = ("QQQ", "RSP", "AVUV")
TECH = tuple(default_params("qqq_sector_alpha")["satellite_basket"])
SECTORS = ("XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY")
REQUIRED = tuple(dict.fromkeys((*NEW_ETFS, *TECH, *SECTORS, "QQQ", "SPY", "IWM", "SGOV", "GLDM")))
SCENARIOS = {"zero": (0,), "monthly": (1000,), "both": (0, 1000)}
PERIODS = {"全期": ("2023-01-03", "2026-12-23"), "前段": ("2023-01-03", "2024-12-31"),
           "后段": ("2025-01-02", "2026-12-23")}
CASES = {
    "原进攻": ("qqq_sector_alpha", {}),
    "SPY核心对照": ("qqq_sector_alpha", {"core_asset": "SPY"}),
    "RSP核心": ("qqq_sector_alpha", {"core_asset": "RSP"}),
    "IWM核心对照": ("qqq_sector_alpha", {"core_asset": "IWM"}),
    "AVUV核心": ("qqq_sector_alpha", {"core_asset": "AVUV"}),
    "风格轮动": ("qqq_sector_alpha", {}),
    "原控波": ("vol_target_alpha", {}),
    "RSP控波": ("vol_target_alpha", {"core_asset": "RSP"}),
    "原防守": ("cash_core_band", {}),
    "通胀防守": ("cash_core_band", {}),
    # 预设，不扫参：60% SPY；40% 等配至多两只合格行业 ETF，仅一只则占 40%，无则 SGOV。
    # 沿用进攻策略的动量、均线、风险筛选；合格前 3 名内优先留任，2 个百分点再平衡阈值。
    "均衡双卫星": ("qqq_sector_alpha", {"core_asset": "SPY", "satellite_basket": SECTORS,
                                     "top_n": 2, "weighting": "equal", "buffer_mult": 1.5,
                                     "rebalance_band": 0.02}),
}


def research_panel():
    # 只读取既有日历，避免缺缓存时意外重建；直接校验单标的行情，不用前填值成交。
    dates = pd.read_parquet(store.ADJ, columns=[]).index
    dates = dates[(dates >= "2021-12-27") & (dates <= PERIODS["全期"][1])]
    frames = {s: fetcher.read_local(s) for s in REQUIRED}
    for s, f in frames.items():
        if f is None or not f.index.is_unique:
            raise ValueError(f"缺少可用日线：{s}")
        raw = f.reindex(dates)[["adj_close", "close"]]
        if not np.isfinite(raw).all().all() or not raw.gt(0).all().all():
            raise ValueError(f"{s} 在研究日历中有缺价，请先核实行情")
    if (dates < PERIODS["全期"][0]).sum() < 252 or dates[-1] != pd.Timestamp(PERIODS["全期"][1]):
        raise ValueError("研究区间缺少预热或期末行情")
    return store.Panel(*(pd.DataFrame({s: f[field].reindex(dates) for s, f in frames.items()})
                         for field in ("adj_close", "close", "volume")))


def candidate_signal(name, ctx, key):
    base = run_strategy(key, ctx)
    if name not in ("风格轮动", "通胀防守"):
        return base
    weights = base.weights.copy()
    if name == "通胀防守":
        weights["VTIP"] = weights["SGOV"] / 2
        weights["SGOV"] -= weights["VTIP"]
    else:
        # 只调整核心；科技卫星沿用基线。最强的六个月回报不为正时核心转短债。
        scores = ctx.prices.loc[:, list(STYLE)].pct_change(126, fill_method=None).reindex(weights.index)
        core = 1 - ctx.params["satellite_weight"]
        weights["QQQ"] -= core
        for date, row in scores.iterrows():
            pick = row.idxmax() if row.notna().all() and row.max() > 0 else "SGOV"
            weights.at[date, pick] += core
    return SignalResult(weights, pd.DataFrame())


def _compare_scenarios(contributions):
    panel = research_panel()
    rows = []
    for freq in ("ME", "2W"):
        for name, (key, overrides) in CASES.items():
            params = {**default_params(key), **overrides, "rebalance_freq": freq}
            signal = candidate_signal(name, build_context(panel, params), key)
            for period, (start, end) in PERIODS.items():
                for amount in contributions:
                    result = run_backtest(panel, signal, {**params, "monthly_contribution": amount},
                                          start=start, end=end)
                    m = result.metrics
                    twr = result.twr_nav
                    rows.append({
                        "月入金USD": amount, "频率": freq, "策略": name, "区间": period,
                        "年化%": 100 * ((twr.iloc[-1] / twr.iloc[0]) ** (1 / m["years"]) - 1),
                        "回撤%": 100 * m["max_drawdown"], "波动%": 100 * m["ann_vol"],
                        "最差252日%": 100 * twr.pct_change(252, fill_method=None).min(),
                        "QQQ年化%": 100 * m["benchmark_cagr"], "交易笔数": m["trade_count"],
                        "年化换手倍数": m["annual_turnover"], "费用USD": m["transaction_cost_usd"],
                        "固定费USD": m["fixed_fees_usd"], "滑点USD": m["slippage_usd"],
                        "比例佣金USD": m["proportional_fee_usd"], "累计追加入金USD": m["contributions_usd"],
                        "累计投入USD": m["total_invested_usd"], "期末资产USD": m["final_value"],
                        "净盈亏USD": m["net_profit_usd"], "QQQ期末资产USD": m["benchmark_final_value"],
                    })
    return pd.DataFrame(rows)


def compare(monthly_contribution: float = 0) -> pd.DataFrame:
    """比较单一入金场景，默认不入金；收益、回撤和滚动指标均剔除外部现金流。"""
    return _compare_scenarios((monthly_contribution,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="both",
                        help="zero=无入金，monthly=每月1000美元，both=两者对照（默认）")
    parser.add_argument("--output", type=Path, metavar="FILE", help="另存 JSON 研究快照；默认只打印")
    args = parser.parse_args()
    contributions = SCENARIOS[args.scenario]
    results = _compare_scenarios(contributions)
    if args.output:
        snapshot = {"periods": PERIODS, "monthly_contribution_usd": list(contributions),
                    "initial_month_contributes": False,
                    "performance": "时间加权收益率（TWR），资产与盈亏单位美元；各区间独立从现金起步。",
                    "results": results.round(8).to_dict(orient="records")}
        args.output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False),
                               encoding="utf-8")
    print("年化、回撤和最差滚动252日基于费后时间加权收益（TWR）；净盈亏 = 期末资产 − 累计投入。")
    print(results.round(2).to_string(index=False))

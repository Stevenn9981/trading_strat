"""统一执行入口：组装 Context、运行策略与回测（app.py / daily_update.py 共用）。"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd

import config as cfg
from backtest import BacktestResult, run_backtest
from data import store, universe
from data.store import Panel
from strategies import SPECS, Context, SignalResult, rebalance_dates, run_strategy

COMMON_DEFAULTS = {
    "rebalance_freq": cfg.REBALANCE_FREQ,
    "initial_capital": cfg.INITIAL_CAPITAL,
    "monthly_contribution": 0.0,
    "fee_per_order": cfg.FEE_PER_ORDER,
    "commission": cfg.COMMISSION,
    "rebalance_band": 0.0,
    "slippage": cfg.SLIPPAGE,
    "benchmark": cfg.BENCHMARK,
    "risk_free": cfg.RISK_FREE,
    "start_date": cfg.DEFAULT_BACKTEST_START,
    "end_date": "",
}


def default_params(key: str) -> Dict:
    return {**COMMON_DEFAULTS, **SPECS[key].defaults}


def available_start(panel: Panel, warmup: int = 252) -> str:
    """按可用数据自动给出回测起点（留出 1 年指标预热）。"""
    if len(panel.dates) <= warmup:
        return str(panel.dates[0].date())
    return str(panel.dates[warmup].date())


def build_context(panel: Panel, params: Dict, uni: Optional[pd.DataFrame] = None) -> Context:
    dates = rebalance_dates(panel.dates, params.get("rebalance_freq", cfg.REBALANCE_FREQ))
    return Context(panel=panel, params=params,
                   universe=uni if uni is not None else universe.full_universe(),
                   rebalance_dates=dates)


def evaluate(key: str, overrides: Optional[Dict] = None,
             panel: Optional[Panel] = None) -> Tuple[BacktestResult, SignalResult]:
    params = {**default_params(key), **(overrides or {})}
    panel = panel or store.load_panel()
    start = params.get("start_date") or available_start(panel)
    end = params.get("end_date") or None
    if end and start and pd.Timestamp(end) < pd.Timestamp(start):
        raise ValueError("回测终点不能早于起点")
    # 截止日之后的价格和调仓日历都不进入信号生成；历史预热数据仍保留。
    ctx_panel = (Panel(*(df.loc[:pd.Timestamp(end)] for df in
                         (panel.adj_close, panel.close, panel.volume))) if end else panel)
    ctx = build_context(ctx_panel, params)
    signal = run_strategy(key, ctx)
    result = run_backtest(ctx_panel, signal, params, start=start, end=end)
    result.params["start_date"] = start
    result.params["end_date"] = end or ""
    return result, signal

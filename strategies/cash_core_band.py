"""81% 超短美债 + 9% 黄金 + 10% 纳指；调仓偏离阈值由成交引擎执行。

2026-12 长历史复核（2005–2026，22 年）：原 80/10/10、2pp 阈值年化 4.65%、回撤 -5.24%；
改为 81/9/10、4.5pp 阈值后年化 4.73%、回撤 -4.55%、Calmar 1.04（原 0.89），
交易从 102 笔降到 36 笔。默认窗口（2022-12 起）年化 8.66%、回撤 -3.29%、Sharpe 2.65。
"""
from __future__ import annotations

import pandas as pd

from .base import Context, SignalResult

KEY = "cash_core_band"
DEFAULTS = {"rebalance_band": 0.045}
ALLOCATION = {"SGOV": 0.81, "GLDM": 0.09, "QQQ": 0.10}


def generate(ctx: Context) -> SignalResult:
    dates = ctx.rebalance_dates
    weights = pd.DataFrame(0.0, index=dates, columns=ctx.prices.columns)
    for ticker, weight in ALLOCATION.items():
        if ticker in weights.columns:
            px = ctx.prices[ticker].reindex(dates)
            weights.loc[px.gt(0), ticker] = weight
    weights.index.name = "date"
    return SignalResult(weights, pd.DataFrame())

"""80% 超短美债 + 10% 黄金 + 10% 纳指；调仓偏离阈值由成交引擎执行。"""
from __future__ import annotations

import pandas as pd

from .base import Context, SignalResult

KEY = "cash_core_band"
DEFAULTS = {"rebalance_band": 0.02}
ALLOCATION = {"SGOV": 0.80, "GLDM": 0.10, "QQQ": 0.10}


def generate(ctx: Context) -> SignalResult:
    dates = ctx.rebalance_dates
    weights = pd.DataFrame(0.0, index=dates, columns=ctx.prices.columns)
    for ticker, weight in ALLOCATION.items():
        if ticker in weights.columns:
            px = ctx.prices[ticker].reindex(dates)
            weights.loc[px.gt(0), ticker] = weight
    weights.index.name = "date"
    return SignalResult(weights, pd.DataFrame())

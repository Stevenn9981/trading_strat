"""原目标波动率控波实现，仅供历史对照研究，不注册为正式策略。

原规则：60% QQQ 核心 + 40% 科技动量卫星，按过去 63 日组合波动把
scale = clip(18% / 已实现波动, 0, 1) 缩放仓位，余款转 SGOV。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
from . import qqq_sector_alpha
from .base import Context, SignalResult, finalize

DEFAULTS = {
    **qqq_sector_alpha.DEFAULTS,
    "rebalance_band": 0.02,
    "target_vol": 0.18,
    "vol_window": 63,
    "ballast_asset": cfg.CASH_PROXY,
}


def generate(ctx: Context) -> SignalResult:
    p = {**DEFAULTS, **ctx.params}
    base_sig = qqq_sector_alpha.generate(ctx)
    base = base_sig.weights
    rets = ctx.prices.pct_change().fillna(0.0)
    eff = base.reindex(rets.index).ffill().fillna(0.0).shift(1).fillna(0.0)
    port_ret = (eff * rets).sum(axis=1)
    realized = port_ret.rolling(int(p["vol_window"]), min_periods=40).std() * np.sqrt(252)
    ballast = p["ballast_asset"]
    rows, scales = {}, {}
    for d in base.index:
        v = realized.loc[d] if d in realized.index else np.nan
        scale = (1.0 if not np.isfinite(v) or v <= 0
                 else float(np.clip(float(p["target_vol"]) / v, 0.0, 1.0)))
        w = (base.loc[d] * scale).copy()
        if ballast in ctx.prices.columns:
            w[ballast] = w.get(ballast, 0.0) + max(0.0, 1.0 - w.sum())
        rows[d] = w
        scales[d] = scale
    diag = base_sig.diagnostics.copy()
    if len(diag):
        wmap = {(d, t): float(w.get(t, 0.0)) for d, w in rows.items()
                for t in w.index if w.get(t, 0.0) > 1e-6}
        diag["weight"] = [wmap.get((pd.Timestamp(r.date), r.ticker), 0.0)
                          for r in diag.itertuples()]
        diag["scale"] = pd.to_datetime(diag["date"]).map(scales)
    return finalize(rows, [diag] if len(diag) else [], list(ctx.prices.columns))

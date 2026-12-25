"""策略（超额推荐）：QQQ 核心 + 科技/半导体动量卫星。

结构：核心固定 QQQ 60%（与账户当前 QQQ 权重接近），剩余 40% 作为卫星，
按 3 个月动量在半导体/科技 ETF 中选最强的 1 只；若该篮子无一只处于
100 日均线上且动量为正，则卫星部分转 SGOV 短债。核心不择时、不降仓。

超额来源：纳斯达克 100 内部的高 beta 子板块（半导体/软件）在结构性上行期
显著跑赢 QQQ，用中期动量轮动捕捉这段分化；同时卫星在趋势破坏时自动转短债，
因此回撤不比满仓 QQQ 更大。代价是集中度与行业风险上升、收益依赖成长股行情，
存在明显的样本期偏差，务必结合「绩效指标」页的超额与回撤一起看。
"""
from __future__ import annotations

import pandas as pd

import config as cfg
from .base import (Context, SignalResult, allocate, annual_vol, apply_regime,
                   buffered_select, cross_rank, diag_frame, eligibility,
                   finalize, momentum, moving_average)

KEY = "qqq_sector_alpha"
DEFAULTS = {
    "core_asset": "QQQ",
    "satellite_weight": 0.40,
    "satellite_basket": ["SMH", "SOXX", "VGT", "XLK", "IGV"],
    "satellite_ma": 100,
    "top_n": 1,                 # 卫星数量
    "momentum_lookback": 63,    # 3 个月动量
    "momentum_skip": 0,
    "long_momentum": 126,
    "vol_lookback": 63,
    "ma_window": 200,
    "weighting": "inverse_vol",
    "max_weight": 0.60,
    "max_ann_vol": 0.60,
    "min_history": 252,
    "buffer_mult": 1.0,
    "regime_filter": False,     # 核心不择时，否则超额会被防御降仓吃掉
    "defensive_asset": cfg.CASH_PROXY,
    "exposure_floor": 0.50,
}


def generate(ctx: Context) -> SignalResult:
    p = {**DEFAULTS, **ctx.params}
    core = p["core_asset"]
    sat = float(p["satellite_weight"])
    defensive = p["defensive_asset"]
    basket = [t for t in p["satellite_basket"] if t in ctx.prices.columns]
    px = ctx.prices[basket]

    m = momentum(px, int(p["momentum_lookback"]), int(p["momentum_skip"]))
    ml = momentum(px, int(p["long_momentum"]), 0)
    vol = annual_vol(px, int(p["vol_lookback"]))
    ma = moving_average(px, int(p["satellite_ma"]))
    hist = px.notna().cumsum()
    rank_m = cross_rank(m)

    rows, diag = {}, []
    prev: set = set()
    for d in ctx.rebalance_dates:
        if d not in px.index:
            continue
        s = m.loc[d].dropna()
        healthy = ((px.loc[d] > ma.loc[d]) & (m.loc[d] > 0)
                   & eligibility(hist, vol, d, int(p["min_history"]), float(p["max_ann_vol"])))
        s = s[healthy.reindex(s.index).fillna(False)]
        selected = buffered_select(s, prev, int(p["top_n"]), float(p["buffer_mult"]))
        prev = set(selected)

        w = pd.Series({core: 1.0 - sat}, dtype=float)
        if selected:
            part = allocate(selected, p["weighting"], vol.loc[d],
                            float(p["max_weight"]), px, d) * sat
            for t, v in part.items():
                w[t] = w.get(t, 0.0) + v
        else:
            w[defensive] = w.get(defensive, 0.0) + sat
        if p.get("regime_filter", False):
            w = apply_regime(ctx, w, d, defensive, float(p["exposure_floor"]))
        rows[d] = w
        detail = pd.DataFrame({
            "score": rank_m.loc[d].reindex(selected),
            "momentum_6m": m.loc[d].reindex(selected),
            "momentum_long": ml.loc[d].reindex(selected),
            "ann_vol": vol.loc[d].reindex(selected),
            "above_ma": (px.loc[d] > ma.loc[d]).reindex(selected),
        }, index=selected)
        diag.append(diag_frame(d, detail, w))
    return finalize(rows, diag, list(ctx.prices.columns))

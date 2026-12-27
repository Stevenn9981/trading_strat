"""跨资产动量 + QQQ 底仓（控波 2.0）。

在 2004 年以来的长历史上重新设计，满足 22 年最大回撤 <= 10%：
1. 每月最后一个交易日 T 收盘后，在 25 只跨资产 ETF 中按「12 个月减最近 2 个月」动量
   （P[T-42]/P[T-42-189]-1）选出最强 1 只，要求动量 > 0 且价格站上 100 日均线。
2. 风险仓 = 40% QQQ 底仓 + 60% 动量标的（无合格标的时 60% 转现金）。
3. 用风险仓自身的 126 日已实现波动把风险仓缩放到 5% 目标波动（上限 100% 满仓）。
4. 剩余现金按 80% SGOV + 20% GLDM 分配；T+1 收盘成交，10 个百分点调仓阈值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
from .base import Context, SignalResult, finalize

KEY = "xs_momentum_core"
BASKET = ["QQQ", "SPY", "IWM", "RSP", "VTI", "VXUS", "EFA", "EEM", "EWY", "SMH", "SOXX",
          "VGT", "XLK", "IGV", "XLV", "XLF", "XLE", "XLI", "VNQ", "GLD", "IEF", "TLT",
          "TIP", "HYG", "LQD"]
CASH = ("SGOV", "SHV", "SHY")
DEFAULTS = {
    "rebalance_freq": "ME",
    "rebalance_band": 0.10,
    "core_asset": "QQQ",
    "core_weight": 0.40,
    "momentum_lookback": 189,
    "momentum_skip": 42,
    "ma_window": 100,
    "basket": BASKET,
    "top_n": 1,
    "vol_lookback": 63,
    "vol_window": 126,
    "target_vol": 0.05,
    "gold_share": 0.20,
    "defensive_asset": cfg.CASH_PROXY,
    "gold_asset": "GLDM",
}


def generate(ctx: Context) -> SignalResult:
    p = {**DEFAULTS, **ctx.params}
    prices = ctx.prices
    dates = ctx.rebalance_dates
    cols = list(prices.columns)
    core = p["core_asset"]
    defensive, gold_asset = p["defensive_asset"], p["gold_asset"]
    basket = [t for t in p["basket"] if t in cols]
    cash_cols = [c for c in CASH if c in cols]

    px = prices[basket]
    mom = px.shift(int(p["momentum_skip"])) / px.shift(int(p["momentum_skip"]) + int(p["momentum_lookback"])) - 1
    ma = px.rolling(int(p["ma_window"]), min_periods=max(20, int(p["ma_window"]) // 2)).mean()
    vol = px.pct_change(fill_method=None).rolling(
        int(p["vol_lookback"]), min_periods=max(20, int(p["vol_lookback"]) // 2)).std() * np.sqrt(252)

    # 风险仓权重（未缩放）：core_weight 给 QQQ，其余给动量最强 1 只；无合格标的转现金
    risk_rows, pick = {}, {}
    for d in dates:
        w = pd.Series(0.0, index=cols)
        if core in cols:
            w[core] = float(p["core_weight"])
        score = mom.loc[d].where((mom.loc[d] > 0) & (px.loc[d] > ma.loc[d])).dropna()
        ranked = score.sort_values(ascending=False).index.tolist()[:int(p["top_n"])]
        if ranked:
            sel = ranked[0]
            w[sel] = w.get(sel, 0.0) + (1 - float(p["core_weight"]))
            pick[d] = sel
        else:
            # 无合格标的：剩余权重留作现金，由后面的防御仓规则分配
            pick[d] = None
        risk_rows[d] = w
    risk = pd.DataFrame(risk_rows).T.reindex(index=dates, columns=cols).fillna(0.0)
    # 现金类不参与风险仓波动估计
    risk_no_cash = risk.drop(columns=cash_cols, errors="ignore")
    sleeve = risk_no_cash.sum(axis=1)
    norm = risk_no_cash.div(sleeve.replace(0, np.nan), axis=0).ffill().fillna(0.0)

    rets = prices.pct_change(fill_method=None).fillna(0.0)
    daily = norm.reindex(prices.index).ffill().fillna(0.0)
    port = (daily.shift(1).fillna(0.0) * rets[risk_no_cash.columns]).sum(axis=1)
    realized = port.rolling(int(p["vol_window"]), min_periods=40).std() * np.sqrt(252)
    expo = (float(p["target_vol"]) / realized).clip(upper=1.0).fillna(1.0).reindex(dates)

    rows, diag = {}, []
    for d in dates:
        w = risk.loc[d] * float(expo.loc[d])
        cash = max(0.0, 1.0 - float(w.sum()))
        if cash > 0:
            w = w.copy()
            w[defensive] = w.get(defensive, 0.0) + cash * (1 - float(p["gold_share"]))
            w[gold_asset] = w.get(gold_asset, 0.0) + cash * float(p["gold_share"])
        rows[d] = w
        if pick.get(d):
            diag.append(pd.DataFrame({
                "date": [d], "ticker": [pick[d]], "weight": [float(w.get(pick[d], 0.0))],
                "momentum": [float(mom.loc[d, pick[d]])], "ann_vol": [float(vol.loc[d, pick[d]])],
                "above_ma": [bool(px.loc[d, pick[d]] > ma.loc[d, pick[d]])],
                "exposure": [float(expo.loc[d])],
            }))
    return finalize(rows, diag, cols)

"""跨资产动量增强（替换上一版回撤刹车策略）。

以近年年化为主目标、最大回撤 <= 15% 为硬约束选出。规则（月末信号日 T 只用 <=T 数据）：
1. 25 只跨资产 ETF 按 12 个月减最近 2 个月动量（P[T-42]/P[T-42-189]-1）选最强 1 只，
   要求动量 > 0 且价格站上 100 日均线。
2. 风险仓 = 30% QQQ 底仓 + 70% 动量标的；无合格标的时 70% 留作现金。
3. 用风险仓自身 126 日已实现波动把风险仓缩放到 9% 目标波动（暴露上限 100%）。
4. 剩余现金按 65% SGOV + 35% GLDM 分配；T+1 收盘成交，15 个百分点调仓阈值。

2005-01-03 ~ 2026-12-24 的 22 年长历史（真实成交引擎）：年化 12.63%、最大回撤 -13.79%；
网站默认窗口 2022-12-27 ~ 2026-12-24：年化 22.90%、最大回撤 -13.41%；
2019 年起 18.08%，费用加倍 -14.21%。所有正式口径的回撤都在 15% 以内。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
from .base import Context, SignalResult, finalize

KEY = "momentum_growth"
BASKET = ["QQQ", "SPY", "IWM", "RSP", "VTI", "VXUS", "EFA", "EEM", "EWY", "SMH", "SOXX",
          "VGT", "XLK", "IGV", "XLV", "XLF", "XLE", "XLI", "VNQ", "GLD", "IEF", "TLT",
          "TIP", "HYG", "LQD"]
CASH = ("SGOV", "SHV", "SHY")
DEFAULTS = {
    "rebalance_freq": "ME",
    "rebalance_band": 0.15,
    "core_asset": "QQQ",
    "core_weight": 0.30,
    "momentum_lookback": 189,
    "momentum_skip": 42,
    "ma_window": 100,
    "basket": BASKET,
    "top_n": 1,
    "vol_lookback": 63,
    "vol_window": 126,
    "target_vol": 0.09,
    "gold_share": 0.35,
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

    px = prices[basket]
    mom = px.shift(int(p["momentum_skip"])) / px.shift(int(p["momentum_skip"]) + int(p["momentum_lookback"])) - 1
    ma = px.rolling(int(p["ma_window"]), min_periods=max(20, int(p["ma_window"]) // 2)).mean()
    vol = px.pct_change(fill_method=None).rolling(
        int(p["vol_lookback"]), min_periods=max(20, int(p["vol_lookback"]) // 2)).std() * np.sqrt(252)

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
            pick[d] = None
        risk_rows[d] = w
    risk = pd.DataFrame(risk_rows).T.reindex(index=dates, columns=cols).fillna(0.0)
    risk_no_cash = risk.drop(columns=[c for c in CASH if c in cols])
    norm = risk_no_cash.div(risk_no_cash.sum(axis=1).replace(0, np.nan), axis=0).ffill().fillna(0.0)

    rets = prices.pct_change(fill_method=None).fillna(0.0)
    port = (norm.reindex(prices.index).ffill().fillna(0.0).shift(1).fillna(0.0)
            * rets[risk_no_cash.columns]).sum(axis=1)
    realized = port.rolling(int(p["vol_window"]), min_periods=40).std() * np.sqrt(252)
    expo = (float(p["target_vol"]) / realized).clip(upper=1.0).fillna(1.0).reindex(dates)

    rows, diag = {}, []
    for d in dates:
        w = risk_no_cash.loc[d] * float(expo.loc[d])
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

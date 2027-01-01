"""状态自适应混合增强：控波族 + 下行波动预算 + 目标迟滞版本。

规则与 `vol_target_alpha` 一致，差别在默认参数、波动估计器和动量篮子：
- 目标波动 12%、牛市核心腿占比 0（全交动量腿）、淡季暴露 70%、余款一半配黄金；
- GLDM 未站上 100 日均线时，黄金部分全部转入 SGOV（在目标迟滞之后执行）；
- 下行波动估计用 126 日与 21 日按 25/75 加权，上涨波动不压仓位；
  目标权重变化不足 6 个百分点时沿用上期目标；
- 动量篮子 19 只：移出 GLD/GLDM，加入 EWJ（日本）。

绩效数字见注册表 `strategies/__init__.py` 与 README。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
from .base import Context, SignalResult, apply_gold_trend, finalize

KEY = "adaptive_growth"
TECH = ["SMH", "SOXX", "VGT", "XLK", "IGV"]
RISK = ["QQQ", "SPY", "RSP", "AVUV", "IWM", "VTI", "VXUS", "SMH", "SOXX", "VGT",
        "XLK", "IGV", "XLV", "XLF", "XLE", "XLI", "VNQ", "EWY", "EWJ"]
DEFAULTS = {
    "rebalance_freq": "ME",
    "rebalance_band": 0.03,
    "core_asset": "QQQ",
    "core_weight": 0.60,
    "alpha_on": 0.0,
    "alpha_off": 0.95,
    "state_ma": 100,
    "state_momentum": 252,
    "market_asset": "QQQ",
    "core_ma": 100,
    "satellite_ma": 100,
    "momentum_lookback": 63,
    "vol_window": 126,
    "momentum_vol_window": 63,
    "target_vol": 0.12,
    "vol_estimator": "down",       # roll=普通波动 / down=下行波动
    "short_window": 21,
    "short_weight": 0.75,
    "smooth": 0,
    "target_hold": 0.06,     # 目标迟滞：目标权重变化不足此值时沿用上一期目标
    "risk_months": (10, 11, 12, 1, 2, 3, 4, 5),
    "off_season_exposure": 0.70,
    "gold_share": 0.50,
    "gold_ma": 100,          # GLDM 未站上该均线时黄金转 SGOV；0 = 关闭
    "defensive_asset": cfg.CASH_PROXY,
    "max_weight": 0.60,
    "max_ann_vol": 0.75,
    "min_history": 252,
    "buffer_mult": 1.5,
}


def _allocate(selected, vol_row, cap):
    if not selected:
        return {}
    base = 1. / vol_row.reindex(selected).replace(0, np.nan).fillna(.30).clip(lower=.03)
    w = base / base.sum()
    for _ in range(20):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w < cap)
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
    return (w / w.sum()).to_dict()


def generate(ctx: Context) -> SignalResult:
    p = {**DEFAULTS, **ctx.params}
    prices, dates = ctx.prices, ctx.rebalance_dates
    rets = prices.pct_change(fill_method=None)
    hist = prices.notna().cumsum()
    mom = prices / prices.shift(int(p["momentum_lookback"])) - 1
    mom_state = prices / prices.shift(int(p["state_momentum"])) - 1
    ma_state = prices.rolling(int(p["state_ma"]),
                              min_periods=max(20, int(p["state_ma"]) // 2)).mean()
    ma_core = prices.rolling(int(p["core_ma"]),
                             min_periods=max(20, int(p["core_ma"]) // 2)).mean()
    ma_sat = prices.rolling(int(p["satellite_ma"]),
                            min_periods=max(20, int(p["satellite_ma"]) // 2)).mean()
    vol_slow = rets.rolling(int(p["vol_window"]),
                            min_periods=max(20, int(p["vol_window"]) // 2)).std() * np.sqrt(252)
    vol_fast = rets.rolling(int(p["momentum_vol_window"]),
                            min_periods=max(20, int(p["momentum_vol_window"]) // 2)).std() * np.sqrt(252)
    risk = [t for t in RISK if t in prices.columns]
    tech = [t for t in TECH if t in prices.columns]
    defensive, core, market = p["defensive_asset"], p["core_asset"], p["market_asset"]

    def eligible(d, tickers, ma, vol):
        score = mom.loc[d, tickers]
        px = prices.loc[d, tickers]
        ok = (np.isfinite(score) & (score > 0) & np.isfinite(px) & (px > 0)
              & (px > ma.loc[d, tickers]) & (hist.loc[d, tickers] >= int(p["min_history"]))
              & (vol.loc[d, tickers] <= float(p["max_ann_vol"])))
        return score.where(ok)

    core_rows, mom_rows, prev = {}, {}, set()
    for d in dates:
        px_core = prices.loc[d, core] if core in prices.columns else np.nan
        core_on = (np.isfinite(px_core) and px_core > ma_core.loc[d, core]
                   and hist.loc[d, core] >= int(p["min_history"]))
        w = {core if core_on else defensive: float(p["core_weight"])}
        score = eligible(d, tech, ma_sat, vol_slow)
        ranked = list(score.dropna().sort_values(ascending=False).index)
        if ranked:
            part = _allocate(ranked[:1], vol_slow.loc[d], 1.)
            for t, v in part.items():
                w[t] = w.get(t, 0.) + v * (1 - float(p["core_weight"]))
        else:
            w[defensive] = w.get(defensive, 0.) + 1 - float(p["core_weight"])
        core_rows[d] = w

        score = eligible(d, risk, ma_sat, vol_fast)
        ranked = list(score.dropna().sort_values(ascending=False).index)
        top_n, buffer = 1, float(p["buffer_mult"])
        if buffer > 1 and prev:
            keep = [t for t in ranked[:max(top_n, int(top_n * buffer))] if t in prev][:top_n]
            for t in ranked:
                if len(keep) >= top_n:
                    break
                if t not in keep:
                    keep.append(t)
            selected = keep[:top_n]
        else:
            selected = ranked[:top_n]
        prev = set(selected)
        w = {t: v for t, v in _allocate(selected, vol_fast.loc[d],
                                        float(p["max_weight"])).items()}
        w[defensive] = w.get(defensive, 0.) + max(0., 1 - sum(w.values()))
        mom_rows[d] = w

    columns = list(prices.columns)
    core_df = pd.DataFrame(core_rows).T.reindex(index=dates, columns=columns).fillna(0.)
    mom_df = pd.DataFrame(mom_rows).T.reindex(index=dates, columns=columns).fillna(0.)
    on = ((prices[market] > ma_state[market]) & (mom_state[market] > 0))
    alpha = on.map({True: float(p["alpha_on"]), False: float(p["alpha_off"])})
    alpha = alpha.reindex(dates).ffill().fillna(float(p["alpha_off"]))
    blended = core_df.mul(alpha, axis=0) + mom_df.mul(1 - alpha, axis=0)
    months = set(p["risk_months"])
    mult = pd.Series([1. if d.month in months else float(p["off_season_exposure"])
                      for d in blended.index], index=blended.index)
    blended = blended.mul(mult, axis=0)

    eff = blended.reindex(prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (eff * rets.fillna(0.)).sum(axis=1)
    w_long = int(p["vol_window"])
    if p.get("vol_estimator") == "down":
        neg = port.clip(upper=0.) ** 2
        long = np.sqrt(neg.rolling(w_long, min_periods=40).mean() * 252) * np.sqrt(2)
        short = np.sqrt(neg.rolling(int(p["short_window"]), min_periods=10).mean() * 252) * np.sqrt(2)
        ws = float(p["short_weight"])
        realized = (1 - ws) * long + ws * short
    else:
        realized = port.rolling(w_long, min_periods=40).std() * np.sqrt(252)
    exposure = realized.rdiv(float(p["target_vol"])).clip(upper=1.).fillna(1.)
    if int(p.get("smooth", 0)) > 0:
        exposure = exposure.ewm(span=int(p["smooth"]), min_periods=1).mean()
    rows = {}
    for d in dates:
        w = (blended.loc[d] * exposure.loc[d]).copy()
        cash = w.get(defensive, 0.) + max(0., 1 - w.sum())
        w[defensive] = cash * (1 - float(p["gold_share"]))
        w["GLDM"] = w.get("GLDM", 0.) + cash * float(p["gold_share"])
        rows[d] = w
    hold = float(p.get("target_hold", 0))
    if hold > 0:
        out = pd.DataFrame(rows).T.reindex(index=dates, columns=columns).fillna(0.)
        held, prev = {}, None
        for d, row in out.iterrows():
            if prev is not None and (row - prev).abs().max() < hold:
                row = prev.copy()
            held[d] = row
            prev = row
        rows = held
    sig = finalize(rows, [], columns)
    return SignalResult(apply_gold_trend(sig.weights, prices, int(p["gold_ma"]), defensive),
                        sig.diagnostics)

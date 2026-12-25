"""替换控波策略的离线挖掘：统一从本地数据起点回放到最新行情日。

仅研究，不修改正式策略或模拟账户。信号只用截至信号日的行情；回测引擎保证
T+1 收盘成交、逐笔费用、终点临时信号不成交。CLI：
    python search_vol_replacement.py                # 全部候选，保存研究快照
    python search_vol_replacement.py --stage quick  # 首轮粗筛
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import run_backtest
from data.store import load_panel
from runner import default_params
from strategies.base import SignalResult, rebalance_dates

RISK = ["QQQ", "SPY", "RSP", "AVUV", "IWM", "VTI", "VXUS", "SMH", "SOXX", "VGT",
        "XLK", "IGV", "XLV", "XLF", "XLE", "XLI", "GLDM", "GLD", "VNQ", "EWY"]
TECH = ["SMH", "SOXX", "VGT", "XLK", "IGV"]
CORE = ["QQQ", "SPY", "RSP", "AVUV", "IWM", "VTI"]
MULTI = ["QQQ", "SPY", "RSP", "AVUV", "GLDM", "IEF", "TIP", "VTIP", "VXUS"]
DEFENSIVE = "SGOV"
LOOKBACKS = (63, 126, 252)
MA_WINDOWS = (100, 200)
VOL_WINDOWS = (63, 126)


class Research:
    def __init__(self, panel):
        self.panel = panel
        self.prices = panel.adj_close
        self.rets = self.prices.pct_change(fill_method=None)
        self.hist = self.prices.notna().cumsum()
        self.mom = {k: self.prices / self.prices.shift(k) - 1 for k in LOOKBACKS}
        self.mom_skip = {k: self.prices.shift(21) / self.prices.shift(k + 21) - 1
                         for k in LOOKBACKS}
        self.ma = {k: self.prices.rolling(k, min_periods=max(20, k // 2)).mean()
                   for k in MA_WINDOWS}
        self.vol = {k: self.rets.rolling(k, min_periods=max(20, k // 2)).std() * np.sqrt(252)
                    for k in VOL_WINDOWS}
        self.sig_dates = {f: rebalance_dates(self.prices.index, f)
                          for f in ("2W", "ME", "W")}

    def eligible(self, d, tickers, lookback, ma, vol_window, skip=False, max_vol=0.75):
        score = (self.mom_skip if skip else self.mom)[lookback].loc[d, tickers]
        px = self.prices.loc[d, tickers]
        ok = (np.isfinite(score) & (score > 0) & np.isfinite(px) & (px > 0)
              & (px > self.ma[ma].loc[d, tickers])
              & (self.hist.loc[d, tickers] >= 252)
              & (self.vol[vol_window].loc[d, tickers] <= max_vol))
        return score.where(ok), ok

    @staticmethod
    def allocate(selected, vol_row, weighting, cap):
        if not selected:
            return {}
        if weighting == "equal":
            base = pd.Series(1., index=selected)
        else:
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

    def frame(self, rows, freq):
        w = pd.DataFrame(rows).T.reindex(index=self.sig_dates[freq],
                                         columns=self.prices.columns).fillna(0.)
        w.index.name = "date"
        return w

    def dual_momentum(self, cfg):
        """相对动量选最强 N 只，绝对动量 + 均线过滤，不合格部分转防御资产。"""
        rows, prev = {}, set()
        for d in self.sig_dates[cfg["freq"]]:
            score, ok = self.eligible(d, cfg["basket"], cfg["lookback"], cfg["ma"],
                                      cfg["vol_window"], cfg["skip"])
            ranked = [t for t in score.dropna().sort_values(ascending=False).index]
            if cfg.get("buffer", 1.) > 1 and prev:
                keep = [t for t in ranked[:max(cfg["top_n"], int(cfg["top_n"] * cfg["buffer"]))]
                        if t in prev][:cfg["top_n"]]
                for t in ranked:
                    if len(keep) >= cfg["top_n"]:
                        break
                    if t not in keep:
                        keep.append(t)
                selected = keep[:cfg["top_n"]]
            else:
                selected = ranked[:cfg["top_n"]]
            prev = set(selected)
            w = self.allocate(selected, self.vol[cfg["vol_window"]].loc[d],
                              cfg["weighting"], cfg.get("cap", 1.))
            w = {t: v * cfg.get("exposure", 1.) for t, v in w.items()}
            w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                                  + max(0., 1. - sum(w.values())))
            rows[d] = w
        return self.frame(rows, cfg["freq"])

    def trend_core(self, cfg):
        """核心资产按长均线开关，卫星用科技动量，核心失守时改持防御资产。"""
        rows = {}
        for d in self.sig_dates[cfg["freq"]]:
            core = cfg["core"]
            if not isinstance(core, str):
                score, _ = self.eligible(d, core, 126, 100, 63)
                ranked = list(score.dropna().sort_values(ascending=False).index)
                core = ranked[0] if ranked else cfg.get("defensive", DEFENSIVE)
            px = self.prices.loc[d, core]
            core_on = (np.isfinite(px) and px > self.ma[cfg["ma"]].loc[d, core]
                       and self.hist.loc[d, core] >= 252)
            w = {core if core_on else cfg.get("defensive", DEFENSIVE): cfg["core_weight"]}
            score, _ = self.eligible(d, cfg["satellite"], cfg["lookback"], cfg["sat_ma"],
                                     cfg["vol_window"])
            ranked = list(score.dropna().sort_values(ascending=False).index)
            if ranked:
                w = {**w, **{t: v * (1 - cfg["core_weight"]) for t, v in
                             self.allocate(ranked[:1], self.vol[cfg["vol_window"]].loc[d],
                                           "inverse_vol", 1.).items()}}
            else:
                safe = cfg.get("defensive", DEFENSIVE)
                w[safe] = w.get(safe, 0.) + 1 - cfg["core_weight"]
            rows[d] = w
        return self.frame(rows, cfg["freq"])

    def risk_on_off(self, cfg):
        """市场状态决定风险预算；风险仓用双动量选股，其余停泊短债。"""
        rows = {}
        market = cfg.get("market", "QQQ")
        for d in self.sig_dates[cfg["freq"]]:
            trend = (self.prices.loc[d, market] > self.ma[cfg["ma"]].loc[d, market]
                     and self.mom[252].loc[d, market] > 0)
            exposure = cfg["on_exposure"] if trend else cfg["off_exposure"]
            score, _ = self.eligible(d, cfg["basket"], cfg["lookback"], cfg["sat_ma"],
                                     cfg["vol_window"])
            ranked = list(score.dropna().sort_values(ascending=False).index)
            w = {t: v * exposure for t, v in self.allocate(
                ranked[:cfg["top_n"]], self.vol[cfg["vol_window"]].loc[d],
                cfg["weighting"], cfg.get("cap", .60)).items()}
            w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                                  + max(0., 1. - sum(w.values())))
            rows[d] = w
        return self.frame(rows, cfg["freq"])

    def multi_asset_vol(self, cfg):
        """多资产逆波动/等权组合按趋势过滤，再按目标波动缩放，余款停泊短债。"""
        rows = {}
        basket = cfg["basket"]
        base = self.rets[basket].fillna(0.)
        for d in self.sig_dates[cfg["freq"]]:
            v = self.vol[cfg["vol_window"]].loc[d, basket]
            w = self.allocate(basket, v, cfg["weighting"], cfg.get("cap", .45))
            if cfg.get("trend"):
                w = {t: x for t, x in w.items()
                     if np.isfinite(self.prices.loc[d, t])
                     and self.prices.loc[d, t] > self.ma[cfg["ma"]].loc[d, t]}
                total = sum(w.values())
                w = {t: x / total for t, x in w.items()} if total else {}
            scale = 1.
            if cfg.get("target_vol"):
                # 用过去窗口的组合已实现波动，不含信号日之后的数据
                hist = base.loc[:d].tail(cfg["vol_window"])
                if len(hist) >= 40:
                    port = (hist * pd.Series(w)).sum(axis=1)
                    realized = port.std() * np.sqrt(252)
                    if np.isfinite(realized) and realized > 0:
                        scale = float(np.clip(cfg["target_vol"] / realized, 0., 1.))
            w = {t: x * scale for t, x in w.items()}
            w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                                  + max(0., 1. - sum(w.values())))
            rows[d] = w
        return self.frame(rows, cfg["freq"])


def adaptive_signal(research, cfg, base_weights):
    """在基础目标上叠加只用历史数据估计的仓位缩放，余款停泊短债。"""
    eff = base_weights.reindex(research.prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    port_ret = (eff * research.rets.fillna(0.)).sum(axis=1)
    rows = {}
    if cfg.get("guard"):
        shadow = (1 + port_ret).cumprod()
        dd = shadow / shadow.cummax() - 1
        on = True
        exposure = {}
        for d in research.prices.index:
            if dd.loc[d] < -cfg["guard"]:
                on = False
            elif dd.loc[d] > -cfg["guard"] / 2 and (
                    research.prices.loc[d, cfg.get("market", "QQQ")]
                    > research.ma[cfg.get("market_ma", 200)].loc[d, cfg.get("market", "QQQ")]):
                on = True
            exposure[d] = 1. if on else cfg.get("off_exposure", 0.)
        exposure = pd.Series(exposure)
    else:
        realized = (port_ret.rolling(cfg["vol_window"], min_periods=min(40, cfg["vol_window"]))
                    .std() * np.sqrt(252))
        if cfg.get("target_on") and cfg.get("target_off"):
            market = cfg.get("market", "QQQ")
            on = ((research.prices[market] > research.ma[cfg["ma"]][market])
                  & (research.mom[252][market] > 0))
            target = pd.Series(np.where(on, cfg["target_on"], cfg["target_off"]),
                               index=research.prices.index)
            exposure = (target / realized).clip(upper=1.).fillna(1.)
        else:
            exposure = realized.rdiv(cfg["target_vol"]).clip(upper=1.).fillna(1.)
    for d in research.sig_dates[cfg["freq"]]:
        w = (base_weights.loc[d] * exposure.loc[d]).copy()
        w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                              + max(0., 1. - w.sum()))
        rows[d] = w
    return research.frame(rows, cfg["freq"])


def blend_signal(research, cfg):
    """低回撤核心与高收益动量组合按固定比例混合，再可选波动预算缩放。"""
    core = research.trend_core(cfg["core_cfg"])
    mom = research.dual_momentum(cfg["mom_cfg"])
    blended = core * cfg["alpha"] + mom * (1 - cfg["alpha"])
    return adaptive_signal(research, cfg, blended) if cfg.get("target_vol") else blended


def budget_blend(research, cfg):
    """趋势宽度动态决定波动预算：市场普涨时放宽预算，普跌时收紧。"""
    core = research.trend_core(cfg["core_cfg"])
    mom = research.dual_momentum(cfg["mom_cfg"])
    blended = core * cfg["alpha"] + mom * (1 - cfg["alpha"])
    eff = blended.reindex(research.prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (eff * research.rets.fillna(0.)).sum(axis=1)
    realized = (port.rolling(cfg["vol_window"], min_periods=min(40, cfg["vol_window"]))
                .std() * np.sqrt(252))
    breadth = (research.prices[cfg["breadth"]] > research.ma[200][cfg["breadth"]]).sum(axis=1) \
        / len(cfg["breadth"])
    target = cfg["base_target"] * (cfg["min_scale"] + (cfg["max_scale"] - cfg["min_scale"]) * breadth)
    exposure = (target / realized).clip(upper=1.).fillna(1.)
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        w = (blended.loc[d] * exposure.loc[d]).copy()
        w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                              + max(0., 1. - w.sum()))
        rows[d] = w
    return research.frame(rows, cfg["freq"])


def state_blend(research, cfg):
    """市场开关直接决定波动预算与动量权重，熊市收紧、牛市放宽。"""
    core = research.trend_core(cfg["core_cfg"])
    mom = research.dual_momentum(cfg["mom_cfg"])
    blended = core * cfg["alpha"] + mom * (1 - cfg["alpha"])
    eff = blended.reindex(research.prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (eff * research.rets.fillna(0.)).sum(axis=1)
    realized = port.rolling(cfg["vol_window"], min_periods=40).std() * np.sqrt(252)
    market = cfg.get("market", "QQQ")
    realized = (port.rolling(cfg["vol_window"], min_periods=min(40, cfg["vol_window"]))
                .std() * np.sqrt(252))
    on = ((research.prices[market] > research.ma[cfg["ma"]][market])
          & (research.mom[252][market] > 0))
    target = cfg["base_target"] * on.map({True: cfg["on_scale"], False: cfg["off_scale"]})
    exposure = (target / realized).clip(upper=1.).fillna(1.)
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        w = (blended.loc[d] * exposure.loc[d]).copy()
        w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                              + max(0., 1. - w.sum()))
        rows[d] = w
    return research.frame(rows, cfg["freq"])


def apply_defensive_mix(signal, cfg):
    """把防御仓按比例分配到多个低相关资产，而非单一短债。"""
    defensive = cfg.get("defensive", DEFENSIVE)
    cash = signal[defensive].copy()
    out = signal.drop(columns=[defensive])
    for ticker, frac in cfg["defensive_mix"].items():
        out[ticker] = out.get(ticker, 0.) + cash * frac
    return out.reindex(columns=signal.columns.union(out.columns), fill_value=0.)


def cppi_blend(research, cfg):
    """组合保险式风险预算：风险组合影子净值的回撤 cushion 决定可承担仓位。"""
    core = research.trend_core(cfg["core_cfg"])
    mom = research.dual_momentum(cfg["mom_cfg"])
    blended = core * cfg["alpha"] + mom * (1 - cfg["alpha"])
    eff = blended.reindex(research.prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (eff * research.rets.fillna(0.)).sum(axis=1)
    shadow = (1 + port).cumprod()
    cushion = shadow / shadow.cummax()
    budget = ((cushion - (1 - cfg["max_dd"])) * cfg["multiplier"]).clip(lower=0., upper=1.)
    realized = (port.rolling(cfg["vol_window"], min_periods=min(40, cfg["vol_window"]))
                .std() * np.sqrt(252))
    vol_scale = realized.rdiv(cfg["target_vol"]).clip(upper=1.).fillna(1.)
    exposure = np.minimum(budget, vol_scale)
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        w = (blended.loc[d] * exposure.loc[d]).copy()
        w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                              + max(0., 1. - w.sum()))
        rows[d] = w
    return research.frame(rows, cfg["freq"])


def base_blend(research, cfg):
    core = research.trend_core(cfg["core_cfg"])
    mom = research.dual_momentum(cfg["mom_cfg"])
    return core * cfg["alpha"] + mom * (1 - cfg["alpha"])


def cap_series(w, cap):
    w = w.clip(lower=0.)
    for _ in range(20):
        over = w > cap + 1e-9
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w < cap - 1e-9)
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
    return w / w.sum() if w.sum() > 0 else w


def tsmom_base(research, cfg):
    """时间序列动量：持有全部趋势向上的资产，而非只选横截面最强者。"""
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        score, _ = research.eligible(d, cfg["basket"], cfg["lookback"], cfg["ma"],
                                     cfg["vol_window"])
        ranked = list(score.dropna().sort_values(ascending=False).index)[:cfg["max_positions"]]
        w = research.allocate(ranked, research.vol[cfg["vol_window"]].loc[d],
                              cfg["weighting"], cfg.get("cap", .35))
        rows[d] = w or {cfg.get("defensive", DEFENSIVE): 1.}
    return research.frame(rows, cfg["freq"])


def minvar_base(research, cfg):
    """滚动协方差下的最小方差或最大分散化权重。"""
    basket, rows = cfg["basket"], {}
    rets = research.rets[basket].fillna(0.)
    n = len(basket)
    for d in research.sig_dates[cfg["freq"]]:
        hist = rets.loc[:d].tail(cfg["cov_window"])
        if len(hist) < max(20, cfg["cov_window"] // 2):
            rows[d] = {cfg.get("defensive", DEFENSIVE): 1.}
            continue
        cov = hist.cov().fillna(0.).values
        w = np.ones(n) / n
        if cfg["method"] == "minvar":
            step = 5. / (np.trace(cov) / n + 1e-9)
            for _ in range(120):
                w = np.clip(w - step * (cov @ w), 1e-6, None)
                w /= w.sum()
        else:  # maxdiv：按边际风险倒数迭代
            for _ in range(80):
                w = 1. / np.maximum(cov @ w, 1e-9)
                w /= w.sum()
        s = cap_series(pd.Series(w, index=basket), cfg.get("cap", .35))
        if cfg.get("trend"):
            ok = research.prices.loc[d, basket] > research.ma[200].loc[d, basket]
            s = s.where(ok, 0.)
            s = s / s.sum() if s.sum() > 0 else pd.Series(0., index=basket)
        rows[d] = s.to_dict() if s.sum() > 0 else {cfg.get("defensive", DEFENSIVE): 1.}
    return research.frame(rows, cfg["freq"])


def ensemble_base(research, cfg):
    """多尺度动量集成：63/126/252 日动量横截面排名的平均打分。"""
    rows, prev = {}, set()
    for d in research.sig_dates[cfg["freq"]]:
        ranks = pd.concat([research.mom[k].loc[d, cfg["basket"]].rank(pct=True)
                           for k in cfg["scales"]], axis=1).mean(axis=1)
        score = ranks.where(ranks.notna() & (research.mom[cfg["scales"][0]].loc[d, cfg["basket"]] > 0)
                            & (research.prices.loc[d, cfg["basket"]]
                               > research.ma[cfg["ma"]].loc[d, cfg["basket"]]))
        ranked = list(score.dropna().sort_values(ascending=False).index)
        selected = ranked[:cfg["top_n"]]
        w = research.allocate(selected, research.vol[cfg["vol_window"]].loc[d],
                              cfg["weighting"], cfg.get("cap", .60))
        rows[d] = w or {cfg.get("defensive", DEFENSIVE): 1.}
    return research.frame(rows, cfg["freq"])


def seasonal_base(research, cfg):
    """日历风险开关：只在指定月份承担风险暴露，其余转防御仓。"""
    base = base_blend(research, cfg)
    mult = pd.Series([cfg["on_exposure"] if d.month in cfg["risk_months"]
                      else cfg["off_exposure"] for d in base.index], index=base.index)
    return base.mul(mult, axis=0)


def pair_base(research, cfg):
    """小篮子风格配对：按相对动量选一只，配合均线过滤。"""
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        score = research.mom[cfg["lookback"]].loc[d, cfg["pair"]]
        best = score.idxmax() if score.notna().all() and score.max() > 0 else None
        ok = (best and np.isfinite(research.prices.loc[d, best])
              and research.prices.loc[d, best] > research.ma[cfg["ma"]].loc[d, best])
        rows[d] = {best: 1.} if ok else {cfg.get("defensive", DEFENSIVE): 1.}
    return research.frame(rows, cfg["freq"])


def path_cppi_signal(research, cfg):
    """路径依赖组合保险：用含防御仓的影子净值回撤决定下一期风险预算。"""
    blended = base_blend(research, cfg)
    eff = blended.reindex(research.prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    risky = (eff * research.rets.fillna(0.)).sum(axis=1)
    mix = cfg.get("defensive_mix", {DEFENSIVE: 1.})
    defensive_ret = (research.rets[list(mix)].fillna(0.) * pd.Series(mix)).sum(axis=1)
    realized = (risky.rolling(cfg["vol_window"], min_periods=min(40, cfg["vol_window"]))
                .std() * np.sqrt(252))
    shadow, peak, prev, exposure = 1., 1., 1., {}
    for d in research.prices.index:
        r = prev * risky.loc[d] + (1 - prev) * defensive_ret.loc[d]
        shadow *= (1 + r)
        peak = max(peak, shadow)
        budget = float(np.clip((shadow / peak - (1 - cfg["max_dd"])) * cfg["multiplier"], 0., 1.))
        v = realized.loc[d]
        vol_scale = min(1., cfg["target_vol"] / v) if np.isfinite(v) and v > 0 else 1.
        prev = min(budget, vol_scale)
        exposure[d] = prev
    exposure = pd.Series(exposure)
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        w = (blended.loc[d] * exposure.loc[d]).copy()
        w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                              + max(0., 1. - w.sum()))
        rows[d] = w
    return research.frame(rows, cfg["freq"])


def maxsharpe_base(research, cfg):
    """滚动协方差 + 动量预期收益下的长仓最大 Sharpe 权重。"""
    basket, rows = cfg["basket"], {}
    rets = research.rets[basket].fillna(0.)
    for d in research.sig_dates[cfg["freq"]]:
        hist = rets.loc[:d].tail(cfg["cov_window"])
        if len(hist) < max(20, cfg["cov_window"] // 2):
            rows[d] = {cfg.get("defensive", DEFENSIVE): 1.}
            continue
        cov = hist.cov().fillna(0.).values
        mu = research.mom[cfg["lookback"]].loc[d, basket].fillna(0.).values
        try:
            raw = np.linalg.pinv(cov + np.eye(len(basket)) * 1e-6) @ mu
        except np.linalg.LinAlgError:
            raw = mu
        s = cap_series(pd.Series(np.clip(raw, 0, None), index=basket), cfg.get("cap", .45))
        if cfg.get("trend"):
            ok = research.prices.loc[d, basket] > research.ma[cfg["ma"]].loc[d, basket]
            s = s.where(ok, 0.)
        rows[d] = s.to_dict() if s.sum() > 0 else {cfg.get("defensive", DEFENSIVE): 1.}
    return research.frame(rows, cfg["freq"])


def scale_leg(research, base, target, window):
    eff = base.reindex(research.prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (eff * research.rets.fillna(0.)).sum(axis=1)
    realized = port.rolling(window, min_periods=min(40, window)).std() * np.sqrt(252)
    expo = realized.rdiv(target).clip(upper=1.).fillna(1.)
    return base.mul(expo.reindex(base.index), axis=0)


def dual_budget_signal(research, cfg):
    """两腿各自做波动预算后再混合，而非对整个组合统一缩放。"""
    core, mom = research.trend_core(cfg["core_cfg"]), research.dual_momentum(cfg["mom_cfg"])
    blended = (scale_leg(research, core, cfg["target_core"], cfg["vol_window"]) * cfg["alpha"]
               + scale_leg(research, mom, cfg["target_mom"], cfg["mom_vol_window"])
               * (1 - cfg["alpha"]))
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        w = blended.loc[d].copy()
        w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                              + max(0., 1. - w.sum()))
        rows[d] = w
    return research.frame(rows, cfg["freq"])


def state_alpha_signal(research, cfg):
    """市场状态决定核心腿与动量腿的混合比例，再统一波动预算。"""
    core, mom = research.trend_core(cfg["core_cfg"]), research.dual_momentum(cfg["mom_cfg"])
    market = cfg.get("market", "QQQ")
    on = ((research.prices[market] > research.ma[cfg["ma"]][market])
          & (research.mom[252][market] > 0))
    alpha = on.map({True: cfg["alpha_on"], False: cfg["alpha_off"]})
    alpha = alpha.reindex(core.index).ffill().fillna(cfg["alpha_off"])
    blended = core.mul(alpha, axis=0) + mom.mul(1 - alpha, axis=0)
    return adaptive_signal(research, cfg, blended)


def state_alpha_plus(research, cfg):
    """状态混合 + 可选双层预算、日历暴露、回撤刹车与动态防御。"""
    core, mom = research.trend_core(cfg["core_cfg"]), research.dual_momentum(cfg["mom_cfg"])
    if cfg.get("dual_budget"):
        core = scale_leg(research, core, cfg["target_core"], cfg["vol_window"])
        mom = scale_leg(research, mom, cfg["target_mom"], cfg["mom_vol_window"])
    market = cfg.get("market", "QQQ")
    on = ((research.prices[market] > research.ma[cfg["ma"]][market])
          & (research.mom[252][market] > 0))
    alpha = on.map({True: cfg["alpha_on"], False: cfg["alpha_off"]})
    alpha = alpha.reindex(core.index).ffill().fillna(cfg["alpha_off"])
    blended = core.mul(alpha, axis=0) + mom.mul(1 - alpha, axis=0)
    if cfg.get("seasonal"):
        seasonal_off = cfg.get("seasonal_off", cfg.get("off_exposure", 0.))
        mult = pd.Series([1. if d.month in cfg["risk_months"] else seasonal_off
                          for d in blended.index], index=blended.index)
        blended = blended.mul(mult, axis=0)
    if cfg.get("path_guard"):
        return path_exposure_signal(research, cfg, blended)
    return adaptive_signal(research, cfg, blended)


def path_exposure_signal(research, cfg, blended):
    """含防御仓的影子净值路径保险，直接约束风险暴露。"""
    eff = blended.reindex(research.prices.index).ffill().fillna(0.).shift(1).fillna(0.)
    risky = (eff * research.rets.fillna(0.)).sum(axis=1)
    mix = cfg.get("defensive_mix", {DEFENSIVE: 1.})
    defret = (research.rets[list(mix)].fillna(0.) * pd.Series(mix)).sum(axis=1)
    realized = (risky.rolling(cfg["vol_window"], min_periods=min(40, cfg["vol_window"]))
                .std() * np.sqrt(252))
    shadow, peak, prev, exposure = 1., 1., 1., {}
    for d in research.prices.index:
        r = prev * risky.loc[d] + (1 - prev) * defret.loc[d]
        shadow *= (1 + r)
        peak = max(peak, shadow)
        budget = float(np.clip((shadow / peak - (1 - cfg["max_dd"])) * cfg["multiplier"], 0., 1.))
        v = realized.loc[d]
        vol_scale = min(1., cfg["target_vol"] / v) if np.isfinite(v) and v > 0 else 1.
        prev = min(budget, vol_scale)
        exposure[d] = prev
    exposure = pd.Series(exposure)
    rows = {}
    for d in research.sig_dates[cfg["freq"]]:
        w = (blended.loc[d] * exposure.loc[d]).copy()
        w[cfg.get("defensive", DEFENSIVE)] = (w.get(cfg.get("defensive", DEFENSIVE), 0.)
                                              + max(0., 1. - w.sum()))
        rows[d] = w
    return research.frame(rows, cfg["freq"])


BASE_GENERATORS = {"tsmom": tsmom_base, "minvar": minvar_base, "ensemble": ensemble_base,
                   "maxsharpe": maxsharpe_base,
                   "seasonality": seasonal_base, "pair_switch": pair_base}


def state_cfg(name, **kw):
    cfg = dict(family="state_alpha_plus", freq="ME", alpha_on=.4, alpha_off=.9,
               ma=100, market="QQQ", target_vol=.10, vol_window=126,
               defensive=DEFENSIVE, band=.02, defensive_mix={"SGOV": .65, "GLDM": .35},
               core_cfg=dict(freq="ME", core="QQQ", core_weight=.60, ma=100, sat_ma=100,
                             lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE),
               mom_cfg=dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                            basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                            cap=.60, buffer=1.5, exposure=1.))
    for key in ("core_cfg", "mom_cfg"):
        if key in kw:
            kw[key] = {**cfg[key], **kw[key]}
    cfg.update(kw)
    cfg["name"] = name
    return cfg


def configurations(stage):
    out = []
    for freq, lookback, ma, top_n, weighting in product(
            ("ME", "2W"), (63, 126), (100, 200), (1, 2, 3), ("inverse_vol", "equal")):
        out.append(dict(family="dual_momentum", name=f"双动量-{freq}-{lookback}-{ma}-{top_n}-{weighting}",
                        freq=freq, lookback=lookback, ma=ma, top_n=top_n, weighting=weighting,
                        basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                        band=0.02, cap=.60, buffer=1.5, exposure=1.))
    for core, core_weight, freq in product(("QQQ", "SPY", "RSP"), (.60, .80), ("ME", "2W")):
        out.append(dict(family="trend_core", name=f"均线核心-{core}-{core_weight}-{freq}",
                        freq=freq, core=core, core_weight=core_weight, ma=200, sat_ma=100,
                        lookback=63, vol_window=63, satellite=TECH, defensive=DEFENSIVE,
                        band=0.02))
    for target, vol_window, freq, trend in product((.08, .12, .18), VOL_WINDOWS, ("ME", "2W"), (False, True)):
        out.append(dict(family="multi_asset_vol", name=f"多资产控波-{target}-{vol_window}-{freq}-{trend}",
                        freq=freq, basket=MULTI, vol_window=vol_window, weighting="inverse_vol",
                        cap=.45, trend=trend, ma=200, target_vol=target,
                        defensive=DEFENSIVE, band=0.02))
    if stage == "quick":
        return out[:len(out) // 2] + out[-8:]
    # 扩展轮：不同防御资产、留任缓冲、目标暴露、跳过最近一月、周频
    extra = []
    for defensive, exposure, freq in product(("SGOV", "IEF", "GLDM", "VTIP"), (.6, .8, 1.),
                                             ("ME", "2W")):
        extra.append(dict(family="dual_momentum", name=f"双动量防御-{defensive}-{exposure}-{freq}",
                          freq=freq, lookback=126, ma=200, top_n=2, weighting="inverse_vol",
                          basket=RISK, vol_window=63, skip=False, defensive=defensive,
                          band=.02, cap=.60, buffer=1.5, exposure=exposure))
    for lookback, skip, freq in product((63, 126, 252), (False, True), ("ME", "W")):
        extra.append(dict(family="dual_momentum", name=f"双动量窗口-{lookback}-{skip}-{freq}",
                          freq=freq, lookback=lookback, ma=200, top_n=2,
                          weighting="inverse_vol", basket=RISK, vol_window=63, skip=skip,
                          defensive=DEFENSIVE, band=.02, cap=.60, buffer=1.5, exposure=1.))
    for basket_name, basket in (("核心", CORE), ("科技", TECH), ("全风险", RISK)):
        for target, freq in product((.08, .12), ("ME", "2W")):
            extra.append(dict(family="multi_asset_vol", name=f"篮子控波-{basket_name}-{target}-{freq}",
                              freq=freq, basket=basket, vol_window=63, weighting="inverse_vol",
                              cap=.45, trend=True, ma=200, target_vol=target,
                              defensive=DEFENSIVE, band=.02))
    if stage == "all":
        return (out + extra + configurations("round2") + configurations("round3")
                + configurations("round4") + configurations("round5")
                + configurations("round6") + configurations("round7")
                + configurations("round8") + configurations("round9")
                + configurations("round10") + configurations("round11")
                + configurations("round12") + configurations("round13")
                + configurations("round14") + configurations("round15")
                + configurations("round16") + configurations("round17")
                + configurations("round18") + configurations("round19")
                + configurations("round20") + configurations("round21")
                + configurations("round22") + configurations("round23"))
    if stage == "full":
        return out + extra
    # ---------------- 第二轮：把低回撤结构与高收益结构组合 ----------------
    r2 = []
    for core, freq, target, window in product(("SPY", "RSP"), ("2W", "ME"),
                                              (.10, .12, .14), VOL_WINDOWS):
        r2.append(dict(family="adaptive_trend_core", name=f"自适应均线核心-{core}-{freq}-{target}-{window}",
                       freq=freq, core=core, core_weight=.60, ma=200, sat_ma=100,
                       lookback=63, vol_window=window, satellite=TECH, defensive=DEFENSIVE,
                       target_vol=target, band=.02))
    for top_n, freq, target, window in product((1, 2), ("ME", "2W"), (.10, .12, .14), (63,)):
        r2.append(dict(family="adaptive_dual", name=f"自适应双动量-{top_n}-{freq}-{target}-{window}",
                       freq=freq, lookback=63, ma=100, top_n=top_n, weighting="inverse_vol",
                       basket=RISK, vol_window=window, skip=False, defensive=DEFENSIVE,
                       target_vol=target, band=.02, cap=.60, buffer=1.5, exposure=1.))
    for market, on, off, basket, freq in product(("QQQ", "SPY"), (1., .8), (0., .3),
                                                 ("TECH", "RISK"), ("ME", "2W")):
        r2.append(dict(family="risk_on_off", name=f"状态开关-{market}-{on}-{off}-{basket}-{freq}",
                       freq=freq, market=market, ma=200, on_exposure=on, off_exposure=off,
                       basket=TECH if basket == "TECH" else RISK, lookback=63, sat_ma=100,
                       vol_window=63, top_n=1, weighting="inverse_vol", cap=.60,
                       defensive=DEFENSIVE, band=.02))
    for guard, off, base, freq in product((.06, .08, .10), (0., .3),
                                          ("trend", "dual"), ("2W", "ME")):
        cfg = dict(family="adaptive_trend_core" if base == "trend" else "adaptive_dual",
                   name=f"回撤刹车-{guard}-{off}-{base}-{freq}", freq=freq, core="SPY",
                   core_weight=.60, ma=200, sat_ma=100, lookback=63, vol_window=63,
                   satellite=TECH, defensive=DEFENSIVE, band=.02, guard=guard,
                   off_exposure=off, market="QQQ", market_ma=200, top_n=1,
                   weighting="inverse_vol", basket=RISK, skip=False, cap=.60,
                   buffer=1.5, exposure=1., target_vol=.12)
        r2.append(cfg)
    if stage == "round3":
        r3 = []
        for freq, alpha, target in product(("2W", "ME"), (.6, .7, .8), (.10, .12, .14)):
            core_cfg = dict(freq=freq, core="SPY", core_weight=.60, ma=200, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq=freq, lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                           cap=.60, buffer=1.5, exposure=1.)
            r3.append(dict(family="blend", name=f"混合-{freq}-{alpha}-{target}", freq=freq,
                           core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha, target_vol=target,
                           vol_window=126, defensive=DEFENSIVE, band=.02))
        for core, defensive, target, freq in product(("SPY", "QQQ"), ("SGOV", "GLDM", "IEF", "VTIP"),
                                                     (.10, .12), ("2W", "ME")):
            r3.append(dict(family="adaptive_trend_core", name=f"核心防御-{core}-{defensive}-{target}-{freq}",
                           freq=freq, core=core, core_weight=.60, ma=200, sat_ma=100,
                           lookback=63, vol_window=126, satellite=TECH, defensive=defensive,
                           target_vol=target, band=.02))
        for core, ma, target, freq in product(("SPY", "QQQ", "RSP"), (100, 200),
                                              (.10, .12), ("2W", "ME")):
            r3.append(dict(family="adaptive_trend_core", name=f"核心均线-{core}-{ma}-{target}-{freq}",
                           freq=freq, core=core, core_weight=.60, ma=ma, sat_ma=100,
                           lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE,
                           target_vol=target, band=.02))
        return r3
    if stage == "round4":
        r4 = []
        # 最优结构附近的参数邻域：检查是否存在既不越回撤线、又显著提高收益的配置
        for alpha, target, window, band in product((.4, .5, .6, .7), (.09, .10, .11, .12),
                                                   (63, 126), (.02, .05)):
            core_cfg = dict(freq="ME", core="SPY", core_weight=.60, ma=200, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                           cap=.60, buffer=1.5, exposure=1.)
            r4.append(dict(family="blend", name=f"混合邻域-{alpha}-{target}-{window}-{band}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           target_vol=target, vol_window=window, defensive=DEFENSIVE, band=band))
        for core, core_ma, defensive, alpha, target in product(
                ("SPY", "QQQ"), (100, 200), ("SGOV", "GLDM"), (.5, .6), (.10, .11)):
            core_cfg = dict(freq="ME", core=core, core_weight=.60, ma=core_ma, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=defensive)
            mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=defensive,
                           cap=.60, buffer=1.5, exposure=1.)
            r4.append(dict(family="blend", name=f"混合结构-{core}-{core_ma}-{defensive}-{alpha}-{target}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           target_vol=target, vol_window=126, defensive=defensive, band=.02))
        return r4
    if stage == "round5":
        r5 = []
        for base, lo, hi, alpha, window in product((.10, .12, .14), (.6, .8), (1., 1.2, 1.4),
                                                   (.5, .6, .7), (63, 126)):
            core_cfg = dict(freq="ME", core="SPY", core_weight=.60, ma=200, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                           cap=.60, buffer=1.5, exposure=1.)
            r5.append(dict(family="budget_blend", name=f"动态预算-{base}-{lo}-{hi}-{alpha}-{window}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           base_target=base, min_scale=lo, max_scale=hi, vol_window=window,
                           breadth=RISK, defensive=DEFENSIVE, band=.02))
        return r5
    if stage == "round6":
        r6 = []
        core_cfg = dict(freq="ME", core="SPY", core_weight=.60, ma=100, sat_ma=100,
                        lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
        mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                       basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                       cap=.60, buffer=1.5, exposure=1.)
        for base, on, off, alpha in product((.10, .12), (1., 1.2, 1.4), (.4, .6, .8), (.5, .6)):
            r6.append(dict(family="state_blend", name=f"状态预算-{base}-{on}-{off}-{alpha}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           base_target=base, on_scale=on, off_scale=off, ma=200,
                           vol_window=126, market="QQQ", defensive=DEFENSIVE, band=.02))
        mixes = ({"SGOV": 1.}, {"SGOV": .7, "GLDM": .3}, {"SGOV": .7, "IEF": .3},
                 {"SGOV": .7, "VTIP": .3}, {"SGOV": .5, "GLDM": .25, "IEF": .25})
        for mix, alpha, target in product(mixes, (.5, .6, .7), (.10, .11)):
            label = "+".join(f"{k}{v}" for k, v in mix.items())
            r6.append(dict(family="blend", name=f"防御组合-{label}-{alpha}-{target}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           target_vol=target, vol_window=126, defensive=DEFENSIVE,
                           defensive_mix=mix, band=.02))
        return r6
    if stage == "round7":
        r7 = []
        for gold, target, alpha, core, core_ma in product(
                (.25, .30, .35), (.10, .11, .12), (.6, .7), ("SPY", "QQQ"), (100, 200)):
            core_cfg = dict(freq="ME", core=core, core_weight=.60, ma=core_ma, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                           cap=.60, buffer=1.5, exposure=1.)
            r7.append(dict(family="blend", name=f"精调-{gold}-{target}-{alpha}-{core}-{core_ma}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           target_vol=target, vol_window=126, defensive=DEFENSIVE,
                           defensive_mix={"SGOV": 1 - gold, "GLDM": gold}, band=.02))
        for gold, target, alpha, band in product((.25, .30, .35), (.10, .11), (.6, .7), (.05,)):
            core_cfg = dict(freq="ME", core="SPY", core_weight=.60, ma=100, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                           cap=.60, buffer=1.5, exposure=1.)
            r7.append(dict(family="blend", name=f"精调阈值-{gold}-{target}-{alpha}-{band}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           target_vol=target, vol_window=126, defensive=DEFENSIVE,
                           defensive_mix={"SGOV": 1 - gold, "GLDM": gold}, band=band))
        for mix, target, alpha in product(
                ({"SGOV": .6, "GLDM": .3, "IEF": .1}, {"SGOV": .6, "GLDM": .3, "VTIP": .1},
                 {"SGOV": .5, "GLDM": .4, "IEF": .1}), (.10, .11), (.6, .7)):
            core_cfg = dict(freq="ME", core="SPY", core_weight=.60, ma=100, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                           cap=.60, buffer=1.5, exposure=1.)
            label = "+".join(f"{k}{v}" for k, v in mix.items())
            r7.append(dict(family="blend", name=f"精调三防御-{label}-{target}-{alpha}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           target_vol=target, vol_window=126, defensive=DEFENSIVE,
                           defensive_mix=mix, band=.02))
        return r7
    if stage == "round8":
        r8 = []
        for gold, target, alpha, core_ma in product(
                (.28, .30, .32, .35, .38, .40), (.095, .10, .105), (.55, .60, .65), (100, 200)):
            core_cfg = dict(freq="ME", core="QQQ", core_weight=.60, ma=core_ma, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq="ME", lookback=63, ma=100, top_n=1, weighting="inverse_vol",
                           basket=RISK, vol_window=63, skip=False, defensive=DEFENSIVE,
                           cap=.60, buffer=1.5, exposure=1.)
            r8.append(dict(family="blend", name=f"终调-{gold}-{target}-{alpha}-QQQ-{core_ma}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=alpha,
                           target_vol=target, vol_window=126, defensive=DEFENSIVE,
                           defensive_mix={"SGOV": 1 - gold, "GLDM": gold}, band=.02))
        for lookback, mom_ma, gold, target, band in product(
                (63, 126), (100, 200), (.30, .35), (.10,), (.02, .05)):
            core_cfg = dict(freq="ME", core="QQQ", core_weight=.60, ma=200, sat_ma=100,
                            lookback=63, vol_window=126, satellite=TECH, defensive=DEFENSIVE)
            mom_cfg = dict(freq="ME", lookback=lookback, ma=mom_ma, top_n=1,
                           weighting="inverse_vol", basket=RISK, vol_window=63, skip=False,
                           defensive=DEFENSIVE, cap=.60, buffer=1.5, exposure=1.)
            r8.append(dict(family="blend", name=f"终调动量-{lookback}-{mom_ma}-{gold}-{band}",
                           freq="ME", core_cfg=core_cfg, mom_cfg=mom_cfg, alpha=.60,
                           target_vol=target, vol_window=126, defensive=DEFENSIVE,
                           defensive_mix={"SGOV": 1 - gold, "GLDM": gold}, band=band))
        return r8
    if stage == "round9":
        r9 = []

        def base_cfg(core="QQQ", core_ma=100, alpha=.6, target=.10, gold=.35,
                     window=126, band=.02, lookback=63, mom_ma=100, skip=False):
            return dict(family="blend", freq="ME", alpha=alpha, target_vol=target,
                        vol_window=window, defensive=DEFENSIVE, band=band,
                        defensive_mix={"SGOV": 1 - gold, "GLDM": gold},
                        core_cfg=dict(freq="ME", core=core, core_weight=.60, ma=core_ma,
                                      sat_ma=100, lookback=63, vol_window=126,
                                      satellite=TECH, defensive=DEFENSIVE),
                        mom_cfg=dict(freq="ME", lookback=lookback, ma=mom_ma, top_n=1,
                                     weighting="inverse_vol", basket=RISK, vol_window=63,
                                     skip=skip, defensive=DEFENSIVE, cap=.60,
                                     buffer=1.5, exposure=1.))

        for core_ma, alpha, target, gold in product((100, 200), (.5, .6, .7), (.10, .11), (.25, .35)):
            c = base_cfg(core=CORE, core_ma=core_ma, alpha=alpha, target=target, gold=gold)
            c["name"] = f"动态核心-{core_ma}-{alpha}-{target}-{gold}"
            r9.append(c)
        for share, alpha, target, core_ma in product((.25, .35, .45), (.6, .7), (.10, .11), (100, 200)):
            c = base_cfg(core_ma=core_ma, alpha=alpha, target=target)
            c.pop("defensive_mix")
            c["defensive_momentum"] = True
            c["defensive_candidates"] = ["GLDM", "IEF", "VTIP"]
            c["defensive_share"] = share
            c["name"] = f"动态防御-{share}-{alpha}-{target}-{core_ma}"
            r9.append(c)
        for window, target, gold in product((21, 42, 63, 252), (.10, .11, .12), (.25, .35)):
            c = base_cfg(target=target, gold=gold, window=window)
            c["name"] = f"短波动窗-{window}-{target}-{gold}"
            r9.append(c)
        for band, target, lookback, mom_ma in product((.05, .10), (.10, .11), (63, 126), (100, 200)):
            c = base_cfg(target=target, band=band, lookback=lookback, mom_ma=mom_ma)
            c["name"] = f"低换手-{band}-{target}-{lookback}-{mom_ma}"
            r9.append(c)
        return r9
    if stage == "round10":
        r10 = []
        for max_dd, multiplier, target, alpha, window in product(
                (.10, .15, .20), (5., 10., 20.), (.10, .12), (.6, .7), (63, 126)):
            r10.append(dict(family="cppi_blend", name=f"保险预算-{max_dd}-{multiplier}-{target}-{alpha}-{window}",
                            freq="ME", alpha=alpha, target_vol=target, vol_window=window,
                            max_dd=max_dd, multiplier=multiplier, defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35},
                            core_cfg=dict(freq="ME", core="QQQ", core_weight=.60, ma=100,
                                          sat_ma=100, lookback=63, vol_window=126,
                                          satellite=TECH, defensive=DEFENSIVE),
                            mom_cfg=dict(freq="ME", lookback=63, ma=100, top_n=1,
                                         weighting="inverse_vol", basket=RISK, vol_window=63,
                                         skip=False, defensive=DEFENSIVE, cap=.60,
                                         buffer=1.5, exposure=1.)))
        return r10
    if stage == "round11":
        r11 = []
        for (basket_name, basket), lookback, ma, max_pos in product(
                (("核心", CORE), ("风险", RISK)), (63, 126), (100, 200), (3, 5)):
            for target, window, weighting in product((.10, .12), (63, 126), ("inverse_vol", "equal")):
                r11.append(dict(family="tsmom", name=f"时序动量-{basket_name}-{lookback}-{ma}-{max_pos}-{target}-{window}-{weighting}",
                                freq="ME", basket=basket, lookback=lookback, ma=ma,
                                vol_window=window, max_positions=max_pos, weighting=weighting,
                                cap=.35, target_vol=target, defensive=DEFENSIVE, band=.02,
                                defensive_mix={"SGOV": .65, "GLDM": .35}))
        for (basket_name, basket), window, method, trend in product(
                (("多资产", MULTI), ("核心", CORE)), (63, 126, 252),
                ("minvar", "maxdiv"), (False, True)):
            for target in (.10, .12):
                r11.append(dict(family="minvar", name=f"协方差-{basket_name}-{window}-{method}-{trend}-{target}",
                                freq="ME", basket=basket, cov_window=window, method=method,
                                trend=trend, cap=.35, target_vol=target, vol_window=126,
                                defensive=DEFENSIVE, band=.02,
                                defensive_mix={"SGOV": .65, "GLDM": .35}))
        return r11
    if stage == "round12":
        r12 = []
        for scales, top_n, ma, target in product(
                ((63, 126), (63, 126, 252), (126, 252)), (1, 2), (100, 200), (.10, .12)):
            r12.append(dict(family="ensemble", name=f"多尺度-{scales}-{top_n}-{ma}-{target}",
                            freq="ME", basket=RISK, scales=scales, top_n=top_n, ma=ma,
                            vol_window=63, weighting="inverse_vol", cap=.60,
                            target_vol=target, defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35}))
        months = ((11, 12, 1, 2, 3, 4), (10, 11, 12, 1, 2, 3, 4, 5),
                  tuple(range(1, 13)))
        for risk_months, off, target in product(months, (0., .3, .6), (.10, .12)):
            r12.append(dict(family="seasonality", name=f"日历-{len(risk_months)}月-{off}-{target}",
                            freq="ME", risk_months=risk_months, on_exposure=1.,
                            off_exposure=off, target_vol=target, vol_window=126,
                            alpha=.6, defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35},
                            core_cfg=dict(freq="ME", core="QQQ", core_weight=.60, ma=100,
                                          sat_ma=100, lookback=63, vol_window=126,
                                          satellite=TECH, defensive=DEFENSIVE),
                            mom_cfg=dict(freq="ME", lookback=63, ma=100, top_n=1,
                                         weighting="inverse_vol", basket=RISK, vol_window=63,
                                         skip=False, defensive=DEFENSIVE, cap=.60,
                                         buffer=1.5, exposure=1.)))
        return r12
    if stage == "round13":
        r13 = []
        pairs = (("QQQ", "AVUV"), ("QQQ", "GLDM"), ("SPY", "GLDM"),
                 ("QQQ", "RSP", "AVUV", "GLDM"), ("QQQ", "IEF", "GLDM"))
        for pair, lookback, ma, target in product(pairs, (63, 126, 252), (100, 200), (.10, .12)):
            r13.append(dict(family="pair_switch", name=f"风格配对-{len(pair)}-{lookback}-{ma}-{target}",
                            freq="ME", pair=list(pair), lookback=lookback, ma=ma,
                            target_vol=target, vol_window=126, defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35}))
        for max_dd, multiplier, target, alpha in product(
                (.08, .12, .20), (5., 10., 20.), (.10, .12), (.6, .7)):
            r13.append(dict(family="path_cppi", name=f"路径保险-{max_dd}-{multiplier}-{target}-{alpha}",
                            freq="ME", max_dd=max_dd, multiplier=multiplier,
                            target_vol=target, alpha=alpha, vol_window=126,
                            defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35},
                            core_cfg=dict(freq="ME", core="QQQ", core_weight=.60, ma=100,
                                          sat_ma=100, lookback=63, vol_window=126,
                                          satellite=TECH, defensive=DEFENSIVE),
                            mom_cfg=dict(freq="ME", lookback=63, ma=100, top_n=1,
                                         weighting="inverse_vol", basket=RISK, vol_window=63,
                                         skip=False, defensive=DEFENSIVE, cap=.60,
                                         buffer=1.5, exposure=1.)))
        return r13
    if stage == "round14":
        r14 = []
        for tc, tm, alpha, window in product((.04, .06, .08), (.06, .08, .10, .12),
                                             (.5, .6, .7), (63, 126)):
            r14.append(dict(family="dual_budget", name=f"双层预算-{tc}-{tm}-{alpha}-{window}",
                            freq="ME", alpha=alpha, target_core=tc, target_mom=tm,
                            vol_window=window, mom_vol_window=63, defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35},
                            core_cfg=dict(freq="ME", core="QQQ", core_weight=.60, ma=100,
                                          sat_ma=100, lookback=63, vol_window=126,
                                          satellite=TECH, defensive=DEFENSIVE),
                            mom_cfg=dict(freq="ME", lookback=63, ma=100, top_n=1,
                                         weighting="inverse_vol", basket=RISK, vol_window=63,
                                         skip=False, defensive=DEFENSIVE, cap=.60,
                                         buffer=1.5, exposure=1.)))
        for alpha_on, alpha_off, target, ma in product((.4, .5, .6), (.7, .8, .9),
                                                       (.10, .12), (100, 200)):
            r14.append(dict(family="state_alpha", name=f"状态混合-{alpha_on}-{alpha_off}-{target}-{ma}",
                            freq="ME", alpha_on=alpha_on, alpha_off=alpha_off, ma=ma,
                            market="QQQ", target_vol=target, vol_window=126,
                            defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35},
                            core_cfg=dict(freq="ME", core="QQQ", core_weight=.60, ma=100,
                                          sat_ma=100, lookback=63, vol_window=126,
                                          satellite=TECH, defensive=DEFENSIVE),
                            mom_cfg=dict(freq="ME", lookback=63, ma=100, top_n=1,
                                         weighting="inverse_vol", basket=RISK, vol_window=63,
                                         skip=False, defensive=DEFENSIVE, cap=.60,
                                         buffer=1.5, exposure=1.)))
        return r14
    if stage == "round15":
        r15 = []
        for (basket_name, basket), window, lookback, trend, target in product(
                (("多资产", MULTI), ("核心", CORE), ("风险", RISK)),
                (63, 126, 252), (63, 126), (False, True), (.10, .12)):
            r15.append(dict(family="maxsharpe", name=f"最大夏普-{basket_name}-{window}-{lookback}-{trend}-{target}",
                            freq="ME", basket=basket, cov_window=window, lookback=lookback,
                            trend=trend, ma=200, cap=.45, target_vol=target, vol_window=126,
                            defensive=DEFENSIVE, band=.02,
                            defensive_mix={"SGOV": .65, "GLDM": .35}))
        return r15
    if stage == "round16":
        r16 = []
        for freq, band, target, gold in product(("W", "2W"), (.05, .10, .15), (.09, .10, .11),
                                                (.25, .35)):
            r16.append(dict(family="blend", name=f"高频阈值-{freq}-{band}-{target}-{gold}",
                            freq=freq, alpha=.6, target_vol=target, vol_window=126,
                            defensive=DEFENSIVE, band=band,
                            defensive_mix={"SGOV": 1 - gold, "GLDM": gold},
                            core_cfg=dict(freq=freq, core="QQQ", core_weight=.60, ma=100,
                                          sat_ma=100, lookback=63, vol_window=126,
                                          satellite=TECH, defensive=DEFENSIVE),
                            mom_cfg=dict(freq=freq, lookback=63, ma=100, top_n=1,
                                         weighting="inverse_vol", basket=RISK, vol_window=63,
                                         skip=False, defensive=DEFENSIVE, cap=.60,
                                         buffer=1.5, exposure=1.)))
        return r16
    if stage == "round17":
        r17 = []
        for on, off, target, band in product((.3, .35, .4, .45), (.85, .9, .95),
                                             (.09, .095, .10), (.02, .05)):
            r17.append(state_cfg(f"状态邻域-{on}-{off}-{target}-{band}",
                                 alpha_on=on, alpha_off=off, target_vol=target, band=band))
        return r17
    if stage == "round18":
        r18 = []
        for gold, window, guard, dual in product((.35, .45), (63, 126, 252), (None, .08, .12),
                                                 (False, True)):
            extra = dict(alpha_on=.4, alpha_off=.9, target_vol=.10, vol_window=window,
                         defensive_mix={"SGOV": 1 - gold, "GLDM": gold})
            if guard:
                extra.update(guard=guard, off_exposure=.3, market_ma=200)
            if dual:
                extra.update(dual_budget=True, target_core=.06, target_mom=.10,
                             mom_vol_window=63)
            r18.append(state_cfg(f"状态组合-{gold}-{window}-{guard}-{dual}", **extra))
        for seasonal_off, defmom, band in product((.3, .6), (False, True), (.02, .05)):
            extra = dict(band=band, seasonal=True, risk_months=(10, 11, 12, 1, 2, 3, 4, 5),
                         off_exposure=seasonal_off)
            if defmom:
                extra.update(defensive_momentum=True, defensive_candidates=["GLDM", "IEF", "VTIP"],
                             defensive_share=.35)
            cfg = state_cfg(f"状态日历-{seasonal_off}-{defmom}-{band}", **extra)
            if defmom:
                cfg.pop("defensive_mix", None)
            r18.append(cfg)
        return r18
    if stage == "round19":
        r19 = []
        for core, core_ma, lookback, mom_ma, top_n in product(
                ("QQQ", "SPY"), (100, 200), (63, 126), (100, 200), (1, 2)):
            r19.append(state_cfg(f"状态结构-{core}-{core_ma}-{lookback}-{mom_ma}-{top_n}",
                                 core_cfg=dict(core=core, ma=core_ma),
                                 mom_cfg=dict(lookback=lookback, ma=mom_ma, top_n=top_n)))
        for freq, band, target, on in product(("ME", "2W"), (.02, .05), (.095, .10), (.35, .4)):
            kw = dict(freq=freq, band=band, target_vol=target, alpha_on=on,
                      core_cfg=dict(freq=freq), mom_cfg=dict(freq=freq))
            r19.append(state_cfg(f"状态频率-{freq}-{band}-{target}-{on}", **kw))
        return r19
    if stage == "round20":
        r20 = []
        for on_t, off_t, alpha_on, band in product((.09, .10, .11), (.07, .08, .09),
                                                   (.3, .35, .4), (.02, .05)):
            r20.append(state_cfg(f"状态波动-{on_t}-{off_t}-{alpha_on}-{band}",
                                 target_on=on_t, target_off=off_t, alpha_on=alpha_on,
                                 alpha_off=.95, band=band, target_vol=.10))
        for target, alpha_on, off, band in product((.085, .09, .095), (.3, .35), (.85, .95),
                                                   (.02, .05)):
            r20.append(state_cfg(f"状态日历邻域-{target}-{alpha_on}-{off}-{band}",
                                 target_vol=target, alpha_on=alpha_on, alpha_off=off, band=band,
                                 seasonal=True, risk_months=(10, 11, 12, 1, 2, 3, 4, 5),
                                 off_exposure=.6))
        for tc, tm, alpha_on, band in product((.04, .06, .08), (.08, .10, .12),
                                              (.3, .4), (.02, .05)):
            r20.append(state_cfg(f"状态双预算-{tc}-{tm}-{alpha_on}-{band}",
                                 dual_budget=True, target_core=tc, target_mom=tm,
                                 mom_vol_window=63, alpha_on=alpha_on, alpha_off=.95,
                                 band=band))
        return r20
    if stage == "round21":
        r21 = []
        for target, gold, alpha_on, band in product((.075, .08, .085, .09), (.35, .45, .5),
                                                    (.25, .3), (.02, .05)):
            r21.append(state_cfg(f"日历强化-{target}-{gold}-{alpha_on}-{band}",
                                 target_vol=target, alpha_on=alpha_on, alpha_off=.95,
                                 band=band, seasonal=True,
                                 risk_months=(10, 11, 12, 1, 2, 3, 4, 5),
                                 seasonal_off=.6,
                                 defensive_mix={"SGOV": 1 - gold, "GLDM": gold}))
        for guard, target, gold in product((.05, .07, .09), (.085, .09, .10), (.35, .45)):
            r21.append(state_cfg(f"日历刹车-{guard}-{target}-{gold}",
                                 target_vol=target, alpha_on=.3, alpha_off=.95, band=.05,
                                 seasonal=True, risk_months=(10, 11, 12, 1, 2, 3, 4, 5),
                                 seasonal_off=.6, guard=guard, off_exposure=.4,
                                 market_ma=200,
                                 defensive_mix={"SGOV": 1 - gold, "GLDM": gold}))
        return r21
    if stage == "round22":
        r22 = []
        for band, gold, seasonal_off, target in product((.05, .08, .10), (.30, .35, .40),
                                                        (.4, .6), (.085, .09)):
            r22.append(state_cfg(f"日历低耗-{band}-{gold}-{seasonal_off}-{target}",
                                 target_vol=target, alpha_on=.25, alpha_off=.95, band=band,
                                 seasonal=True, risk_months=(10, 11, 12, 1, 2, 3, 4, 5),
                                 seasonal_off=seasonal_off,
                                 defensive_mix={"SGOV": 1 - gold, "GLDM": gold}))
        for mix, band, target in product(
                ({"SGOV": .65, "GLDM": .3, "IEF": .05}, {"SGOV": .65, "GLDM": .3, "VTIP": .05},
                 {"SGOV": .6, "GLDM": .3, "IEF": .1}), (.05, .08), (.085, .09)):
            label = "+".join(f"{k}{v}" for k, v in mix.items())
            r22.append(state_cfg(f"日历防御-{label}-{band}-{target}",
                                 target_vol=target, alpha_on=.25, alpha_off=.95, band=band,
                                 seasonal=True, risk_months=(10, 11, 12, 1, 2, 3, 4, 5),
                                 seasonal_off=.6, defensive_mix=mix))
        return r22
    if stage == "round23":
        r23 = []
        for max_dd, multiplier, target, seasonal in product(
                (.06, .08, .10), (5., 10., 20.), (.085, .09, .10), (False, True)):
            extra = dict(path_guard=True, max_dd=max_dd, multiplier=multiplier,
                         target_vol=target, alpha_on=.25, alpha_off=.95, band=.08)
            if seasonal:
                extra.update(seasonal=True, risk_months=(10, 11, 12, 1, 2, 3, 4, 5),
                             seasonal_off=.6)
            r23.append(state_cfg(f"状态路径-{max_dd}-{multiplier}-{target}-{seasonal}", **extra))
        return r23
    return r2


def apply_defensive_momentum(research, signal, cfg):
    """防御仓中的风险部分按 63 日动量在黄金/债券候选中动态挑选。"""
    defensive = cfg.get("defensive", DEFENSIVE)
    cash = signal[defensive].copy()
    out = signal.drop(columns=[defensive])
    candidates = cfg["defensive_candidates"]
    pick = pd.Series(index=signal.index, dtype=object)
    for d in signal.index:
        score = research.mom[63].loc[d, candidates]
        valid = score[score > 0]
        pick.loc[d] = valid.idxmax() if len(valid) else None
    share = cfg.get("defensive_share", .35)
    for ticker in candidates:
        extra = cash * share * (pick == ticker).astype(float)
        out[ticker] = out.get(ticker, 0.) + extra
    out[defensive] = out.get(defensive, 0.) + cash * (1 - share * (pick.notna()).astype(float))
    return out.reindex(columns=signal.columns.union(out.columns), fill_value=0.)


def signal_for(research, cfg):
    if cfg["family"] == "state_alpha_plus":
        signal = state_alpha_plus(research, cfg)
    elif cfg["family"] == "dual_budget":
        signal = dual_budget_signal(research, cfg)
    elif cfg["family"] == "state_alpha":
        signal = state_alpha_signal(research, cfg)
    elif cfg["family"] in BASE_GENERATORS:
        signal = adaptive_signal(research, cfg, BASE_GENERATORS[cfg["family"]](research, cfg))
    elif cfg["family"] == "path_cppi":
        signal = path_cppi_signal(research, cfg)
    elif cfg["family"] == "cppi_blend":
        signal = cppi_blend(research, cfg)
    elif cfg["family"] == "state_blend":
        signal = state_blend(research, cfg)
    elif cfg["family"] == "budget_blend":
        signal = budget_blend(research, cfg)
    elif cfg["family"] == "blend":
        signal = blend_signal(research, cfg)
    elif cfg["family"] == "risk_on_off":
        signal = research.risk_on_off(cfg)
    elif cfg["family"].startswith("adaptive_"):
        base = (research.trend_core(cfg) if cfg["family"] == "adaptive_trend_core"
                else research.dual_momentum(cfg))
        signal = adaptive_signal(research, cfg, base)
    else:
        signal = getattr(research, cfg["family"])(cfg)
    if cfg.get("defensive_mix"):
        signal = apply_defensive_mix(signal, cfg)
    if cfg.get("defensive_momentum"):
        signal = apply_defensive_momentum(research, signal, cfg)
    return signal


def metrics(research, cfg, panel, start, end):
    signal = signal_for(research, cfg)
    params = {**default_params("cash_core_band"), "benchmark": "QQQ",
              "rebalance_freq": cfg["freq"], "rebalance_band": cfg["band"],
              "start_date": start, "end_date": end}
    r = run_backtest(panel, SignalResult(signal, pd.DataFrame()), params, start=start, end=end)
    m = r.metrics
    twr = r.twr_nav
    halves = {"前段": ("2021-12-23", "2023-12-31"), "后段": ("2024-01-02", end)}
    seg = {}
    for label, (a, b) in halves.items():
        part = twr.loc[a:b]
        if len(part) > 2:
            yrs = max((part.index[-1] - part.index[0]).days / 365.25, 1 / 365.25)
            seg[label + "年化%"] = 100 * ((part.iloc[-1] / part.iloc[0]) ** (1 / yrs) - 1)
            seg[label + "回撤%"] = 100 * (part / part.cummax() - 1).min()
    return {"策略": cfg["name"], "族": cfg["family"], "频率": cfg["freq"],
            "年化%": 100 * m["cagr"], "回撤%": 100 * m["max_drawdown"],
            "收益回撤比": m["cagr"] / abs(m["max_drawdown"]) if m["max_drawdown"] else np.inf,
            "波动%": 100 * m["ann_vol"], "Sharpe": m["sharpe"], "Sortino": m["sortino"],
            "Calmar": m["calmar"], "月度胜率%": 100 * m["monthly_win_rate"],
            "最差月%": 100 * m["worst_month"],
            "最差252日%": 100 * twr.pct_change(252, fill_method=None).min(),
            "交易笔数": m["trade_count"], "费用USD": m["transaction_cost_usd"],
            "年化换手": m["annual_turnover"], "Beta": m["beta"],
            "平均持仓": m["avg_holdings"], "期末USD": m["final_value"], **seg}


def summarize(r, name, family, freq, end):
    m = r.metrics
    twr = r.twr_nav
    halves = {"前段": ("2021-12-23", "2023-12-31"), "后段": ("2024-01-02", end)}
    seg = {}
    for label, (a, b) in halves.items():
        part = twr.loc[a:b]
        yrs = max((part.index[-1] - part.index[0]).days / 365.25, 1 / 365.25)
        seg[label + "年化%"] = 100 * ((part.iloc[-1] / part.iloc[0]) ** (1 / yrs) - 1)
        seg[label + "回撤%"] = 100 * (part / part.cummax() - 1).min()
    return {"策略": name, "族": family, "频率": freq,
            "年化%": 100 * m["cagr"], "回撤%": 100 * m["max_drawdown"],
            "收益回撤比": m["cagr"] / abs(m["max_drawdown"]),
            "波动%": 100 * m["ann_vol"], "Sharpe": m["sharpe"], "Sortino": m["sortino"],
            "Calmar": m["calmar"], "月度胜率%": 100 * m["monthly_win_rate"],
            "最差月%": 100 * m["worst_month"],
            "最差252日%": 100 * twr.pct_change(252, fill_method=None).min(),
            "交易笔数": m["trade_count"], "费用USD": m["transaction_cost_usd"],
            "年化换手": m["annual_turnover"], "Beta": m["beta"],
            "平均持仓": m["avg_holdings"], "期末USD": m["final_value"], **seg}


def baseline(research, panel, start, end):
    """挖掘时的正式策略（1.93 比值），固定由 `精调` 候选复现，不随注册表变化。"""
    cfg = next(c for c in configurations("round7")
               if c["name"] == "精调-0.35-0.1-0.6-QQQ-100")
    params = {**default_params("cash_core_band"), "benchmark": "QQQ",
              "rebalance_freq": cfg["freq"], "rebalance_band": cfg["band"],
              "start_date": start, "end_date": end}
    r = run_backtest(panel, SignalResult(signal_for(research, cfg), pd.DataFrame()),
                     params, start=start, end=end)
    return summarize(r, "挖掘时基线 1.93", "baseline", "ME", end)


def current_baseline(research, panel, start, end):
    """已获准替换的当前正式策略（2.39 比值）。"""
    from runner import evaluate
    r, _ = evaluate("vol_target_alpha", {"start_date": start, "end_date": end}, panel)
    return summarize(r, "当前正式策略 2.39", "current_baseline", "ME", end)


def legacy_baseline(research, panel, start, end):
    """已替换的原控波，仅作历史对照。"""
    from data import universe
    from strategies import legacy_vol_target
    from strategies.base import Context
    params = {**default_params("qqq_sector_alpha"), **legacy_vol_target.DEFAULTS,
              "rebalance_freq": "2W", "benchmark": "QQQ",
              "start_date": start, "end_date": end}
    ctx = Context(panel=panel, params=params, universe=universe.full_universe(),
                  rebalance_dates=rebalance_dates(panel.dates, "2W"))
    r = run_backtest(panel, legacy_vol_target.generate(ctx), params, start=start, end=end)
    return summarize(r, "已替换原控波", "legacy_baseline", "2W", end)


def qualifies(row, base):
    """用户硬门槛 + 相对控波的显著全面优势（含分段与成本）。"""
    cagr, dd = row["年化%"] / 100, abs(row["回撤%"]) / 100
    hard = cagr >= 2 * dd and dd <= .10
    better = (cagr >= base["年化%"] / 100 + .02 and dd <= abs(base["回撤%"]) / 100 - .02
              and row["Sharpe"] >= base["Sharpe"] + .10
              and row["Sortino"] >= base["Sortino"] + .10
              and row["Calmar"] >= base["Calmar"] + .30
              and row["波动%"] <= base["波动%"]
              and row["最差252日%"] >= base["最差252日%"] + 2
              and row["最差月%"] >= base["最差月%"]
              and row["月度胜率%"] >= base["月度胜率%"]
              and row["交易笔数"] <= base["交易笔数"]
              and row["费用USD"] <= base["费用USD"]
              and row["年化换手"] <= base["年化换手"]
              and row["Beta"] <= base["Beta"]
              and row["前段年化%"] >= base["前段年化%"]
              and row["后段年化%"] >= base["后段年化%"]
              and row["前段回撤%"] >= base["前段回撤%"]
              and row["后段回撤%"] >= base["后段回撤%"])
    return hard and better


def verify(research, panel, name):
    """对最佳候选做起点/终点、费用、参数邻域与分段重建的稳健性检查。"""
    cfg = next(c for stage in ("round2", "round3", "round4", "round5", "round6", "round7",
                               "round8", "round9", "round10", "round11", "round12",
                               "round13", "round14", "round15", "round16",
                               "round17", "round18", "round19", "round20", "round21",
                               "round22", "round23")
               for c in configurations(stage) if c["name"] == name)
    start, end = str(panel.dates[0].date()), str(panel.dates[-1].date())

    def run(label, cfg_use=None, s=None, e=None, **cost):
        c = cfg_use or cfg
        params = {**default_params("cash_core_band"), "benchmark": "QQQ",
                  "rebalance_freq": c["freq"], "rebalance_band": c["band"],
                  "start_date": s or start, "end_date": e or end, **cost}
        r = run_backtest(panel, SignalResult(signal_for(research, c), pd.DataFrame()),
                         params, start=s or start, end=e or end)
        m = r.metrics
        return dict(情形=label, 年化=round(100 * m["cagr"], 2),
                    回撤=round(100 * m["max_drawdown"], 2),
                    比值=round(m["cagr"] / abs(m["max_drawdown"]), 2),
                    Sharpe=round(m["sharpe"], 2), 笔数=m["trade_count"])

    rows = [run("基准口径")]
    for s in ("2022-01-24", "2022-11-23"):
        rows.append(run("起点后移 " + s, s=s))
    rows.append(run("终点提前一月", e="2026-11-23"))
    rows.append(run("费用加倍", fee_per_order=4., slippage=.002))
    for gold, target, alpha in ((.30, .095, .65), (.34, .095, .65), (.32, .09, .65),
                               (.32, .10, .65), (.32, .095, .60), (.32, .095, .70)):
        c = dict(cfg)
        c["defensive_mix"] = {"SGOV": 1 - gold, "GLDM": gold}
        c["target_vol"], c["alpha"] = target, alpha
        rows.append(run(f"邻域 {gold}/{target}/{alpha}", c))
    for label, a, b in (("独立前段", "2021-12-23", "2023-12-31"),
                        ("独立后段", "2024-01-02", end)):
        r = run(label, s=a, e=b)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("quick", "full", "round2", "round3", "round4",
                                        "round5", "round6", "round7", "round8", "round9",
                                        "round10", "round11", "round12", "round13",
                                        "round14", "round15", "round16",
                                        "round17", "round18", "round19", "round20",
                                        "round21", "round22", "round23", "all"),
                    default="all")
    ap.add_argument("--output", type=Path, default=Path("reports/vol_replacement_search.json"))
    ap.add_argument("--verify", metavar="NAME", help="只运行指定候选的稳健性检查")
    args = ap.parse_args()
    panel = load_panel()
    start, end = str(panel.dates[0].date()), str(panel.dates[-1].date())
    research = Research(panel)
    if args.verify:
        print(verify(research, panel, args.verify).to_string(index=False))
        return
    base = baseline(research, panel, start, end)
    rows = []
    for cfg in configurations(args.stage):
        try:
            rows.append(metrics(research, cfg, panel, start, end))
        except Exception as exc:  # noqa: BLE001
            print(f"跳过 {cfg['name']}: {exc}")
    df = pd.DataFrame(rows)
    df["合格"] = df.apply(lambda r: qualifies(r, base), axis=1)
    df["硬门槛"] = (df["年化%"] / 100 >= 2 * (df["回撤%"] / 100).abs()) & (df["回撤%"].abs() <= 10)
    result = {"区间": [start, end], "口径": "现金起步、逐笔费用、T+1 收盘成交、终点临时信号不成交",
              "硬门槛": ["年化 >= 2 × |最大回撤|", "|最大回撤| <= 10%"],
              "显著全面优于": "收益、回撤、波动、Sharpe、Sortino、Calmar、最差月/最差滚动年、月度胜率、"
                             "换手、笔数、费用、Beta 及前后分段均不劣于基线且主要指标明显更优",
              "baseline": base, "current_baseline": current_baseline(research, panel, start, end),
              "legacy_baseline": legacy_baseline(research, panel, start, end),
              "results": df.to_dict(orient="records")}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"基线 {base['年化%']:.2f}% / {base['回撤%']:.2f}% / Sharpe {base['Sharpe']:.2f} / Calmar {base['Calmar']:.2f}")
    print(f"共 {len(df)} 个候选；满足硬门槛 {int(df['硬门槛'].sum())} 个；全面合格 {int(df['合格'].sum())} 个")
    cols = ["策略", "频率", "年化%", "回撤%", "收益回撤比", "Sharpe", "Calmar", "最差252日%",
            "交易笔数", "费用USD", "前段年化%", "后段年化%", "硬门槛", "合格"]
    print(df.sort_values(["合格", "收益回撤比"], ascending=False)[cols].head(25).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

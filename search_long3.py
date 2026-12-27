"""长历史（2005 起）第三轮：从零设计「低回撤」候选族，全部用真实引擎回测。

族：
  A 横截面趋势（跨资产 12-1 动量 + 200 日线过滤，持前 k 只，逆波动加权，组合波动目标）
  B 多资产时序趋势（每个资产独立按 200 日线开关，逆波动加权，组合波动目标）
  C 双动量 + 现金/黄金防御
  D 固定风险预算 + 趋势过滤（60/40 类）
所有族的仓位缩放到目标波动，波动用「风险仓组合自身」的已实现波动（避免现金期塌缩）。
"""
from __future__ import annotations

import multiprocessing as mp
import time
from itertools import product

import numpy as np
import pandas as pd

import search_vol_v3 as v3
from long_panel import long_panel

START = "2005-01-03"
DEF = ["SGOV", "SHV", "SHY", "GLD", "GLDM", "IEF", "TIP", "TLT", "VTIP", "BND", "AGG", "HYG", "LQD", "IAU"]
UNIV = ["QQQ", "SPY", "IWM", "RSP", "VTI", "VXUS", "EFA", "EEM", "EWY", "SMH", "SOXX", "VGT", "XLK",
        "IGV", "XLV", "XLF", "XLE", "XLI", "VNQ", "GLD", "IEF", "TLT", "TIP", "HYG", "LQD"]
PANEL = None
M = None


def _init():
    global PANEL, M
    PANEL = long_panel()
    M = v3.Miner(PANEL)


def _prep():
    p = PANEL.adj_close
    r = p.pct_change(fill_method=None).fillna(0.)
    ma = p.rolling(200, min_periods=100).mean()
    mom = p.shift(21) / p.shift(252) - 1
    vol = r.rolling(63, min_periods=40).std() * np.sqrt(252)
    return p, r, ma, mom, vol


def make_signal(rule, freq="ME"):
    p, r, ma, mom, vol = _prep()
    dates = M.r.sig_dates[freq]
    rows = []
    for d in dates:
        w = rule(d, p, r, ma, mom, vol)
        rows.append(w)
    sig = pd.DataFrame(rows, index=dates).reindex(columns=p.columns).fillna(0.)
    sig.index.name = "date"
    return sig


def apply_vol_target(sig, target, vol_window=126, max_expo=1.0, mix=None):
    """按风险仓（非防御资产）自身波动缩放。"""
    p = PANEL.adj_close
    r = p.pct_change(fill_method=None).fillna(0.)
    defc = [c for c in sig.columns if c in DEF]
    risk = sig.drop(columns=defc)
    rs = risk.sum(axis=1)
    norm = risk.div(rs.replace(0, np.nan), axis=0).ffill().fillna(0.)
    norm_d = norm.reindex(p.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (norm_d * r.drop(columns=defc)).sum(axis=1)
    v = port.rolling(vol_window, min_periods=40).std() * np.sqrt(252)
    expo = (target / v).clip(upper=max_expo).fillna(1.)
    expo = expo.reindex(sig.index)
    out = risk.mul(expo, axis=0)
    cash = (1 - out.sum(axis=1)).clip(lower=0.)
    mix = mix or {"SGOV": .8, "GLDM": .2}
    for t, v_ in mix.items():
        out[t] = out.get(t, 0.) + cash * v_
    return out


def run(sig, **cost):
    from backtest import run_backtest
    from runner import default_params
    from strategies.base import SignalResult
    params = {**default_params("cash_core_band"), "benchmark": "QQQ", "rebalance_freq": "ME",
              "rebalance_band": .10, "start_date": START, **cost}
    return run_backtest(PANEL, SignalResult(sig, pd.DataFrame()), params, start=START)


def stats(r):
    m = r.metrics
    rr = r.twr_nav.pct_change(fill_method=None).iloc[1:].fillna(0.)
    yr = {y: ((1 + g).prod() - 1, ((1 + g).cumprod() / (1 + g).cumprod().cummax() - 1).min())
          for y, g in rr.groupby(rr.index.year)}
    return dict(年化=100 * m["cagr"], 回撤=100 * m["max_drawdown"], Sharpe=m["sharpe"],
                Calmar=m["calmar"], 笔数=m["trade_count"],
                最差年收益=100 * min(v[0] for v in yr.values()),
                最差年回撤=100 * min(v[1] for v in yr.values()))


def rule_xs(k, lb=252, top=False):
    def f(d, p, r, ma, mom, vol):
        ok = (mom.loc[d] > 0) & (p.loc[d] > ma.loc[d]) & p.loc[d].notna()
        cand = [t for t in UNIV if t in p.columns and ok.get(t, False)]
        if not cand:
            return {}
        score = mom.loc[d, cand].sort_values(ascending=top)
        sel = list(score.index[:k])
        iv = 1 / vol.loc[d, sel].clip(lower=.05)
        return {t: float(x) for t, x in (iv / iv.sum()).items()}
    return f


def rule_ts(basket):
    def f(d, p, r, ma, mom, vol):
        sel = [t for t in basket if p.loc[d, t] > ma.loc[d, t] and mom.loc[d, t] > 0]
        if not sel:
            return {}
        iv = 1 / vol.loc[d, sel].clip(lower=.05)
        return {t: float(x) for t, x in (iv / iv.sum()).items()}
    return f


def eval_cfg(item):
    name, sig, target, mix = item
    try:
        r = run(apply_vol_target(sig, target, mix=mix))
        return name, stats(r)
    except Exception as e:  # noqa: BLE001
        return name, {"err": str(e)[:80]}


def main():
    _init()
    sigs = {}
    sigs["xs3"] = make_signal(rule_xs(3))
    sigs["xs5"] = make_signal(rule_xs(5))
    sigs["xs1"] = make_signal(rule_xs(1))
    sigs["ts_broad"] = make_signal(rule_ts(UNIV))
    sigs["ts_core"] = make_signal(rule_ts(["QQQ", "SPY", "IWM", "EFA", "EEM", "GLD", "IEF", "TLT", "VNQ", "HYG"]))
    sigs["ts_eq"] = make_signal(rule_ts(["QQQ", "EFA", "EEM", "GLD", "IEF", "TLT", "VNQ"]))
    items = []
    for sname, sig in sigs.items():
        for t in (.05, .06, .07, .08, .09, .10):
            items.append((f"{sname}-{t}", sig, t, {"SGOV": .8, "GLDM": .2}))
    rows = []
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        for name, st in pool.imap_unordered(eval_cfg, items):
            rows.append({"策略": name, **st})
    df = pd.DataFrame(rows).sort_values("Calmar", ascending=False)
    print(df.round(2).to_string(index=False))
    df.to_json("reports/long3.json", orient="records", force_ascii=False)


if __name__ == "__main__":
    main()

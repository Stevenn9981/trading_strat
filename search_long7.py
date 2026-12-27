"""长历史第七轮：在 xs1（跨资产动量）基础上提高年化，回撤须 <=10%（22 年）。

改进方向：
  1) 风险仓加入「核心永远在」的底仓（QQQ/SPY 固定 20-40%），其余动量选一只
  2) 动量选出后，只用 200 日线过滤，不用绝对动量门槛（减少现金时间）
  3) 目标波动 + 波动窗口 + 暴露平滑
  4) 防御仓黄金比例
  5) 双动量（选 2 只各半）与动量阈值
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import product

import numpy as np
import pandas as pd

import search_long3 as s3
import search_long4 as s4

UNIV = s4.UNIV
P = R = MA = None


def _init():
    global P, R, MA
    s4._init()
    P, R, MA = s4.P, s4.R, s4.MA


def xs_signal(univ, lb=252, skip=21, k=1, ma_n=100, freq="ME", core=None, core_w=0.0, min_mom=0.0):
    mom = P.shift(skip) / P.shift(lb + skip) - 1
    vol = R.rolling(63, min_periods=40).std() * np.sqrt(252)
    dates = s3.M.r.sig_dates[freq]
    rows = []
    for d in dates:
        ok = (mom.loc[d] > min_mom) & (P.loc[d] > MA[ma_n].loc[d]) & P.loc[d].notna()
        cand = [t for t in univ if t in P.columns and bool(ok.get(t, False))]
        w = {}
        if core and core_w > 0:
            w[core] = core_w
        if cand:
            sel = list(mom.loc[d, cand].sort_values(ascending=False).index[:k])
            iv = 1 / vol.loc[d, sel].clip(lower=.05)
            iv = iv / iv.sum() * (1 - core_w)
            w.update({t: float(x) for t, x in iv.items()})
        rows.append(w)
    sig = pd.DataFrame(rows, index=dates).reindex(columns=P.columns).fillna(0.)
    sig.index.name = "date"
    return sig


def apply_vt(sig, target, vw=126, gold=.2, smooth=0, max_expo=1.0):
    defc = [c for c in sig.columns if c in s3.DEF]
    risk = sig.drop(columns=defc)
    rs = risk.sum(axis=1)
    norm = risk.div(rs.replace(0, np.nan), axis=0).ffill().fillna(0.)
    nd = norm.reindex(P.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (nd * R.drop(columns=defc)).sum(axis=1)
    v = port.rolling(vw, min_periods=40).std() * np.sqrt(252)
    expo = (target / v).clip(upper=max_expo).fillna(1.)
    if smooth:
        expo = expo.ewm(span=smooth, min_periods=1).mean()
    expo = expo.reindex(sig.index)
    out = risk.mul(expo, axis=0)
    cash = (1 - out.sum(axis=1)).clip(lower=0.)
    out["SGOV"] = out.get("SGOV", 0.) + cash * (1 - gold)
    out["GLDM"] = out.get("GLDM", 0.) + cash * gold
    return out


def ev(item):
    name, kw, vt = item
    try:
        sig = xs_signal(**kw)
        w = apply_vt(sig, **vt)
        return name, s3.stats(s3.run(w))
    except Exception as e:  # noqa: BLE001
        return name, {"err": str(e)[:80]}


def main():
    items = []
    base = dict(univ=UNIV)
    vt0 = dict(target=.05, vw=126, gold=.2)
    # 1) 底仓核心
    for cw, c in product((.2, .3, .4, .5), ("QQQ", "SPY")):
        items.append((f"core-{c}{cw}-t.05", {**base, "core": c, "core_w": cw}, vt0))
        items.append((f"core-{c}{cw}-t.04", {**base, "core": c, "core_w": cw}, {**vt0, "target": .04}))
    # 2) 无绝对动量门槛
    for t in (.04, .05, .06):
        items.append((f"nomom-{t}", {**base, "min_mom": -9}, {**vt0, "target": t}))
    # 3) 平滑 + 窗口
    for sm, t in product((5, 10), (.04, .05, .06)):
        items.append((f"smooth{sm}-{t}", base, {**vt0, "smooth": sm, "target": t}))
    for vw, t in product((63, 252), (.04, .05, .06)):
        items.append((f"vw{vw}-{t}", base, {**vt0, "vw": vw, "target": t}))
    # 4) 黄金比例
    for g, t in product((.0, .1, .2, .3), (.04, .05)):
        items.append((f"gold{g}-{t}", base, {**vt0, "gold": g, "target": t}))
    # 5) k=2
    for t in (.04, .05, .06):
        items.append((f"k2-{t}", {**base, "k": 2}, {**vt0, "target": t}))
    rows = []
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        for name, st in pool.imap_unordered(ev, items):
            rows.append({"策略": name, **st})
    df = pd.DataFrame(rows).sort_values("Calmar", ascending=False)
    df.to_json("reports/long7.json", orient="records", force_ascii=False)
    ok = df[df["回撤"].abs() <= 10]
    print("回撤<=10%:", len(ok))
    print(ok.round(2).head(25).to_string(index=False))
    print("\n按 Calmar 前 10：")
    print(df.head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

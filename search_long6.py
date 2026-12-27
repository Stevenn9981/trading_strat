"""长历史第六轮：xs1 基础上提高年化的尝试（22 年回撤仍须 <=10%）。

变体：
  A 波动估计窗口（21/42/63/126）与目标波动
  B 波动调整动量（动量/波动 排序）
  C 风险仓可加入更多资产（加密无；加入 EFA/EEM/VWO/XL* 行业）
  D 趋势过滤用 200 日线 + 12-1 动量 + 动量阈值为正
  E 组合：xs1 + 固定核心（QQQ 或 SPY）小仓位
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import product

import numpy as np
import pandas as pd

import search_long3 as s3
import search_long4 as s4

UNIV = s4.UNIV
EXTRA = ["DIA", "IVV", "VOO", "ITOT", "SCHB", "VEA", "VWO", "EWY", "XLB", "XLC", "XLP", "XLU", "XLY",
         "XLRE", "SOXX", "VGT", "IGV", "VNQ", "TIP", "BND", "AGG", "IAU", "SHV", "SHY"]
P = R = MA = None


def _init():
    global P, R, MA
    s4._init()
    P, R, MA = s4.P, s4.R, s4.MA


def signal(univ, lb=252, skip=21, k=1, ma_n=100, vol_adj=False, freq="ME", min_mom=0.0):
    mom = P.shift(skip) / P.shift(lb + skip) - 1
    vol = R.rolling(63, min_periods=40).std() * np.sqrt(252)
    score = mom / vol if vol_adj else mom
    dates = s3.M.r.sig_dates[freq]
    rows = []
    for d in dates:
        ok = (mom.loc[d] > min_mom) & (P.loc[d] > MA[ma_n].loc[d]) & P.loc[d].notna()
        cand = [t for t in univ if t in P.columns and bool(ok.get(t, False))]
        if not cand:
            rows.append({})
            continue
        sel = list(score.loc[d, cand].sort_values(ascending=False).index[:k])
        iv = 1 / vol.loc[d, sel].clip(lower=.05)
        rows.append({t: float(x) for t, x in (iv / iv.sum()).items()})
    sig = pd.DataFrame(rows, index=dates).reindex(columns=P.columns).fillna(0.)
    sig.index.name = "date"
    return sig


def apply_vt(sig, target, vw=126, gold=.2):
    defc = [c for c in sig.columns if c in s3.DEF]
    risk = sig.drop(columns=defc)
    rs = risk.sum(axis=1)
    norm = risk.div(rs.replace(0, np.nan), axis=0).ffill().fillna(0.)
    nd = norm.reindex(P.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (nd * R.drop(columns=defc)).sum(axis=1)
    v = port.rolling(vw, min_periods=40).std() * np.sqrt(252)
    expo = (target / v).clip(upper=1.).fillna(1.).reindex(sig.index)
    out = risk.mul(expo, axis=0)
    cash = (1 - out.sum(axis=1)).clip(lower=0.)
    out["SGOV"] = out.get("SGOV", 0.) + cash * (1 - gold)
    out["GLDM"] = out.get("GLDM", 0.) + cash * gold
    return out


def ev(item):
    name, kw, target, vw, gold = item
    try:
        w = apply_vt(signal(**kw), target, vw, gold)
        return name, s3.stats(s3.run(w))
    except Exception as e:  # noqa: BLE001
        return name, {"err": str(e)[:80]}


def main():
    items = []
    base = dict(univ=UNIV)
    for vw, t in product((21, 42, 63, 126), (.04, .05, .06, .07)):
        items.append((f"vw{vw}-t{t}", base, t, vw, .2))
    for t in (.04, .05, .06):
        items.append((f"voladj-t{t}", {**base, "vol_adj": True}, t, 63, .2))
        items.append((f"univExtra-t{t}", {**base, "univ": UNIV + EXTRA}, t, 63, .2))
        items.append((f"k2-t{t}", {**base, "k": 2}, t, 63, .2))
        items.append((f"f2W-t{t}", {**base, "freq": "2W"}, t, 63, .2))
    rows = []
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        for name, st in pool.imap_unordered(ev, items):
            rows.append({"策略": name, **st})
    df = pd.DataFrame(rows).sort_values("Calmar", ascending=False)
    df.to_json("reports/long6.json", orient="records", force_ascii=False)
    ok = df[df["回撤"].abs() <= 10]
    print("回撤<=10%:", len(ok))
    print(ok.round(2).head(25).to_string(index=False))


if __name__ == "__main__":
    main()

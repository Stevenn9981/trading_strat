"""长历史第五轮：对 xs（跨资产动量）族做样本外检验。

1) 参数集成：把 lb/ma/skip 相邻参数的目标权重等权平均，降低对单一参数的依赖。
2) 滚动前推：每年用截至上一年的数据在族内挑选（回撤<=10% 且 Calmar 最高），
   下一年持有；拼出 2012~2026 的样本外曲线。
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import product

import numpy as np
import pandas as pd

import search_long3 as s3
import search_long4 as s4

P = R = None


def _init():
    global P, R
    s4._init()
    P, R = s4.P, s4.R


def build_weights(kw, target, gold):
    sig = s4.signal(**kw)
    return s3.apply_vol_target(sig, target, mix={"SGOV": 1 - gold, "GLDM": gold})


def ev(item):
    name, kw, target, gold = item
    w = build_weights(kw, target, gold)
    r = s3.run(w)
    rr = r.twr_nav.pct_change(fill_method=None).iloc[1:].fillna(0.)
    return name, rr.rename(name), s3.stats(r)


def perf(r):
    r = r.dropna()
    if len(r) < 20:
        return dict(年化=0., 回撤=0., Sharpe=0., Calmar=0.)
    n = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = n.iloc[-1] ** (1 / yrs) - 1
    dd = (n / n.cummax() - 1).min()
    vol = r.std() * np.sqrt(252)
    return dict(年化=100 * cagr, 回撤=100 * dd,
                Sharpe=(r.mean() * 252 - .04) / vol if vol else 0., Calmar=cagr / abs(dd) if dd < 0 else 0.)


def main():
    fam = []
    for lb, ma_n, skip in product((126, 252), (100, 200), (0, 21)):
        for k in (1, 2):
            for t in (.04, .05):
                fam.append((f"lb{lb}-ma{ma_n}-s{skip}-k{k}-t{t}", dict(ma_n=ma_n, lb=lb, skip=skip, k=k), t, .2))
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        res = list(pool.imap_unordered(ev, fam))
    rets = pd.DataFrame({n: rr for n, rr, _ in res})
    stats = pd.DataFrame({n: st for n, _, st in res}).T
    rets.to_parquet("reports/long5_returns.parquet")
    print("族内合格(回撤<=10%)：", (stats["回撤"].abs() <= 10).sum(), "/", len(stats))

    # 1) 集成：所有合格者等权；相邻参数集成
    good = stats[stats["回撤"].abs() <= 10].index
    ens = rets[good].mean(axis=1)
    print("合格者等权集成：", {k: round(v, 2) for k, v in perf(ens).items()})
    core = [n for n in good if n.startswith(("lb252-ma100-s21-k1-t0.05", "lb252-ma100-s21-k1-t0.04",
                                              "lb252-ma200-s21-k2-t0.05", "lb126-ma100-s21-k2-t0.05"))]
    print("核心四成员集成：", {k: round(v, 2) for k, v in perf(rets[core].mean(axis=1)).items()}, core)

    # 2) 滚动前推：每年年初用历史数据选
    years = list(range(2012, 2027))
    oos, picks = [], {}
    for y in years:
        tr = rets[rets.index.year < y]
        st = pd.DataFrame({n: perf(g) for n, g in tr.items()}).T
        q = st[st["回撤"].abs() <= 10]
        if q.empty:
            q = st
        pick = q["Calmar"].idxmax()
        picks[y] = pick
        oos.append(rets.loc[str(y), pick])
    oos = pd.concat(oos)
    print("滚动前推样本外 2012-2026：", {k: round(v, 2) for k, v in perf(oos).items()})
    print("样本外分年：", (oos.groupby(oos.index.year).apply(lambda x: (1 + x).prod() - 1) * 100).round(1).to_dict())
    print("每年选中：", picks)
    out = pd.DataFrame({"策略": list(stats.index), **{k: stats[k].values for k in stats.columns}})
    out.to_json("reports/long5.json", orient="records", force_ascii=False)


if __name__ == "__main__":
    main()

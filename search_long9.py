"""长历史第九轮：xs-core 族的滚动前推检验 + 与当前控波的信号级混合测试。

滚动前推：每年 1 月用此前全部历史，在 xs-core 族（core_w, target, gold, ma, freq）里
选出「回撤<=10% 且 Calmar 最高」的参数，持有一年；拼接 2012-2026 样本外曲线。
混合：把 xs-core 的目标权重与当前控波的目标权重按比例相加（真实引擎回测）。
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import product

import numpy as np
import pandas as pd

import search_long3 as s3
import search_long7 as s7
import search_vol_v3 as v3

P = R = None


def _init():
    global P, R
    s7._init()
    P, R = s7.P, s7.R


def perf(r):
    r = r.dropna()
    if len(r) < 20:
        return dict(年化=0., 回撤=0., Sharpe=0., Calmar=0.)
    n = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = n.iloc[-1] ** (1 / yrs) - 1
    dd = (n / n.cummax() - 1).min()
    v = r.std() * np.sqrt(252)
    return dict(年化=100 * cagr, 回撤=100 * dd, Sharpe=(r.mean() * 252 - .04) / v if v else 0.,
                Calmar=cagr / abs(dd) if dd < 0 else 0.)


def build(kw, vt):
    return s7.apply_vt(s7.xs_signal(**kw), **vt)


def ev(item):
    name, kw, vt = item
    w = build(kw, vt)
    r = s3.run(w)
    rr = r.twr_nav.pct_change(fill_method=None).iloc[1:].fillna(0.)
    return name, rr, s3.stats(r), w


def main():
    _init()
    items = []
    for cw, t, g in product((.4, .5, .6), (.04, .045, .05), (.2, .3)):
        items.append((f"cw{cw}-t{t}-g{g}", dict(univ=s7.UNIV, core="QQQ", core_w=cw),
                      dict(target=t, vw=126, gold=g)))
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        res = list(pool.imap_unordered(ev, items))
    rets = pd.DataFrame({n: rr for n, rr, _, _ in res})
    stats = pd.DataFrame({n: st for n, _, st, _ in res}).T
    print("族内回撤<=10%:", (stats["回撤"].abs() <= 10).sum(), "/", len(stats))
    print(stats.sort_values("Calmar", ascending=False).round(2).head(10).to_string())

    # 滚动前推
    oos, picks = [], {}
    for y in range(2012, 2027):
        tr = rets[rets.index.year < y]
        st = pd.DataFrame({n: perf(g) for n, g in tr.items()}).T
        q = st[st["回撤"].abs() <= 10]
        if q.empty:
            q = st
        pick = q["Calmar"].idxmax()
        picks[y] = pick
        oos.append(rets.loc[str(y), pick])
    oos = pd.concat(oos)
    print("xs-core 滚动前推 2012-2026：", {k: round(v, 2) for k, v in perf(oos).items()})
    print("样本外分年：", (oos.groupby(oos.index.year).apply(lambda x: (1 + x).prod() - 1) * 100).round(1).to_dict())
    print("每年选中：", picks)

    # 与当前控波在信号层混合（等权目标权重相加）
    miner = v3.Miner(s3.PANEL)
    cur_sig = miner.signal(v3.make("cur"))
    best = "cw0.5-t0.045-g0.2"
    cfgmap = {it[0]: it for it in items}
    w_xs = build(cfgmap[best][1], cfgmap[best][2])
    for wcur in (0., .15, .2, .25, .3):
        # 目标权重线性混合后重新归一化到 ≤1（保留现金）
        mix = w_xs.mul(1 - wcur).add(cur_sig.reindex(w_xs.index).fillna(0.).mul(wcur), fill_value=0.)
        r = s3.run(mix)
        rr = r.twr_nav.pct_change(fill_method=None).iloc[1:].fillna(0.)
        print(f"xs-core(0.045) {1 - wcur:.2f} + 当前控波 {wcur:.2f}:",
              {k: round(v, 2) for k, v in perf(rr).items()},
              "2022-26:", {k: round(v, 2) for k, v in perf(rr["2022":]).items()})
    rets.to_parquet("reports/long9_returns.parquet")
    stats.to_json("reports/long9.json", orient="records", force_ascii=False)


if __name__ == "__main__":
    main()

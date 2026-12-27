"""长历史（2005 起）第四轮：围绕「横截面动量 xs1」细化并做稳健性检查。

xs1：每月末在 25 个跨资产 ETF 中，选 12-1 动量最强且站上 200 日线、动量为正的那一只，
逆波动权重（只有一只即满仓风险仓），再按风险仓自身 126 日已实现波动缩放到目标波动，
余款 80% SGOV + 20% GLDM。回撤 22 年 <= 10% 的硬约束下寻找最高年化。
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import product

import numpy as np
import pandas as pd

import search_long3 as s3
from long_panel import long_panel

START = "2005-01-03"
UNIV = ["QQQ", "SPY", "IWM", "RSP", "VTI", "VXUS", "EFA", "EEM", "EWY", "SMH", "SOXX", "VGT", "XLK",
        "IGV", "XLV", "XLF", "XLE", "XLI", "VNQ", "GLD", "IEF", "TLT", "TIP", "HYG", "LQD"]
P = R = MA = None
CACHE = {}


def _init():
    global P, R, MA
    s3._init()
    P = s3.PANEL.adj_close
    R = P.pct_change(fill_method=None).fillna(0.)
    MA = {n: P.rolling(n, min_periods=n // 2).mean() for n in (50, 100, 150, 200)}
    CACHE.clear()


def signal(ma_n=200, lb=252, skip=21, k=1, freq="ME", min_mom=0.0):
    key = (ma_n, lb, skip, k, freq, min_mom)
    if key in CACHE:
        return CACHE[key]
    mom = P.shift(skip) / P.shift(lb + skip) - 1
    vol = R.rolling(63, min_periods=40).std() * np.sqrt(252)
    dates = s3.M.r.sig_dates[freq]
    rows = []
    for d in dates:
        ok = (mom.loc[d] > min_mom) & (P.loc[d] > MA[ma_n].loc[d]) & P.loc[d].notna()
        cand = [t for t in UNIV if t in P.columns and bool(ok.get(t, False))]
        if not cand:
            rows.append({})
            continue
        sel = list(mom.loc[d, cand].sort_values(ascending=False).index[:k])
        iv = 1 / vol.loc[d, sel].clip(lower=.05)
        rows.append({t: float(x) for t, x in (iv / iv.sum()).items()})
    sig = pd.DataFrame(rows, index=dates).reindex(columns=P.columns).fillna(0.)
    sig.index.name = "date"
    CACHE[key] = sig
    return sig


def ev(item):
    name, kw, target, mix = item
    try:
        sig = signal(**kw)
        w = s3.apply_vol_target(sig, target, vol_window=126, mix=mix)
        r = s3.run(w)
        return name, s3.stats(r)
    except Exception as e:  # noqa: BLE001
        return name, {"err": str(e)[:100]}


def main():
    items = []
    # 1) 动量回看 / 均线 / 跳过 / k
    for lb, ma_n, skip in product((126, 252), (100, 200), (0, 21)):
        for k in (1, 2):
            items.append((f"lb{lb}-ma{ma_n}-skip{skip}-k{k}", dict(ma_n=ma_n, lb=lb, skip=skip, k=k), .05, {"SGOV": .8, "GLDM": .2}))
    # 2) 目标波动 / 黄金比例 / 防御
    for t, gold in product((.04, .045, .05, .055, .06, .07), (.0, .2, .3)):
        items.append((f"t{t}-g{gold}", dict(), t, {"SGOV": 1 - gold, "GLDM": gold}))
    # 3) 频率
    for f in ("2W", "W"):
        for t in (.04, .05, .06):
            items.append((f"f{f}-t{t}", dict(freq=f), t, {"SGOV": .8, "GLDM": .2}))
    rows = []
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        for name, st in pool.imap_unordered(ev, items):
            rows.append({"策略": name, **st})
    df = pd.DataFrame(rows).sort_values("Calmar", ascending=False)
    df.to_json("reports/long4.json", orient="records", force_ascii=False)
    ok = df[df["回撤"].abs() <= 10]
    print("回撤<=10%:", len(ok))
    print(ok.round(2).head(25).to_string(index=False))
    print("\n全部按 Calmar 前 15：")
    print(df.head(15).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

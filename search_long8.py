"""长历史第八轮：xs-core（跨资产动量 + QQQ 底仓）加回撤刹车，尝试在 22 年回撤<=10% 下提高年化。

刹车机制（只用已发生数据）：
  - 用策略自身净值（信号日可知的近似：已实现收益累乘）计算当前回撤
  - 回撤超过阈值后把暴露乘以 mult，回升到 -阈值/2 以内恢复
  - 同时尝试：组合层波动目标更高 + 刹车；急跌刹车（QQQ 21 日跌幅超阈值）
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import product

import numpy as np
import pandas as pd

import search_long3 as s3
import search_long7 as s7

P = R = None


def _init():
    global P, R
    s7._init()
    P, R = s7.P, s7.R


def signal_with_guard(kw, vt, guard=None, crash=None):
    """先按 s7 生成目标权重（未考虑刹车），再用刹车调整风险仓暴露。"""
    sig = s7.xs_signal(**kw)
    w = s7.apply_vt(sig, **vt)  # 已包含目标波动缩放
    if not guard and not crash:
        return w
    defc = [c for c in w.columns if c in s3.DEF]
    risk = w.drop(columns=defc)
    defw = w[defc].copy()
    rs = risk.sum(axis=1)
    # 用目标权重在两次调仓之间的实际收益近似策略收益
    norm = risk.div(rs.replace(0, np.nan), axis=0).ffill().fillna(0.)
    nd = norm.reindex(P.index).ffill().fillna(0.).shift(1).fillna(0.)
    port = (nd * R.drop(columns=defc)).sum(axis=1)   # 风险仓满配收益
    if guard:
        # 以「目标波动组合」的近似净值跟踪回撤
        vol_d = (rs.reindex(P.index).ffill().shift(1).fillna(0.))
        approx = (port * vol_d)
        nav = (1 + approx).cumprod()
        dd = nav / nav.cummax() - 1
        # 信号日可见的回撤
        dd_s = dd.reindex(w.index).ffill()
        cut = dd_s < -guard["dd"]
        expo = np.where(cut, guard["mult"], 1.0)
        expo = pd.Series(expo, index=w.index)
        # 简单状态：回撤恢复一半后解除
        state, out = False, []
        for d in w.index:
            if dd_s.loc[d] < -guard["dd"]:
                state = True
            elif state and dd_s.loc[d] > -guard["dd"] * guard.get("recover", .5):
                state = False
            out.append(guard["mult"] if state else 1.0)
        expo = pd.Series(out, index=w.index)
        risk = risk.mul(expo, axis=0)
        w2 = pd.concat([risk, defw], axis=1)
        cash = (1 - w2.sum(axis=1)).clip(lower=0.)
        w2["SGOV"] = w2.get("SGOV", 0.) + cash * (1 - vt.get("gold", .2))
        w2["GLDM"] = w2.get("GLDM", 0.) + cash * vt.get("gold", .2)
        return w2
    return w


def ev(item):
    name, kw, vt, guard = item
    try:
        w = signal_with_guard(kw, vt, guard)
        return name, s3.stats(s3.run(w))
    except Exception as e:  # noqa: BLE001
        return name, {"err": str(e)[:100]}


def main():
    base = dict(univ=s7.UNIV, core="QQQ", core_w=.5)
    items = []
    for t, gdd, mult in product((.05, .06, .07, .08), (.05, .07), (.3, .5)):
        items.append((f"t{t}-dd{gdd}-m{mult}", base,
                      dict(target=t, vw=126, gold=.2), dict(dd=gdd, mult=mult)))
    for t, gdd in product((.05, .06, .07), (.06,)):
        for gold in (.2, .3):
            items.append((f"t{t}-dd{gdd}-g{gold}", base, dict(target=t, vw=126, gold=gold), dict(dd=gdd, mult=.4)))
    rows = []
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        for name, st in pool.imap_unordered(ev, items):
            rows.append({"策略": name, **st})
    df = pd.DataFrame(rows).sort_values("Calmar", ascending=False)
    df.to_json("reports/long8.json", orient="records", force_ascii=False)
    ok = df[df["回撤"].abs() <= 10]
    print("回撤<=10%:", len(ok))
    print(ok.round(2).head(20).to_string(index=False))
    print("\n全部前 10：")
    print(df.head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

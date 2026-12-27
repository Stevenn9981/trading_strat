"""防守策略挖掘：在 22 年长历史上寻找「回撤不超过现有防守（约 -5.2%）且收益/Calmar 更高」的防守策略。

现有防守 cash_core_band：80% SGOV + 10% GLDM + 10% QQQ，2pp 阈值，22 年年化 4.65%、回撤 -5.24%。
候选族：
  fixed      固定比例（现金/黄金/债券/纳指）
  trend      各风险资产按 200 日线开关，跌破则转 SGOV
  trend_vol  趋势开关 + 组合波动目标（风险仓自身波动）
  dd_guard   固定比例 + 组合回撤刹车
  xs_def     低波动版跨资产动量（只选 1 只低波资产）
"""
from __future__ import annotations

import multiprocessing as mp
from itertools import product

import numpy as np
import pandas as pd

import search_long3 as s3
from strategies.base import rebalance_dates

P = R = MA = DATES = None


def _init():
    global P, R, MA, DATES
    s3._init()
    P = s3.PANEL.adj_close
    R = P.pct_change(fill_method=None).fillna(0.)
    MA = {n: P.rolling(n, min_periods=n // 2).mean() for n in (100, 200)}
    DATES = rebalance_dates(P.index, "ME")


def spec_weights(spec):
    kind = spec["kind"]
    if kind == "fixed":
        w = {k: v for k, v in spec["mix"].items()}
        return {d: dict(w) for d in DATES}
    if kind == "trend":
        rows = {}
        for d in DATES:
            w = {"SGOV": spec["cash"]}
            for a, v in spec["risk"].items():
                on = P.loc[d, a] > MA[spec["ma"]].loc[d, a]
                if on:
                    w[a] = w.get(a, 0.) + v
                else:
                    w["SGOV"] = w.get("SGOV", 0.) + v
            rows[d] = w
        return rows
    if kind == "trend_vol":
        # 先构造趋势权重，再按风险仓自身 126 日波动缩放到目标波动
        base = spec_weights({**spec, "kind": "trend"})
        risk_cols = list(spec["risk"].keys())
        wdf = pd.DataFrame(base).T.reindex(index=DATES, columns=list(P.columns)).fillna(0.)
        risk = wdf[risk_cols]
        rs = risk.sum(axis=1)
        norm = risk.div(rs.replace(0, np.nan), axis=0).ffill().fillna(0.)
        nd = norm.reindex(P.index).ffill().fillna(0.).shift(1).fillna(0.)
        port = (nd * R[risk_cols]).sum(axis=1)
        v = port.rolling(126, min_periods=40).std() * np.sqrt(252)
        expo = (spec["target"] / v).clip(upper=1.).fillna(1.).reindex(DATES)
        out = risk.mul(expo, axis=0)
        cash = (1 - out.sum(axis=1)).clip(lower=0.)
        out["SGOV"] = out.get("SGOV", 0.) + cash * (1 - spec.get("gold_share", 0.))
        out["GLDM"] = out.get("GLDM", 0.) + cash * spec.get("gold_share", 0.)
        return {d: out.loc[d].to_dict() for d in DATES}
    raise ValueError(kind)


def run_spec(spec, band=.02, start='2005-01-03', **cost):
    from backtest import run_backtest
    from runner import default_params
    from strategies.base import SignalResult
    rows = spec_weights(spec)
    w = pd.DataFrame(rows).T.reindex(index=DATES, columns=list(P.columns)).fillna(0.)
    w.index.name = "date"
    p = {**default_params("cash_core_band"), "rebalance_freq": "ME", "rebalance_band": band,
         "start_date": start, **cost}
    return run_backtest(s3.PANEL, SignalResult(w, pd.DataFrame()), p, start=start)


def ev(item):
    name, spec, band = item
    try:
        r = run_spec(spec, band)
        m = r.metrics
        return name, round(m["cagr"] * 100, 2), round(m["max_drawdown"] * 100, 2), \
            round(m["sharpe"], 2), round(m["calmar"], 2), m["trade_count"]
    except Exception as e:  # noqa: BLE001
        return name, None, None, None, None, str(e)[:80]


def main():
    items = []
    # fixed mixes
    for eq, gold in product((.1, .15, .2, .25), (.1, .15, .2)):
        items.append((f"fixed-eq{eq}-g{gold}", {"kind": "fixed",
                                                "mix": {"SGOV": round(1 - eq - gold, 2), "GLDM": gold, "QQQ": eq}}, .02))
    # trend on QQQ only
    for eq, gold in product((.1, .15, .2, .25, .3, .4), (.1, .15, .2)):
        items.append((f"trend-eq{eq}-g{gold}", {"kind": "trend", "ma": 200,
                                                "cash": round(1 - eq - gold, 2),
                                                "risk": {"QQQ": eq, "GLDM": gold}}, .02))
    # trend on QQQ + gold + bond
    for eq, gold, bond in product((.15, .2, .3), (.1, .15), (.1, .2)):
        cash = round(1 - eq - gold - bond, 2)
        items.append((f"trend3-eq{eq}-g{gold}-b{bond}", {"kind": "trend", "ma": 200, "cash": cash,
                                                          "risk": {"QQQ": eq, "GLDM": gold, "IEF": bond}}, .02))
    # trend + vol target
    for eq, gold, target in product((.2, .3, .4), (.1, .15), (.04, .05, .06)):
        items.append((f"tvol-eq{eq}-g{gold}-t{target}", {"kind": "trend_vol", "ma": 200, "target": target,
                                                          "cash": 0, "gold_share": .5,
                                                          "risk": {"QQQ": eq, "GLDM": gold}}, .02))
    # higher band
    for eq, gold in product((.15, .2, .25), (.1, .15)):
        items.append((f"trend-b05-eq{eq}-g{gold}", {"kind": "trend", "ma": 200,
                                                     "cash": round(1 - eq - gold, 2),
                                                     "risk": {"QQQ": eq, "GLDM": gold}}, .05))
    rows = []
    with mp.get_context("fork").Pool(16, initializer=_init) as pool:
        for x in pool.imap_unordered(ev, items, chunksize=1):
            rows.append(dict(zip(["策略", "年化", "回撤", "Sharpe", "Calmar", "笔数"], x)))
    df = pd.DataFrame(rows).dropna(subset=["年化"]).sort_values("Calmar", ascending=False)
    df.to_json("reports/def2.json", orient="records", force_ascii=False)
    print("回撤>=-5.5%:")
    print(df[df["回撤"] >= -5.5].head(20).round(2).to_string(index=False))
    print("\nCalmar 前 15:")
    print(df.head(15).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

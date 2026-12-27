"""长历史（2005 起）全候选评估：把之前 2238 个候选放到 22 年数据上重跑，
记录全期/分年指标与日收益，供后续筛选与滚动验证使用。

    python search_long.py --workers 16
输出：reports/long_eval.parquet（每个候选一行指标）、reports/long_returns.parquet（日收益）
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

START = "2005-01-03"


def worker_init():
    global PANEL, MINER, RESEARCH
    import search_vol_replacement as s1
    import search_vol_v3 as v3
    from long_panel import long_panel
    PANEL = long_panel()
    MINER = v3.Miner(PANEL)
    RESEARCH = s1.Research(PANEL)


def evaluate_one(item):
    import search_vol_replacement as s1
    from backtest import run_backtest
    from runner import default_params
    from strategies.base import SignalResult
    src, c = item
    name = f"{src}:{c['name']}"
    try:
        if src == "v1":
            params = {**default_params("cash_core_band"), "benchmark": "QQQ",
                      "rebalance_freq": c["freq"], "rebalance_band": c["band"],
                      "start_date": START}
            r = run_backtest(PANEL, SignalResult(s1.signal_for(RESEARCH, c), pd.DataFrame()),
                             params, start=START)
        else:
            r = MINER.run(c, start=START)
    except Exception as exc:  # noqa: BLE001
        return name, None, None, str(exc)[:100]
    nav = r.twr_nav
    rr = nav.pct_change(fill_method=None).iloc[1:].fillna(0.)
    ys = rr.groupby(rr.index.year)
    yr = {}
    for y, g in ys:
        n = (1 + g).cumprod()
        yr[y] = (n.iloc[-1] - 1, (n / n.cummax() - 1).min())
    m = r.metrics
    row = {"策略": name, "年化": 100 * m["cagr"], "回撤": 100 * m["max_drawdown"],
           "Sharpe": m["sharpe"], "Calmar": m["calmar"], "笔数": m["trade_count"],
           "费用": m["transaction_cost_usd"],
           "最差年回撤": 100 * min(v[1] for v in yr.values()),
           "最差年收益": 100 * min(v[0] for v in yr.values()),
           "正收益年数": int(sum(v[0] > 0 for v in yr.values())),
           "年数": len(yr)}
    return name, row, rr.rename(name), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    import search_vol_replacement as s1
    import search_vol_v3 as v3
    pool = [("v1", c) for c in s1.configurations("all")]
    seen = set()
    for st in ("all", "all2"):
        for c in v3.stage_configs(st):
            if c["name"] not in seen:
                seen.add(c["name"])
                pool.append(("v3", c))
    t0 = time.time()
    rows, rets, fails = [], {}, 0
    import multiprocessing as mp
    with mp.get_context("fork").Pool(args.workers, initializer=worker_init) as p:
        for i, (name, row, rr, err) in enumerate(p.imap_unordered(evaluate_one, pool, chunksize=4)):
            if row is None:
                fails += 1
                print("失败", name, err, flush=True)
            else:
                rows.append(row)
                rets[name] = rr
            if i % 200 == 0:
                print(i, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).set_index("策略").sort_values("Calmar", ascending=False)
    df.to_parquet("reports/long_eval.parquet")
    pd.DataFrame(rets).to_parquet("reports/long_returns.parquet")
    print("完成", len(df), "失败", fails, f"{time.time() - t0:.0f}s")
    print(df.head(20).round(2).to_string())
    print("回撤<=10% 的候选数", (df["回撤"].abs() <= 10).sum())


if __name__ == "__main__":
    main()

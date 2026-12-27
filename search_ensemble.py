"""可执行的「控波族参数集成」：把多个控波变体的目标权重取平均，合成单一组合后用真实引擎回测。

成员只用训练期（<= TRAIN_END）筛选：v3 控波族、月度出信号（ME，便于合成同一调仓日）、
训练期 |回撤| <= 10%。随后报告：训练期 / 2026 测试 / 全期 / 费用加倍 / 起点后移 / 各年。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import search_vol_v3 as v3
import search_wf as wf
from backtest import run_backtest
from data.store import load_panel
from runner import default_params, evaluate
from strategies.base import SignalResult


def stats(r):
    m = r.metrics
    return dict(年化=100 * m["cagr"], 回撤=100 * m["max_drawdown"], Sharpe=m["sharpe"],
                Calmar=m["calmar"], 笔数=m["trade_count"], 费用=m["transaction_cost_usd"])


def members(train_end: str, freq: str = "ME", max_dd: float = 10.) -> list[str]:
    R = pd.read_parquet(wf.CACHE)
    R.index = pd.to_datetime(R.index)
    t = wf.train_table(R, train_end)
    q = t[(t["回撤"].abs() <= max_dd) & t.index.str.startswith("v3:")]
    cfgs = {c["name"]: c for st in ("all", "all2") for c in v3.stage_configs(st)}
    return [n[3:] for n in q.index if cfgs[n[3:]]["out_freq"] == freq]


def ensemble_signal(miner, names):
    cfgs = {c["name"]: c for st in ("all", "all2") for c in v3.stage_configs(st)}
    sigs = [miner.signal(cfgs[n]) for n in names]
    out = sum(s.fillna(0.) for s in sigs) / len(sigs)
    out.index.name = "date"
    return out


def run(panel, sig, band, start=None, end=None, **cost):
    start = start or str(panel.dates[0].date())
    params = {**default_params("cash_core_band"), "benchmark": "QQQ", "rebalance_freq": "ME",
              "rebalance_band": band, "start_date": start, **cost}
    return run_backtest(panel, SignalResult(sig, pd.DataFrame()), params, start=start, end=end)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-end", default="2025-12-31")
    ap.add_argument("--band", type=float, default=.10)
    args = ap.parse_args()
    panel = load_panel()
    miner = v3.Miner(panel)
    names = members(args.train_end)
    sig = ensemble_signal(miner, names)
    s0 = str(panel.dates[0].date())
    print(f"成员 {len(names)} 个（训练截至 {args.train_end}）")
    rows = {}
    for label, kw in (("训练期", dict(end=args.train_end)), ("2026测试", dict(start="2026-01-02")),
                      ("全期", {}), ("费用加倍", dict(fee_per_order=4., slippage=.002)),
                      ("起点后移1月", dict(start="2022-01-26"))):
        rows[f"集成 {label}"] = stats(run(panel, sig, args.band, **kw))
        p = {"start_date": kw.get("start", s0), "end_date": kw.get("end", "")}
        p.update({k: v for k, v in kw.items() if k in ("fee_per_order", "slippage")})
        rows[f"当前 {label}"] = stats(evaluate("vol_target_alpha", p, panel)[0])
    df = pd.DataFrame(rows).T.round(2)
    pd.set_option("display.width", 200)
    print(df.to_string())
    full = run(panel, sig, args.band)
    cur = evaluate("vol_target_alpha", {"start_date": s0}, panel)[0]
    yr = pd.DataFrame({"集成": wf.yearly(full.twr_nav.pct_change().dropna())["年化"],
                       "集成回撤": wf.yearly(full.twr_nav.pct_change().dropna())["回撤"],
                       "当前": wf.yearly(cur.twr_nav.pct_change().dropna())["年化"],
                       "当前回撤": wf.yearly(cur.twr_nav.pct_change().dropna())["回撤"]}).round(2)
    print(yr.to_string())
    last = sig.iloc[-1]
    print("最新目标权重：", last[last > .005].round(3).to_dict())
    Path("reports/ensemble.json").write_text(json.dumps(
        {"members": names, "table": df.reset_index().to_dict(orient="records"),
         "yearly": yr.reset_index().to_dict(orient="records")},
        ensure_ascii=False, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()

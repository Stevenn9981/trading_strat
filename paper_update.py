"""模拟盘命令行入口：拉取最新行情并推进模拟账户，或运行历史回放。

用法：
    python3 paper_update.py                      # 更新行情 + 推进模拟盘到最新数据日
    python3 paper_update.py --strategy adaptive_growth --freq ME --reset
    python3 paper_update.py --replay-from 2024-01-02   # 历史回放：从该日按策略做到今天
    python3 paper_update.py --replay-from 2024-01-02 --replay-to 2025-06-30
"""
from __future__ import annotations

import argparse
import json

import data_guard
from data import store, universe
from paper import engine, store as pstore
from strategies import ORDER


def main() -> int:
    ap = argparse.ArgumentParser(description="模拟交易盘更新 / 历史回放")
    ap.add_argument("--strategy", choices=ORDER, default=None, help="重置时使用的策略")
    ap.add_argument("--freq", choices=["2W", "ME"], default=None, help="重置时使用的调仓频率")
    ap.add_argument("--capital", type=float, default=None, help="重置时的初始资金")
    ap.add_argument("--mode", choices=["current_holdings", "cash"], default=None)
    ap.add_argument("--monthly-contribution", type=float, default=None,
                    help="重置时每月首个交易日的入金金额 (USD)")
    ap.add_argument("--start-date", default=None, help="重置时的模拟起始日 YYYY-MM-DD；默认最新行情日")
    ap.add_argument("--reset", action="store_true", help="清空并重建模拟盘")
    ap.add_argument("--replay-from", default=None, help="历史回放起始日 YYYY-MM-DD")
    ap.add_argument("--replay-to", default=None, help="历史回放截止日 YYYY-MM-DD；默认最新行情日")
    args = ap.parse_args()
    if args.replay_to and not args.replay_from:
        ap.error("--replay-to 需与 --replay-from 一起使用")

    conf = pstore.load_config()
    for key, val in (("strategy_key", args.strategy), ("rebalance_freq", args.freq),
                     ("initial_capital", args.capital), ("initial_mode", args.mode),
                     ("monthly_contribution", args.monthly_contribution)):
        if val is not None:
            conf[key] = val
    # 先确认行情可用，再改配置或清空账簿
    res, problems, _ = data_guard.update_and_check(universe.all_tickers())
    print(f"行情更新：成功 {res['ok']}/{res['symbols']}，失败 {len(res['failed'])}")
    if problems:
        print(f"数据检查未通过，模拟盘未改动：{problems}")
        return 2

    if any([args.strategy, args.freq, args.capital, args.mode,
            args.monthly_contribution is not None, args.start_date]):
        pstore.save_config(conf)
        args.reset = True
    if args.reset:
        pstore.clear()
        conf["start_date"] = args.start_date or ""

    panel = store.build_panel()
    print(f"面板：{len(panel.dates)} 个交易日 × {len(panel.tickers)} 标的，最新 {panel.last_date}")

    if args.replay_from:
        state, nav = engine.replay(conf, args.replay_from, end_date=args.replay_to, panel=panel)
        print(f"回放 {state['start_date']} ~ {state['last_date']}（{len(nav)-1} 个交易日）")
        print(json.dumps(engine.summary(state), ensure_ascii=False, indent=2, default=str))
        return 0

    out = engine.advance_to_latest(panel, conf)
    print(f"模拟盘{'新建' if out['created'] else '加载'}；推进 {out['advanced_days']} 个交易日")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

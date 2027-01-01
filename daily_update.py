"""每日收盘后更新行情、刷新 ETF 面板与回测结果（供自动任务调用）。

用法：
    python3 daily_update.py                  # 刷新全部 ETF 行情 + 面板 + 默认回测结果
    python3 daily_update.py --refresh-universe   # 兼容旧自动任务（静态 ETF 池，已忽略）
    python3 daily_update.py --extended-history  # 尽力用 Yahoo 补 2014 年起的更长历史
    python3 daily_update.py --report-only       # 仅用本地面板重算回测；不联网、不推进模拟盘
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import config as cfg
import data_guard
import timefmt
from backtest import current_holdings, run_backtest
from data import fetcher, store, universe
from runner import available_start, build_context, default_params
from strategies import ORDER, SPECS, run_strategy

log = logging.getLogger("daily_update")
REPORT_SCENARIOS = {"strategies": 0.0, "monthly_contribution_strategies": 1000.0}


def backtest_report(panel: store.Panel) -> dict:
    """从同一面板和目标信号生成全部历史回测，不抓取行情、不读写模拟盘。"""
    start = cfg.DEFAULT_BACKTEST_START or available_start(panel)
    report = {
        "generated_at": timefmt.utc_now_iso(),
        "panel_date": str(panel.last_date.date()),
        "default_start": start,
        "backtest_assumptions": {
            "scope": "仅为历史回测情景；不是模拟盘，也不会向模拟盘入金。",
            "monthly_contribution_usd": REPORT_SCENARIOS.copy(),
            "schedule": "回测起始月不追加，从次月起每月首个交易日收盘入金。",
            "strategy_execution": "新增资金先入现金，仅在原策略调仓成交日按规则交易。",
            "benchmark_execution": "基准获得相同入金，在入金日收盘按买入持有规则增持并计入成交成本。",
            "performance": "收益率、回撤等基于剔除外部入金的净值；账户期末资产包括入金。",
            "shares": "策略按未复权收盘价以整数股成交，分红记入现金；基准为碎股、分红再投。",
            "holdings": "holdings 是最新目标，按 holdings_reference_capital（初始本金，美元）折算，不是实际成交持仓。",
        },
        **{section: {} for section in REPORT_SCENARIOS},
    }
    uni = universe.full_universe()
    for key in ORDER:
        for freq in ("2W", "ME"):
            params = default_params(key) | {"rebalance_freq": freq, "start_date": start}
            signal = run_strategy(key, build_context(panel, params, uni))
            for section, amount in REPORT_SCENARIOS.items():
                res = run_backtest(panel, signal, params | {"monthly_contribution": amount}, start=start)
                reference = float(res.params["initial_capital"])
                holdings = current_holdings(res, panel, capital=reference)
                report[section][f"{key}|{freq}"] = {
                    "name": SPECS[key].name,
                    "rebalance": freq,
                    "params": res.params,
                    "metrics": res.metrics,
                    "holdings_reference_capital": reference,
                    "holdings": holdings.astype(object).where(holdings.notna(), None).to_dict(orient="records"),
                }
                log.info("%s %s 每月入金 $%.0f: CAGR %.2f%%, 最大回撤 %.2f%%, Sharpe %.2f",
                         SPECS[key].name, freq, amount, 100 * res.metrics["cagr"],
                         100 * res.metrics["max_drawdown"], res.metrics["sharpe"])
    return report


def write_report(report: dict) -> None:
    """仅在完整报告成功序列化和写入后替换旧报告。"""
    path = cfg.LATEST_REPORT
    temp = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            json.dump(report, temp, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        if path.exists():
            temp_path.chmod(path.stat().st_mode & 0o777)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def refresh_report_only() -> None:
    """刷新本地报告的回测部分；保留上次真实行情更新记录及模拟盘快照。"""
    if cfg.LATEST_REPORT.exists():
        report = json.loads(cfg.LATEST_REPORT.read_text(encoding="utf-8"))
    else:
        previous = fetcher.last_update()
        report = {"update": {k: v for k, v in previous.items() if k != "failed"},
                  "failed": previous.get("failed", [])}
    report["universe_size"] = len(cfg.ETF_POOL)
    report.update(backtest_report(store.load_panel()))
    write_report(report)


def main() -> int:
    ap = argparse.ArgumentParser(description="每日行情与回测结果更新")
    ap.add_argument("--refresh-universe", action="store_true",
                    help="兼容旧自动任务的参数（ETF 池为静态配置，已忽略）")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--extended-history", action="store_true", help="尽力用 Yahoo 补更长历史")
    mode.add_argument("--report-only", action="store_true", help="只基于本地行情重算报告，不联网、不推进模拟盘")
    args = ap.parse_args()
    logging.Formatter.converter = lambda *_: datetime.now(timefmt.BEIJING).timetuple()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(cfg.LOG_FILE, encoding="utf-8")],
    )
    started = datetime.now()
    if args.report_only:
        refresh_report_only()
        log.info("离线报告已写入 %s；用时 %s", cfg.LATEST_REPORT, datetime.now() - started)
        return 0

    log.info("=== 每日更新开始 ===")
    try:
        uni = universe.full_universe(refresh=args.refresh_universe)
        tickers = uni["ticker"].tolist()
        log.info("ETF 股票池: %d 只", len(tickers))
    except Exception as exc:  # noqa: BLE001
        log.error("股票池加载失败: %s", exc)
        return 1

    def progress(i, total, sym, status):
        if i % 20 == 0 or i == total:
            log.info("行情更新 %d/%d (%s: %s)", i, total, sym, status)

    result, problems, expected = data_guard.update_and_check(tickers, callback=progress)
    log.info("行情完成: 成功 %d, 失败 %d, 源分布 %s",
             result["ok"], len(result["failed"]), result["sources"])
    if result["failed"]:
        log.warning("失败标的: %s", [f["ticker"] for f in result["failed"]])

    if problems:
        log.error("数据检查未通过（应到 %s），不更新面板、目标与模拟盘: %s", expected.date(), problems)
        return 2

    if args.extended_history:
        ext = fetcher.extend_history(tickers, callback=progress)
        log.info("补长历史: 成功 %d, 失败 %d", ext["ok"], ext["failed"])
        result["extended_history"] = ext

    panel = store.build_panel()
    log.info("面板: %d 个交易日 × %d 标的，最新 %s",
             len(panel.dates), len(panel.tickers), panel.last_date)

    report = {
        "universe_size": len(tickers),
        "update": {k: v for k, v in result.items() if k != "failed"},
        "failed": result["failed"],
        **backtest_report(panel),
    }

    # 行情就绪后顺带推进模拟交易盘（与真实盘共用同一套策略信号）
    try:
        from paper import engine as paper_engine
        out = paper_engine.advance_to_latest(panel)
        s = out.get("summary", {})
        report["paper"] = out
        log.info("模拟盘推进 %d 天至 %s：净值 %.2f，累计 %.2f%%，相对 QQQ %+.2fpp",
                 out["advanced_days"], out["last_date"], s.get("nav", 0),
                 100 * s.get("total_return", 0), 100 * s.get("excess_vs_qqq", 0))
    except Exception as exc:  # noqa: BLE001
        log.warning("模拟盘推进失败（不影响行情与回测）: %s", exc)

    write_report(report)
    log.info("报告已写入 %s；用时 %s", cfg.LATEST_REPORT, datetime.now() - started)
    return 0 if result["ok"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

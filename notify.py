"""GitHub Issue 通知：月末调仓提醒与数据异常告警（由每日 Actions 调用）。

用法：
    python notify.py reminder [--dry-run]   # 月末信号确认后提醒一次，重复运行不会重复建
    python notify.py alert [--dry-run]      # 任务失败或数据被拦截时告警
    python notify.py resolve                # 恢复正常后关闭告警
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

import data_guard
import market_calendar
import timefmt
from strategies import ORDER, SPECS

REMIND, ALERT = "调仓提醒", "数据告警"


def _api(method: str, path: str, **kw):
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    r = requests.request(
        method, f"{base}/repos/{os.environ['GITHUB_REPOSITORY']}{path}",
        headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                 "Accept": "application/vnd.github+json"}, timeout=30, **kw)
    r.raise_for_status()
    return r.json()


def _issues(label: str, state: str) -> List[Dict]:
    return _api("GET", "/issues", params={"labels": label, "state": state, "per_page": 100})


def _create(title: str, body: str, label: str, state: str, dry: bool) -> None:
    """同名 Issue 已存在则跳过；指派并 @ 仓库所有者以触发 GitHub 通知。"""
    if dry:
        print(f"[{label}] {title}\n\n{body}")
        return
    if any(i["title"] == title for i in _issues(label, state)):
        print(f"已存在，跳过：{title}")
        return
    owner = os.environ["GITHUB_REPOSITORY"].split("/")[0]
    issue = _api("POST", "/issues", json={"title": title, "body": f"@{owner}\n\n{body}",
                                          "labels": [label], "assignees": [owner]})
    print("已创建", issue["html_url"])


def close_time_beijing(day: pd.Timestamp) -> str:
    """美股常规收盘 16:00 对应的北京时间（自动处理夏令时）。"""
    close = datetime(day.year, day.month, day.day, 16, tzinfo=market_calendar.NEW_YORK)
    return close.astimezone(timefmt.BEIJING).strftime("%Y-%m-%d %H:%M")


def _table(now: pd.Series, prev: pd.Series) -> List[str]:
    rows = sorted((t for t in now.index if max(now[t], prev[t]) > 1e-4), key=lambda t: -now[t])
    return ["| 代码 | 本月目标 | 上月目标 | 变化 |", "| --- | ---: | ---: | ---: |"] + [
        f"| {t} | {100 * now[t]:.2f}% | {100 * prev[t]:.2f}% | {100 * (now[t] - prev[t]):+.2f}pp |"
        for t in rows]


def reminder(panel, evaluate) -> Optional[Tuple[str, str]]:
    """最新行情日是月末信号日或其下一交易日时，返回 (标题, 正文)；否则返回 None。"""
    last = pd.Timestamp(panel.dates[-1])
    signal = market_calendar.last_month_end_session(last)
    trade = market_calendar.next_session(signal)
    if last not in (signal, trade):
        return None
    lines = []
    if last == trade:
        lines += ["> **注意：本提醒发出时成交日已经收盘**，请自行决定是否补做。", ""]
    lines += [f"- **信号日**：{signal.date()} 收盘，已确认",
              f"- **成交日**：{trade.date()} 美股收盘，即北京时间 **{close_time_beijing(trade)}**",
              "- 请尽量贴近收盘成交。两套策略选一套跟，不要相加。", ""]
    for key in ORDER:
        w = evaluate(key, overrides={"rebalance_freq": "ME"}, panel=panel)[1].weights.loc[:signal]
        if w.index[-1] != signal:
            raise RuntimeError(f"{key} 没有 {signal.date()} 的信号")
        band = 100 * float(SPECS[key].defaults["rebalance_band"])
        lines += [f"### {SPECS[key].badge}：{SPECS[key].name}", "", *_table(w.iloc[-1], w.iloc[-2]), "",
                  f"如果没有标的需要新买或清仓，且现有持仓与目标的偏差都在 {band:g}pp 以内，可以不动。", ""]
    lines += ["---", "目标由历史规则算出，不保证收益；具体买卖股数见网页「回测·当期选股 → 建议调仓方案」。",
              "处理完后关闭本 Issue 即可。"]
    return f"{REMIND} {signal.date()}：{trade.date()} 收盘成交", "\n".join(lines)


def alert() -> Tuple[str, str]:
    url = "{}/{}/actions/runs/{}".format(*(os.environ.get(k, "") for k in (
        "GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")))
    tail = (f"\n\n- 处理：在 Actions 页对「每日行情与日报更新」点 Run workflow 重跑；恢复后本告警自动关闭。"
            f"\n- 运行日志：{url}")
    if data_guard.ALERT_JSON.exists():
        d = json.loads(data_guard.ALERT_JSON.read_text(encoding="utf-8"))
        table = "\n".join(f"| {t} | {p.replace('|', '/')} |" for t, p in d["problems"].items())
        stale = all(p.startswith("行情只到") for p in d["problems"].values())
        hint = ("\n\n所有标的都没有当日行情，可能是数据源延迟或美股临时休市。"
                if stale and len(d["problems"]) == len(data_guard.required_tickers()) else "")
        return (f"{ALERT} {d['expected']}：行情异常，未发布新目标",
                f"网站保留上一次的数据和目标，**请勿据此调仓**。\n\n"
                f"| 代码 | 问题 |\n| --- | --- |\n{table}{hint}{tail}")
    day = market_calendar.latest_closed_session().date()
    return (f"{ALERT} {day}：自动更新失败",
            "每日任务有步骤失败，网站数据可能没有更新，调仓前请先核对行情日期。" + tail)


def main() -> int:
    ap = argparse.ArgumentParser(description="GitHub Issue 通知")
    ap.add_argument("action", choices=["reminder", "alert", "resolve"])
    ap.add_argument("--dry-run", action="store_true", help="只打印内容，不创建 Issue")
    args = ap.parse_args()
    if args.action == "reminder":
        from data import store
        from runner import evaluate
        out = reminder(store.load_panel(), evaluate)
        if out is None:
            print("不是月末信号日，无需提醒")
        else:
            _create(*out, REMIND, "all", args.dry_run)
    elif args.action == "alert":
        _create(*alert(), ALERT, "open", args.dry_run)
    else:
        for i in _issues(ALERT, "open"):
            _api("POST", f"/issues/{i['number']}/comments", json={"body": "自动更新已恢复正常。"})
            _api("PATCH", f"/issues/{i['number']}", json={"state": "closed"})
            print("已关闭", i["title"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

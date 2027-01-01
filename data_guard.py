"""数据拦截：策略要用的 ETF 缺数据、日期不新或价格异常时，不发布新目标。"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import config as cfg
import market_calendar
from data import fetcher
from strategies import adaptive_growth, vol_target_alpha

log = logging.getLogger(__name__)

ALERT_JSON = cfg.REPORT_DIR / "data_alert.json"
MIN_HISTORY = 253        # 策略最长要看 252 个交易日
MAX_DAILY_MOVE = 0.30    # 最新一天涨跌超过该值视为可疑（近五年候选 ETF 最大约 19%）
RETRY_WAITS = (60, 240)  # 秒；最后一次重试改用备用源


def required_tickers() -> List[str]:
    """两套策略会用到的标的，加上模拟盘当前持仓；其余标的失败只提示、不拦截。"""
    need = {"SPY"}
    for mod in (adaptive_growth, vol_target_alpha):
        d = mod.DEFAULTS
        need |= {*mod.RISK, *mod.TECH, d["core_asset"], d["market_asset"],
                 d["defensive_asset"], "GLDM"}
    try:
        state = json.loads((cfg.ROOT / "paper" / "state.json").read_text(encoding="utf-8"))
        need |= set(state["shares"])
    except (OSError, ValueError, KeyError):
        pass
    return sorted(need)


def check(expected: pd.Timestamp, tickers: Optional[Sequence[str]] = None,
          read: Callable = fetcher.read_local) -> Dict[str, str]:
    """返回 {代码: 问题}；空字典表示可以发布。"""
    frames = {t: read(t) for t in (tickers or required_tickers())}
    days = market_calendar.sessions(expected - pd.Timedelta(days=380), expected)
    ref = frames.get("QQQ")
    if ref is not None:  # 以 QQQ 实际日线为准，避免历史上的临时休市被当成缺口
        days = days.intersection(ref.index).union(days[-1:])
    problems = {}
    for t, df in frames.items():
        if df is None or not len(df):
            problems[t] = "没有行情"
            continue
        valid = (np.isfinite(df["adj_close"]) & (df["adj_close"] > 0)
                 & np.isfinite(df["close"]) & (df["close"] > 0))
        px = df.loc[valid, "adj_close"]
        if not len(px) or px.index[-1] < expected:
            last = px.index[-1].date() if len(px) else "无"
            problems[t] = f"行情只到 {last}，应到 {expected.date()}"
            continue
        if px.index[-1] > expected:
            problems[t] = f"含未收盘日线 {px.index[-1].date()}"
            continue
        if len(px) < MIN_HISTORY:
            problems[t] = f"历史只有 {len(px)} 天，至少需要 {MIN_HISTORY} 天"
            continue
        gap = days[-252:].difference(px.index)
        if len(gap):
            problems[t] = f"近一年缺 {len(gap)} 个交易日，最近是 {gap[-1].date()}"
            continue
        move = px.iloc[-1] / px.iloc[-2] - 1
        if abs(move) > MAX_DAILY_MOVE:
            problems[t] = f"最新一天变动 {100 * move:+.1f}%，疑似错价或拆分未复权"
    return problems


def update_and_check(tickers: List[str], callback=None,
                     waits: Sequence[int] = RETRY_WAITS) -> tuple:
    """抓取行情并检查，有问题的必需标的自动重试。返回 (抓取结果, 问题, 应有交易日)。"""
    expected = market_calendar.latest_closed_session()
    end = str(expected.date())
    required = set(required_tickers())
    result = fetcher.update_prices(tickers, end=end, callback=callback)

    def current_problems() -> Dict[str, str]:
        out = check(expected)
        for f in result["failed"]:
            if f["ticker"] in required:
                out.setdefault(f["ticker"], "抓取失败：" + f["reason"][:120])
        return out

    problems = current_problems()
    for i, wait in enumerate(waits):
        if not problems:
            break
        log.warning("数据检查未通过，%d 秒后重试: %s", wait, problems)
        time.sleep(wait)
        again = fetcher.update_prices(sorted(problems), end=end,
                                      source="yahoo" if i == len(waits) - 1 else "auto")
        result["failed"] = ([f for f in result["failed"] if f["ticker"] not in problems]
                            + again["failed"])
        result["ok"] = result["symbols"] - len(result["failed"])
        result["finished"] = again["finished"]
        problems = current_problems()

    cfg.LAST_UPDATE_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    if problems:
        ALERT_JSON.write_text(json.dumps({"expected": end, "problems": problems},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        ALERT_JSON.unlink(missing_ok=True)
    return result, problems, expected

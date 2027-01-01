"""美股交易日历：页面预计日期、数据拦截与调仓提醒共用同一口径。

按规则推算，不含国葬等临时休市；遇到临时休市时数据拦截会误报一次，以实际行情为准。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday,
                                    USFederalHolidayCalendar, sunday_to_monday)

NEW_YORK = ZoneInfo("America/New_York")
CLOSE_BUFFER = pd.Timedelta(hours=16, minutes=30)  # 收盘后留 30 分钟，避免把盘中价当收盘价


class MarketCalendar(AbstractHolidayCalendar):
    """联邦假日剔除美股照常开市的两天，补 Good Friday；元旦逢周六时美股不提前到周五补休。"""
    rules = [r for r in USFederalHolidayCalendar.rules
             if r.name not in ("New Year's Day", "Columbus Day", "Veterans Day")] + [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday), GoodFriday]


def sessions(start, end) -> pd.DatetimeIndex:
    """[start, end] 内的预计交易日。"""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    return pd.DatetimeIndex(pd.bdate_range(start, end).difference(
        MarketCalendar().holidays(start=start, end=end)))


def latest_closed_session(now: Optional[datetime] = None) -> pd.Timestamp:
    """截至 now 已收盘的最近一个交易日。"""
    local = (now or datetime.now(timezone.utc)).astimezone(NEW_YORK)
    today = pd.Timestamp(local.date())
    days = sessions(today - pd.Timedelta(days=14), today)
    since_midnight = pd.Timedelta(hours=local.hour, minutes=local.minute)
    return days[-2] if days[-1] == today and since_midnight < CLOSE_BUFFER else days[-1]


def next_session(day) -> pd.Timestamp:
    day = pd.Timestamp(day)
    return sessions(day + pd.Timedelta(days=1), day + pd.Timedelta(days=14))[0]


def last_month_end_session(day) -> pd.Timestamp:
    """不晚于 day 的最近一个「当月最后交易日」。"""
    day = pd.Timestamp(day).normalize()
    days = sessions(day - pd.Timedelta(days=45), day + pd.Timedelta(days=14))
    ends = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    return ends[ends <= day].iloc[-1]

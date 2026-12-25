"""统一时间口径：落盘用带时区的 UTC ISO 8601，展示用北京时间 (UTC+8)。

历史数据里的无时区字符串由本机（Asia/Shanghai）写入，按北京时间解释，避免重复偏移。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

BEIJING = timezone(timedelta(hours=8), "Asia/Shanghai")


def utc_now_iso() -> str:
    """写入 JSON 的时间戳：UTC、带 +00:00 偏移。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def beijing(value: str | datetime | None, label: bool = True) -> str:
    """转成 'YYYY-MM-DD HH:MM:SS 北京时间'；无时区字符串视为北京时间。"""
    if value is None or value == "":
        return "—"
    text = value.isoformat() if isinstance(value, datetime) else str(value)
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:19].replace("T", " ")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BEIJING)
    else:
        dt = dt.astimezone(BEIJING)
    return dt.strftime("%Y-%m-%d %H:%M:%S") + (" 北京时间" if label else "")

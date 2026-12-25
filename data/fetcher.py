"""行情抓取：StockAnalysis 主源 + Yahoo chart 备用源，本地缓存与增量更新。

- 主源 StockAnalysis：免费无 key、稳定、提供近 5 年日线（含复权收盘价）。
- 备用源 Yahoo chart v8：可提供更长历史，但共享出口 IP 常被 429 限流，
  因此只在主源失败或手动执行 --extended-history 时尽力补充，失败不阻塞。
- 每个标的一个 parquet 文件；每日更新会把新数据与本地缓存按日期合并，
  保留已有的更早历史（例如曾用 Yahoo 补齐的 10 年数据）。
"""
from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import pandas as pd
import requests

import config as cfg

logger = logging.getLogger(__name__)
_SESSION: Optional[requests.Session] = None
FIELDS = ["open", "high", "low", "close", "adj_close", "volume"]
# 主源 / Yahoo 各自的自适应节流
_THROTTLE = cfg.SLEEP_BETWEEN_REQUESTS
_YAHOO_THROTTLE = cfg.YAHOO_SLEEP


def throttle(source: str = "stockanalysis") -> float:
    return _YAHOO_THROTTLE if source == "yahoo" else _THROTTLE


def _ease(source: str) -> None:
    global _THROTTLE, _YAHOO_THROTTLE
    if source == "yahoo":
        _YAHOO_THROTTLE = max(cfg.YAHOO_SLEEP, _YAHOO_THROTTLE * 0.95)
    else:
        _THROTTLE = max(cfg.SLEEP_BETWEEN_REQUESTS, _THROTTLE * 0.95)


def _backoff(source: str) -> None:
    global _THROTTLE, _YAHOO_THROTTLE
    if source == "yahoo":
        _YAHOO_THROTTLE = min(cfg.MAX_THROTTLE, max(_YAHOO_THROTTLE * 1.6, 1.5))
    else:
        _THROTTLE = min(cfg.MAX_THROTTLE, max(_THROTTLE * 1.6, 1.0))


def _session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        s = requests.Session()
        s.headers.update({"User-Agent": cfg.REQUEST_UA, "Accept": "application/json"})
        _SESSION = s
    return _SESSION


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["close"].notna() & (df["close"] > 0)]
    return df[FIELDS].astype(float)


def _to_epoch(ts: str | pd.Timestamp) -> int:
    return int(pd.Timestamp(ts).tz_localize("UTC").timestamp())


# ---------------------------------------------------------------- 主源
def fetch_stockanalysis(symbol: str, rng: str = cfg.PRIMARY_RANGE) -> pd.DataFrame:
    """StockAnalysis 日线：股票 /s/、ETF /e/；字段 a 为复权收盘价。"""
    kind = "e" if symbol in cfg.ETF_POOL else "s"
    url = (f"{cfg.STOCKANALYSIS_API}/{kind}/{quote(symbol)}/history"
           f"?range={rng}&period=Daily")
    last_err: Optional[Exception] = None
    for attempt in range(cfg.MAX_RETRIES):
        try:
            resp = _session().get(url, timeout=cfg.REQUEST_TIMEOUT)
            if resp.status_code in (429, 503):
                _backoff("stockanalysis")
                raise RuntimeError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("data")
            if isinstance(data, dict):
                data = data.get("data")
            if not isinstance(data, list) or not data:
                raise RuntimeError("接口未返回历史数据")
            df = pd.DataFrame(data)
            needed = {"t", "o", "h", "l", "c", "v", "a"}
            if not needed.issubset(df.columns):
                raise RuntimeError(f"接口字段缺失: {list(df.columns)}")
            df.index = pd.to_datetime(df["t"])
            out = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close",
                                     "v": "volume", "a": "adj_close"})
            out = _clean(out)
            if len(out) < 20:
                raise RuntimeError(f"历史数据过短 ({len(out)} 行)")
            _ease("stockanalysis")
            return out
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            logger.debug("[stockanalysis] %s 第 %d 次失败: %s", symbol, attempt + 1, exc)
            time.sleep(min(0.6 * (attempt + 1), 2.5))
    raise RuntimeError(f"{symbol} StockAnalysis 抓取失败: {last_err}")


# ---------------------------------------------------------------- 备用源
def fetch_chart(symbol: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """Yahoo chart v8 日线；adj_close 为分红/拆股复权收盘价。"""
    period1 = _to_epoch(start)
    period2 = _to_epoch(end) if end else int(time.time())
    period2 += 86400  # period2 为开区间，+1 天保证含当天
    qs = (f"period1={period1}&period2={period2}&interval=1d"
          "&events=div%2Csplits&includeAdjustedClose=true")
    last_err: Optional[Exception] = None

    start_host = random.randrange(len(cfg.YAHOO_HOSTS))
    for attempt in range(cfg.MAX_RETRIES):
        host = cfg.YAHOO_HOSTS[(start_host + attempt) % len(cfg.YAHOO_HOSTS)]
        url = f"https://{host}/v8/finance/chart/{quote(symbol)}?{qs}"
        try:
            resp = _session().get(url, timeout=cfg.REQUEST_TIMEOUT)
            if resp.status_code == 429:
                _backoff("yahoo")
                raise RuntimeError("429 Too Many Requests")
            resp.raise_for_status()
            result = (resp.json().get("chart") or {}).get("result") or []
            if not result:
                raise RuntimeError("empty result")
            res = result[0]
            timestamps = res.get("timestamp") or []
            if not timestamps:
                raise RuntimeError("empty timestamps")
            q = ((res.get("indicators") or {}).get("quote") or [{}])[0] or {}
            adj = ((res.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose")
            dates = pd.to_datetime(timestamps, unit="s", utc=True).normalize().tz_localize(None)
            df = pd.DataFrame({
                "open": q.get("open"), "high": q.get("high"), "low": q.get("low"),
                "close": q.get("close"), "volume": q.get("volume"),
            }, index=dates)
            df["adj_close"] = adj if adj is not None else df["close"]
            _ease("yahoo")
            return _clean(df)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            logger.debug("[yahoo] %s 第 %d 次失败: %s", symbol, attempt + 1, exc)
            time.sleep(min(0.5 * (attempt + 1), 2.0))
    raise RuntimeError(f"{symbol} Yahoo 抓取失败: {last_err}")


def fetch_history(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    source: str = "auto",
) -> Tuple[pd.DataFrame, str]:
    """返回 (行情, 实际使用的源)。auto = 主源优先、Yahoo 兜底。"""
    errors = []
    sources = ["stockanalysis", "yahoo"] if source == "auto" else [source]
    for src in sources:
        try:
            if src == "stockanalysis":
                df = fetch_stockanalysis(symbol)
            else:
                df = fetch_chart(symbol, start or cfg.DATA_START, end)
            if start:
                df = df[df.index >= pd.Timestamp(start)]
            if end:
                df = df[df.index <= pd.Timestamp(end)]
            if len(df):
                return df, src
            errors.append(f"{src}: 区间内无数据")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{src}: {exc}")
    raise RuntimeError("; ".join(errors)[:400])


# ---------------------------------------------------------------- 本地缓存
def price_path(symbol: str):
    return cfg.PRICE_DIR / f"{symbol.replace('/', '_')}.parquet"


def read_local(symbol: str) -> Optional[pd.DataFrame]:
    path = price_path(symbol)
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        return df if len(df) else None
    except Exception:  # noqa: BLE001
        return None


def merge_local(old: Optional[pd.DataFrame], fresh: pd.DataFrame) -> pd.DataFrame:
    """新数据覆盖重叠区间，旧数据中更早的历史保留。"""
    if old is None or len(old) == 0:
        return fresh[FIELDS].copy()
    earlier = old[old.index < fresh.index.min()]
    merged = pd.concat([earlier, fresh]).sort_index()
    return merged[~merged.index.duplicated(keep="last")][FIELDS]


def update_prices(
    tickers: List[str],
    end: Optional[str] = None,
    source: str = cfg.PRIMARY_SOURCE,
    callback: Optional[Callable[[int, int, str, str], None]] = None,
) -> Dict:
    """批量刷新行情并合并进本地缓存。callback(done, total, symbol, status)。"""
    done = {"ok": 0, "failed": [], "new": 0, "sources": {},
            "started": datetime.now().isoformat()}
    total = len(tickers)
    for i, sym in enumerate(tickers, 1):
        old = read_local(sym)
        used = source
        try:
            fresh, used = fetch_history(sym, end=end, source=source)
            merged = merge_local(old, fresh)
            merged.to_parquet(price_path(sym))
            done["ok"] += 1
            done["sources"][used] = done["sources"].get(used, 0) + 1
            if old is None:
                done["new"] += 1
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            done["failed"].append({"ticker": sym, "reason": str(exc)[:200]})
            status = "failed"
            logger.warning("更新 %s 失败: %s", sym, exc)
        if callback:
            callback(i, total, sym, status)
        time.sleep(throttle(used))

    done["finished"] = datetime.now().isoformat()
    done["symbols"] = total
    cfg.LAST_UPDATE_JSON.write_text(json.dumps(done, ensure_ascii=False, indent=2))
    return done


def extend_history(
    tickers: List[str],
    start: str = cfg.DATA_START,
    callback: Optional[Callable[[int, int, str, str], None]] = None,
) -> Dict:
    """尽力用 Yahoo 补更早的历史（易限流，失败不影响现有缓存）。"""
    out = {"ok": 0, "failed": 0, "started": datetime.now().isoformat()}
    for i, sym in enumerate(tickers, 1):
        try:
            fresh = fetch_chart(sym, start)
            local = read_local(sym)
            # 主源数据在重叠区更可靠，Yahoo 只补本地没有的更早段
            if local is not None and len(local):
                earlier = fresh[fresh.index < local.index.min()]
                merged = pd.concat([earlier, local]).sort_index() if len(earlier) else local
            else:
                merged = fresh
            merged.to_parquet(price_path(sym))
            out["ok"] += 1
            status = "ok"
        except Exception as exc:  # noqa: BLE001
            out["failed"] += 1
            status = "failed"
            logger.debug("补长历史 %s 失败: %s", sym, exc)
        if callback:
            callback(i, len(tickers), sym, status)
        time.sleep(throttle("yahoo"))
    out["finished"] = datetime.now().isoformat()
    return out


def last_update() -> Dict:
    if cfg.LAST_UPDATE_JSON.exists():
        try:
            return json.loads(cfg.LAST_UPDATE_JSON.read_text())
        except Exception:  # noqa: BLE001
            pass
    return {}

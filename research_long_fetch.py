"""研究用：从 Yahoo 抓取尽可能长的日线历史，存到 data_cache/long/（不影响正式缓存与面板）。

本地常被 Yahoo 限流，推荐用 GitHub Actions「回补长历史」工作流运行并把结果提交入库。
    python research_long_fetch.py                # 全部面板标的
    python research_long_fetch.py QQQ SPY        # 指定标的
    LONG_FETCH_DELAY=2 python research_long_fetch.py --force
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd

try:  # 浏览器 TLS 指纹，普通 requests 易被 Yahoo 429
    from curl_cffi import requests

    _KW = {"impersonate": "chrome"}
except ImportError:  # pragma: no cover
    import requests

    _KW = {}

OUT = Path("data_cache/long")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
HOSTS = ("query2.finance.yahoo.com",)
START = 946684800  # 2000-01-01
DELAY = float(os.environ.get("LONG_FETCH_DELAY", "3"))


def fetch(sym: str) -> pd.DataFrame:
    qs = (f"period1={START}&period2={int(time.time()) + 86400}"
          "&interval=1d&events=div%2Csplits&includeAdjustedClose=true")
    status = None
    for i in range(8):
        url = f"https://{HOSTS[i % len(HOSTS)]}/v8/finance/chart/{sym}?{qs}"
        try:
            r = requests.get(url, headers={} if _KW else {"User-Agent": UA}, timeout=30, **_KW)
            status = r.status_code
            if status == 200:
                res = r.json()["chart"]["result"][0]
                q = res["indicators"]["quote"][0]
                adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose") or q["close"]
                idx = pd.to_datetime(res["timestamp"], unit="s", utc=True) \
                    .tz_convert("America/New_York").normalize().tz_localize(None)
                df = pd.DataFrame({"close": q["close"], "volume": q["volume"], "adj_close": adj}, index=idx)
                df.index.name = "date"
                df = df[~df.index.duplicated(keep="last")].dropna(subset=["close", "adj_close"])
                if len(df) < 100:
                    raise RuntimeError(f"行数过少 {len(df)}")
                return df.astype(float)
        except Exception as exc:  # noqa: BLE001
            status = str(exc)[:80]
        time.sleep(min(10 * (i + 1), 60))
    raise RuntimeError(f"{sym} 失败: {status}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    if args:
        syms = args
    else:
        from data.store import load_panel
        syms = load_panel().tickers
    ok, failed = 0, []
    for s in syms:
        p = OUT / f"{s}.parquet"
        if p.exists() and not force:
            ok += 1
            continue
        try:
            df = fetch(s)
            df.to_parquet(p)
            ok += 1
            print(s, len(df), df.index[0].date(), "~", df.index[-1].date(), flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append(s)
            print(s, "失败", e, flush=True)
        time.sleep(DELAY)
    print(f"完成 {ok}/{len(syms)}，失败 {failed}")
    if ok == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

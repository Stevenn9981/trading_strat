"""研究用长历史面板（2004 起）：仅供挖掘，不改正式缓存。

优先用标的自身的长历史；仅在其上市前用老 ETF 补齐：
  SGOV（2020-06 上市）→ SHV，SHV 之前（2007 前）→ SHY
  GLDM（2018-06 上市）→ GLD
替代品按接缝日价格比例缩放，保证拼接处收益连续（GLDM 曾 4:1 拆股，复权价水平不同）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.store import Panel

LONG = Path("data_cache/long")
SUBS = {"SGOV": ("SHV", "SHY"), "GLDM": ("GLD",)}


def _load(sym: str) -> pd.DataFrame:
    p = LONG / f"{sym}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["adj_close", "close", "volume"])


def _series(sym: str, cal: pd.DatetimeIndex) -> pd.DataFrame:
    own = _load(sym).reindex(cal)
    out = own.copy()
    for sub in SUBS.get(sym, ()):
        alt = _load(sub).reindex(cal)
        if own["adj_close"].notna().any():
            start = own["adj_close"].first_valid_index()
            mask = cal < start
            a = alt["adj_close"].ffill()
            scale = own.loc[start, "adj_close"] / a.loc[start] if pd.notna(a.loc[start]) else np.nan
            for c in ("adj_close", "close"):
                out.loc[mask, c] = alt.loc[mask, c] * scale
            out.loc[mask, "volume"] = alt.loc[mask, "volume"]
        else:
            out = out.combine_first(alt)
    return out


def long_panel(start: str = "2004-01-02") -> Panel:
    files = {p.stem: p for p in LONG.glob("*.parquet")}
    cal = pd.read_parquet(files["QQQ"]).index
    cal = cal[cal >= pd.Timestamp(start)]
    adj, close, vol = {}, {}, {}
    syms = sorted(set(files) | set(SUBS))
    for sym in syms:
        df = _series(sym, cal)
        adj[sym], close[sym], vol[sym] = df["adj_close"], df["close"], df["volume"]
    return Panel(pd.DataFrame(adj, index=cal), pd.DataFrame(close, index=cal),
                 pd.DataFrame(vol, index=cal))

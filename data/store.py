"""行情面板：把单标的缓存拼成对齐的价格矩阵并缓存为 parquet。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

import config as cfg
from . import fetcher

ADJ = cfg.CACHE_DIR / "panel_adj_close.parquet"
CLOSE = cfg.CACHE_DIR / "panel_close.parquet"
VOLUME = cfg.CACHE_DIR / "panel_volume.parquet"


@dataclass
class Panel:
    adj_close: pd.DataFrame   # 复权收盘价（回测用）
    close: pd.DataFrame       # 未复权收盘价（展示用）
    volume: pd.DataFrame

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.adj_close.index

    @property
    def tickers(self) -> List[str]:
        return list(self.adj_close.columns)

    @property
    def last_date(self) -> Optional[pd.Timestamp]:
        return self.dates.max() if len(self.dates) else None

    def returns(self) -> pd.DataFrame:
        return self.adj_close.pct_change().fillna(0.0)


def _calendar(frames: dict, tickers: List[str]) -> pd.DatetimeIndex:
    """以 QQQ/SPY 的交易日历为准（缺失时用并集）。"""
    for base in ("QQQ", "SPY"):
        df = frames.get(base)
        if df is not None and len(df) > 200:
            return pd.DatetimeIndex(df.index)
    idx = pd.DatetimeIndex([])
    for df in frames.values():
        idx = idx.union(pd.DatetimeIndex(df.index))
    return idx


def build_panel(tickers: Optional[List[str]] = None, save: bool = True) -> Panel:
    tickers = tickers or sorted(p.stem for p in cfg.PRICE_DIR.glob("*.parquet"))
    frames = {}
    for sym in tickers:
        df = fetcher.read_local(sym)
        if df is not None and len(df) > 0:
            frames[sym] = df

    if not frames:
        raise RuntimeError("本地无任何行情缓存，请先运行 daily_update.py 更新数据")

    cal = _calendar(frames, list(frames))
    out = {}
    for field, filename in (("adj_close", ADJ), ("close", CLOSE), ("volume", VOLUME)):
        mat = pd.DataFrame({
            sym: df[field].reindex(cal) if field in df else pd.Series(index=cal, dtype=float)
            for sym, df in frames.items()
        }, index=cal).sort_index(axis=1)
        if field != "volume":
            mat = mat.ffill(limit=3)
        out[field] = mat
        if save:
            mat.to_parquet(filename)

    panel = Panel(**out)
    return panel


def load_panel() -> Panel:
    """读取已缓存的面板；没有则即时构建。"""
    if all(p.exists() for p in (ADJ, CLOSE, VOLUME)):
        return Panel(pd.read_parquet(ADJ), pd.read_parquet(CLOSE), pd.read_parquet(VOLUME))
    return build_panel()


def status() -> dict:
    files = list(cfg.PRICE_DIR.glob("*.parquet"))
    upd = fetcher.last_update()
    last_date = None
    symbols = len(files)
    if ADJ.exists():
        try:
            panel = pd.read_parquet(ADJ)
            last_date = str(panel.index.max().date())
            # 云端不部署单标的缓存，改为按面板列数报告标的数
            if not symbols:
                symbols = len(panel.columns)
        except Exception:  # noqa: BLE001
            pass
    return {
        "cached_symbols": symbols,
        "local_price_files": len(files),
        "panel_date": last_date,
        "last_update": upd.get("finished"),
        "last_update_ok": upd.get("ok"),
        "last_update_failed": len(upd.get("failed", [])),
        "failed_tickers": [f["ticker"] for f in upd.get("failed", [])][:20],
    }

"""ETF 股票池：仅美股 ETF（含账户当前持仓标的），不再包含任何个股。

股票池由 config.ETF_POOL 静态定义，无需在线抓取成分股，也就不存在
纳指 100 成分快照的幸存者偏差问题；新增 ETF 只要在 config 里登记即可。
"""
from __future__ import annotations

from typing import List

import pandas as pd

import config as cfg


def load_etfs() -> pd.DataFrame:
    held = cfg.load_current_holdings()["holdings"]
    rows = [
        {"ticker": t, "company": name, "sector": f"ETF/{group}",
         "group": group, "defensive": t in cfg.DEFENSIVE_ASSETS,
         "held": t in held}
        for t, (name, group) in cfg.ETF_POOL.items()
    ]
    return pd.DataFrame(rows)


def full_universe(refresh: bool = False) -> pd.DataFrame:
    """返回 [ticker, company, sector, asset_type, group, defensive, held]。

    refresh 仅为兼容每日更新脚本的参数签名；ETF 池为静态配置，无需在线刷新。
    """
    return load_etfs().assign(asset_type="etf")[
        ["ticker", "company", "sector", "asset_type", "group", "defensive", "held"]
    ]


def all_tickers(refresh: bool = False) -> List[str]:
    return full_universe()["ticker"].tolist()

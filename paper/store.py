"""模拟盘持久化：配置、账户状态、净值曲线与交易流水。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

import config as cfg

PAPER_DIR = Path(__file__).resolve().parent
CONFIG_FILE = PAPER_DIR / "config.json"
STATE_FILE = PAPER_DIR / "state.json"
NAV_FILE = PAPER_DIR / "nav.csv"
TRADES_FILE = PAPER_DIR / "trades.csv"


def default_config() -> Dict:
    return {
        "strategy_key": "vol_target_alpha",   # 默认用稳健推荐策略
        "rebalance_freq": "2W",
        "initial_capital": cfg.INITIAL_CAPITAL,
        "initial_mode": "current_holdings",   # current_holdings | cash | strategy（回放用）
        "start_date": "",                     # 空 = 创建时用最新数据日
        "overrides": {},                      # 策略参数覆盖
        "monthly_contribution": 0.0,         # 每月首个交易日入金 (USD)，0 = 不追加
    }


def load_config() -> Dict:
    conf = default_config()
    if CONFIG_FILE.exists():
        try:
            conf.update(json.loads(CONFIG_FILE.read_text()))
        except Exception:  # noqa: BLE001
            pass
    return conf


def save_config(conf: Dict) -> None:
    CONFIG_FILE.write_text(json.dumps(conf, ensure_ascii=False, indent=2))


def load_state() -> Optional[Dict]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:  # noqa: BLE001
            pass
    return None


def save_state(state: Dict) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    nav = pd.DataFrame(state.get("nav_history", []))
    trades = pd.DataFrame(state.get("trades", []))
    if len(nav):
        nav.to_csv(NAV_FILE, index=False)
    if len(trades):
        trades.to_csv(TRADES_FILE, index=False)


def clear() -> None:
    for f in (STATE_FILE, NAV_FILE, TRADES_FILE):
        if f.exists():
            f.unlink()


def load_nav() -> pd.DataFrame:
    if NAV_FILE.exists():
        try:
            return pd.read_csv(NAV_FILE)
        except Exception:  # noqa: BLE001
            pass
    return pd.DataFrame()


def load_trades() -> pd.DataFrame:
    if TRADES_FILE.exists():
        try:
            return pd.read_csv(TRADES_FILE)
        except Exception:  # noqa: BLE001
            pass
    return pd.DataFrame()

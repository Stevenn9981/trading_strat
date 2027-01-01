"""建议调仓方案：把真实持股与目标权重换算成可以直接下单的整数股数。

与回测、回放、模拟盘共用 `execution.rebalance_shares`，只多一项「预留现金」。
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from execution import rebalance_shares


def build_plan(held: Dict[str, float], cash: float, weights: Dict[str, float],
               prices: Dict[str, float], *, fee_per_order: float, rate: float,
               band: float, reserve: float = 0.0) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """返回 (逐标的方案, 汇总)。卖单排在买单之前；缺价格时抛 ValueError。"""
    held = {t: float(n) for t, n in held.items() if n > 0}
    weights = {t: float(w) for t, w in weights.items() if w > 1e-6}
    tickers = sorted({*held, *weights})
    missing = [t for t in tickers if not np.isfinite(prices.get(t, np.nan)) or prices[t] <= 0]
    if missing:
        raise ValueError("没有这些标的的价格：" + "、".join(missing))
    px = np.array([prices[t] for t in tickers], dtype=float)
    now = np.array([held.get(t, 0.0) for t in tickers])
    w = np.array([weights.get(t, 0.0) for t in tickers])
    total = float(now @ px) + cash
    if total <= 0:
        raise ValueError("请先填写持股数或现金")
    investable = max(0.0, 1.0 - reserve / total)
    post, left, order = rebalance_shares(now, px, cash, w * investable,
                                         fee_per_order=fee_per_order, rate=rate, band=band)
    whole = np.trunc(np.abs(order) + 1e-9)
    df = pd.DataFrame({
        "ticker": tickers, "side": np.select([order < 0, order > 0], ["卖出", "买入"], "不动"),
        "order_shares": whole, "odd_lot": np.abs(order) - whole,
        "held": now, "post": post, "price": px, "amount": np.abs(order) * px,
        "target_weight": w, "post_weight": post * px / total,
    })
    df.loc[df["odd_lot"] < 1e-6, "odd_lot"] = 0.0
    rank = df["side"].map({"卖出": 0, "买入": 1, "不动": 2})
    df = (df.assign(rank=rank).sort_values(["rank", "amount"], ascending=[True, False])
          .drop(columns="rank").reset_index(drop=True))
    return df, {"total": total, "cash_after": left, "orders": int(np.count_nonzero(order)),
                "sell": float(-(order * px)[order < 0].sum()),
                "buy": float((order * px)[order > 0].sum())}

"""无杠杆的碎股成交模型；持仓、现金和成交额均以美元计。"""
from __future__ import annotations

import numpy as np


def rebalance(holdings, cash, weights, *, fee_per_order, rate, band=0.0):
    """返回成交后持仓、现金和有符号成交额；固定费按非零成交的标的计。"""
    held = np.asarray(holdings, dtype=float)
    w = np.asarray(weights, dtype=float)
    if (held.ndim != 1 or held.shape != w.shape or not np.isfinite(held).all()
            or not np.isfinite(w).all() or np.any(held < 0) or np.any(w < 0)
            or w.sum() > 1 + 1e-9 or not np.isfinite([cash, fee_per_order, rate, band]).all()
            or cash < -1e-7 or fee_per_order < 0 or not 0 <= rate < 1 or not 0 <= band <= 1):
        raise ValueError("持仓、资金、权重或费率无效")
    cash = max(float(cash), 0.0)
    nav = held.sum() + cash
    unchanged = (held.copy(), cash, np.zeros_like(held))
    if not nav or not held.size:
        return unchanged
    desired = w * nav
    tol = max(1e-9, nav * 1e-12)
    delta = desired - held
    if (band and np.array_equal(desired > tol, held > tol)
            and np.abs(delta).max() < band * nav):
        return unchanged
    delta[np.abs(delta) <= tol] = 0.0
    sales = -delta[delta < 0].sum()
    buys = delta > 0
    buy_total = delta[buys].sum()
    fees = fee_per_order * np.count_nonzero(delta)
    budget = cash + sales * (1.0 - rate) - fees
    if buy_total > 0 and buy_total * (1.0 + rate) > budget:
        if budget <= tol:
            delta[buys] = 0.0
        else:
            delta[buys] *= budget / ((1.0 + rate) * buy_total)
    delta[np.abs(delta) <= tol] = 0.0
    costs = fee_per_order * np.count_nonzero(delta) + rate * np.abs(delta).sum()
    remaining = cash - delta.sum() - costs
    if remaining < -tol:
        return unchanged
    return held + delta, max(0.0, float(remaining)), delta

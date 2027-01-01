"""无杠杆成交模型。策略账户用整数股 `rebalance_shares`；碎股 `rebalance` 只用于买入持有基准。"""
from __future__ import annotations

import numpy as np
import pandas as pd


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


def cash_dividends(adj: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """由复权价与收盘价的比例变化还原每股现金分红；只看相邻两日，不受复权价整体重算影响。"""
    ratio = (adj / close).ffill()
    yld = ratio / ratio.shift(1) - 1.0
    return (close * yld).where(yld.abs() > 1e-4, 0.0).fillna(0.0)


def rebalance_shares(shares, prices, cash, weights, *, fee_per_order, rate, band=0.0):
    """整数股调仓，返回成交后股数、现金和有符号成交股数。

    目标股数向下取整；清仓时连同已有零头一起卖出；资金不足时先按比例缩减买单，再逐股补足。
    """
    held, px, w = (np.asarray(x, dtype=float) for x in (shares, prices, weights))
    if (held.ndim != 1 or not held.shape == px.shape == w.shape or not np.isfinite(held).all()
            or not np.isfinite(px).all() or not np.isfinite(w).all() or np.any(held < 0)
            or np.any(px <= 0) or np.any(w < 0) or w.sum() > 1 + 1e-9
            or not np.isfinite([cash, fee_per_order, rate, band]).all()
            or cash < -1e-7 or fee_per_order < 0 or not 0 <= rate < 1 or not 0 <= band <= 1):
        raise ValueError("持仓、价格、资金、权重或费率无效")
    cash = max(float(cash), 0.0)
    nav = float(held @ px) + cash
    unchanged = (held.copy(), cash, np.zeros_like(held))
    if nav <= 0 or not held.size:
        return unchanged
    target = np.floor(w * nav / px + 1e-9)
    if (band and np.array_equal(target > 0, held > 0)
            and np.abs(w * nav - held * px).max() < band * nav):
        return unchanged
    order = np.where(target == 0, -held, np.trunc(target - held))

    def cash_after(o):
        amount = o * px
        return cash - amount.sum() - rate * np.abs(amount).sum() - fee_per_order * np.count_nonzero(o)

    buys = order > 0
    if buys.any() and cash_after(order) < 0:
        wanted = order
        sells = np.where(buys, 0.0, wanted)
        budget = cash_after(sells) - fee_per_order * np.count_nonzero(buys)
        full = (wanted * px)[buys].sum() * (1.0 + rate)
        order = np.where(buys, np.floor(wanted * max(0.0, min(1.0, budget / full))), sells)
        for j in np.argsort(-(wanted - order) * px):
            if wanted[j] > order[j]:
                spare = cash_after(order) - (fee_per_order if order[j] == 0 else 0.0)
                order[j] += min(wanted[j] - order[j], max(0.0, np.floor(spare / (px[j] * (1.0 + rate)))))
    remaining = cash_after(order)
    if remaining < -1e-7:
        return unchanged
    return held + order, max(0.0, float(remaining)), order

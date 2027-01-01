"""策略框架：上下文、注册表结构、指标与权重工具。

所有策略共享同一接口：
    func(ctx: Context) -> SignalResult(weights, diagnostics)
weights 的 index 为调仓信号日（T 日收盘后计算），columns 为全部标的；
回测在下一交易日收盘模拟成交；面板末日的临时信号不代表已经成交。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

import config as cfg
from data.store import Panel


@dataclass
class Context:
    panel: Panel
    params: Dict
    universe: pd.DataFrame
    rebalance_dates: pd.DatetimeIndex

    @property
    def prices(self) -> pd.DataFrame:
        return self.panel.adj_close

    @property
    def close(self) -> pd.DataFrame:
        return self.panel.close

    @property
    def volume(self) -> pd.DataFrame:
        return self.panel.volume


@dataclass
class SignalResult:
    weights: pd.DataFrame
    diagnostics: pd.DataFrame


@dataclass
class StrategySpec:
    key: str
    name: str
    badge: str          # 推荐标签
    risk: str           # 风险等级
    summary: str
    rationale: str      # 为什么适合「稳中求进 / 约 26k 账户」
    defaults: Dict
    func: Callable[[Context], SignalResult]


# ------------------------------------------------------------------ 调仓日历
def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """取每个调仓区间内的最后一个交易日。2W=双周, ME=月末, W=每周。"""
    index = pd.DatetimeIndex(index)
    s = pd.Series(index, index=index)
    if freq == "ME":
        keys = pd.MultiIndex.from_arrays([index.year, index.month])
    elif freq == "2W":
        iso = index.isocalendar()
        keys = pd.MultiIndex.from_arrays([
            iso.year.to_numpy(), ((iso.week.to_numpy().astype(int) - 1) // 2)
        ])
    elif freq == "W":
        iso = index.isocalendar()
        keys = pd.MultiIndex.from_arrays([iso.year.to_numpy(), iso.week.to_numpy()])
    else:
        raise ValueError(f"不支持的调仓频率: {freq}")
    out = s.groupby(keys).last()
    return pd.DatetimeIndex(pd.to_datetime(out.values)).sort_values()


# ------------------------------------------------------------------ 指标
def momentum(prices: pd.DataFrame, lookback: int, skip: int = 0) -> pd.DataFrame:
    return prices.shift(skip) / prices.shift(skip + lookback) - 1


def annual_vol(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    return prices.pct_change().rolling(window, min_periods=max(20, window // 2)).std() * np.sqrt(252)


def moving_average(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    return prices.rolling(window, min_periods=max(20, window // 2)).mean()


def rsi(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = prices.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(50)


def trend_quality(prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """趋势平稳度：区间收益 / 波动，等价于简化后的回归 R² 型打分。"""
    ret = prices.pct_change()
    mean = ret.rolling(window, min_periods=window // 2).mean()
    std = ret.rolling(window, min_periods=window // 2).std().replace(0, np.nan)
    return (mean / std * np.sqrt(window)).fillna(0)


def cross_rank(df: pd.DataFrame) -> pd.DataFrame:
    """截面百分位排名（0~1，1 表示最好）。"""
    return df.rank(axis=1, pct=True, na_option="keep")


def eligibility(hist: pd.DataFrame, vol: pd.DataFrame, date: pd.Timestamp,
                min_history: int, max_ann_vol: float) -> pd.Series:
    """可交易性过滤：上市/数据满 min_history 天，且年化波动不超过上限。

    剔除次新股与极端波动标的，是小额稳健账户控制回撤的关键一步。
    hist 由 prices.notna().cumsum() 预先算好。
    """
    if date not in hist.index:
        return pd.Series(False, index=hist.columns)
    return (hist.loc[date] >= min_history) & (vol.loc[date] <= max_ann_vol) & vol.loc[date].notna()


def buffered_select(scores: pd.Series, prev: set, top_n: int,
                    buffer_mult: float = 1.0) -> list:
    """持仓缓冲：已持有且仍在前 top_n*buffer_mult 名的标的优先保留，降低换手。"""
    ranked = list(scores.sort_values(ascending=False).index)
    if buffer_mult <= 1.0 or not prev:
        return ranked[:top_n]
    keep = [t for t in ranked[:max(top_n, int(top_n * buffer_mult))] if t in prev][:top_n]
    for t in ranked:
        if len(keep) >= top_n:
            break
        if t not in keep:
            keep.append(t)
    return keep


# ------------------------------------------------------------------ 权重
def _cap(w: pd.Series, cap: float) -> pd.Series:
    w = w.clip(lower=0)
    for _ in range(20):
        over = w > cap + 1e-9
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w < cap - 1e-9)
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
    total = w.sum()
    return w / total if total > 0 else w


def allocate(
    selected: List[str],
    method: str,
    vol: pd.Series,
    cap: float,
    prices: pd.DataFrame,
    date: pd.Timestamp,
    cov_window: int = 63,
) -> pd.Series:
    """给入选标的分配权重：equal / inverse_vol / risk_parity（ERC 近似）。"""
    if not selected:
        return pd.Series(dtype=float)
    v = vol.reindex(selected).replace(0, np.nan).fillna(0.30).clip(lower=0.03)
    if method == "equal":
        base = pd.Series(1.0, index=selected)
    elif method == "risk_parity":
        rets = prices.pct_change().loc[:date].tail(cov_window)[selected]
        cov = rets.cov().fillna(0).values
        n = len(selected)
        w = np.ones(n) / n
        for _ in range(60):
            marginal = cov @ w
            rc = w * marginal
            target = rc.sum() / n
            w = w * (target / np.maximum(rc, 1e-12)) ** 0.25
            w = np.clip(w, 1e-6, None)
            w /= w.sum()
        base = pd.Series(w, index=selected)
    else:  # inverse_vol
        base = 1.0 / v
    return _cap(base / base.sum(), cap)


def empty_weights(dates: pd.DatetimeIndex, columns: List[str]) -> pd.DataFrame:
    return pd.DataFrame(0.0, index=dates, columns=columns)


def diag_frame(date: pd.Timestamp, detail: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """统一诊断表：[date, ticker, weight, ...指标]"""
    out = detail.copy()
    out["weight"] = weights.reindex(out.index).fillna(0.0)
    out.insert(0, "date", date)
    out.insert(1, "ticker", out.index)
    return out.reset_index(drop=True)


def apply_regime(
    ctx: Context,
    w: pd.Series,
    date: pd.Timestamp,
    defensive: str,
    floor: float,
) -> pd.Series:
    """大盘择时：QQQ 跌破 200 日均线时降低风险资产仓位，剩余转防御资产。"""
    if "QQQ" not in ctx.prices.columns:
        return w
    ma = moving_average(ctx.prices[["QQQ"]], ctx.params.get("ma_window", cfg.MA_WINDOW))["QQQ"]
    if date not in ma.index or pd.isna(ma.loc[date]):
        return w
    risk_on = ctx.prices["QQQ"].loc[date] > ma.loc[date]
    if risk_on:
        return w
    w = (w * floor).copy()
    room = max(0.0, 1.0 - w.sum())
    if room > 0 and defensive in ctx.prices.columns:
        w[defensive] = w.get(defensive, 0.0) + room
    return w


def apply_gold_trend(weights: pd.DataFrame, prices: pd.DataFrame, window: int,
                     defensive: str, gold: str = "GLDM") -> pd.DataFrame:
    """黄金趋势过滤：信号日黄金未站上 window 日均线时，黄金权重全部转入 defensive。

    放在目标迟滞之后执行，避免迟滞把已跌破均线的黄金仓位继续保留。
    均线历史不足 window 的一半时视为未站上；window <= 0 表示关闭。
    """
    if window <= 0 or gold not in prices.columns:
        return weights
    px = prices[gold]
    above = px > px.rolling(window, min_periods=max(1, window // 2)).mean()
    off = ~above.reindex(weights.index).fillna(False).astype(bool)
    out = weights.copy()
    out.loc[off, defensive] += out.loc[off, gold]
    out.loc[off, gold] = 0.
    return out


def finalize(rows: Dict[pd.Timestamp, pd.Series], diag: List[pd.DataFrame],
             columns: List[str]) -> SignalResult:
    weights = pd.DataFrame(rows).T.reindex(index=sorted(rows), columns=columns).fillna(0.0)
    weights.index.name = "date"
    diagnostics = pd.concat(diag, ignore_index=True) if diag else pd.DataFrame()
    return SignalResult(weights, diagnostics)

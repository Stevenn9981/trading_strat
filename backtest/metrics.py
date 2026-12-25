"""绩效指标计算。"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _safe(x: float, default: float = 0.0) -> float:
    return float(x) if np.isfinite(x) else default


def compute_metrics(
    nav: pd.Series,
    benchmark_nav: pd.Series,
    daily_returns: pd.Series,
    turnover: pd.Series,
    effective_weights: pd.DataFrame,
    risk_free: float = 0.0,
) -> Dict[str, float]:
    if len(nav) < 2:
        return {}
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1 / 365.25)
    total = nav.iloc[-1] / nav.iloc[0] - 1
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1
    vol = daily_returns.std() * np.sqrt(252)
    downside = daily_returns[daily_returns < 0].std() * np.sqrt(252)
    sharpe = (cagr - risk_free) / vol if vol > 0 else 0.0
    sortino = (cagr - risk_free) / downside if downside > 0 else 0.0
    dd = nav / nav.cummax() - 1
    max_dd = abs(dd.min())
    calmar = cagr / max_dd if max_dd > 0 else 0.0

    monthly = nav.resample("ME").last().pct_change().dropna()
    b_monthly = benchmark_nav.resample("ME").last().pct_change().dropna()

    b_total = benchmark_nav.iloc[-1] / benchmark_nav.iloc[0] - 1
    b_cagr = (benchmark_nav.iloc[-1] / benchmark_nav.iloc[0]) ** (1 / years) - 1
    b_dd = benchmark_nav / benchmark_nav.cummax() - 1

    # Beta / 年化 Alpha（相对基准）
    b_ret = benchmark_nav.pct_change().dropna().reindex(daily_returns.index).fillna(0)
    joint = pd.concat([daily_returns.rename("s"), b_ret.rename("b")], axis=1).dropna()
    beta = joint["s"].cov(joint["b"]) / joint["b"].var() if len(joint) > 2 and joint["b"].var() > 0 else 0.0

    held = (effective_weights > 1e-6).sum(axis=1)
    return {
        "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()),
        "years": _safe(years),
        "total_return": _safe(total),
        "cagr": _safe(cagr),
        "ann_vol": _safe(vol),
        "sharpe": _safe(sharpe),
        "sortino": _safe(sortino),
        "max_drawdown": _safe(-max_dd),
        "calmar": _safe(calmar),
        "monthly_win_rate": _safe((monthly > 0).mean()),
        "best_month": _safe(monthly.max()),
        "worst_month": _safe(monthly.min()),
        "benchmark_total_return": _safe(b_total),
        "benchmark_cagr": _safe(b_cagr),
        "benchmark_max_drawdown": _safe(b_dd.min()),
        "excess_cagr": _safe(cagr - b_cagr),
        "beta": _safe(beta),
        "alpha": _safe(cagr - risk_free - beta * (b_cagr - risk_free)),
        "annual_turnover": _safe(turnover.sum() / years),
        "avg_holdings": _safe(held.mean()),
        "avg_invested": _safe(effective_weights.sum(axis=1).mean()),
        "final_value": _safe(nav.iloc[-1]),
        "months": int(len(monthly)),
        "benchmark_months": int(len(b_monthly)),
    }

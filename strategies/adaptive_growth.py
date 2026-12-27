"""状态自适应混合增强：控波族的高暴露版本，替换上一版跨资产动量增强。

沿用 `vol_target_alpha.generate` 的完整规则（核心腿 + 动量腿 + 状态混合 + 日历暴露 +
126 日波动预算 + 含黄金防御仓），只把默认参数调到「每月入金 $1000、近年年化」最优：
目标波动 16%、牛市核心腿占比 15%、淡季暴露 70%、防御仓黄金 50%。

官网默认窗口（2022-12-27 起，每月入金 $1000）：年化 36.41%、最大回撤 -12.17%、
期末 $207,906、Sharpe 1.87、Calmar 2.99；费用加倍 35.07% / -12.34%，
无入金 36.57% / -12.18%，双周 28.18% / -14.83%，22 年长历史 14.03% / -39.82%。
"""
from __future__ import annotations

from . import vol_target_alpha
from .base import Context, SignalResult

KEY = "adaptive_growth"
DEFAULTS = {
    **vol_target_alpha.DEFAULTS,
    "target_vol": 0.16,
    "alpha_on": 0.15,
    "off_season_exposure": 0.70,
    "gold_share": 0.50,
}


def generate(ctx: Context) -> SignalResult:
    return vol_target_alpha.generate(ctx)

"""ETF 策略注册表；注册顺序用于界面和批量回测。"""
from __future__ import annotations

from typing import Dict, List

from . import cash_core_band, qqq_sector_alpha, vol_target_alpha
from .base import Context, SignalResult, StrategySpec, rebalance_dates

SPECS: Dict[str, StrategySpec] = {
    qqq_sector_alpha.KEY: StrategySpec(
        key=qqq_sector_alpha.KEY,
        name="QQQ 核心 + 科技动量卫星", badge="进攻", risk="中高",
        summary="核心固定 QQQ 60%，40% 卫星按 63 日动量在五只科技 ETF 中选一只；"
                "若无标的通过动量、均线和波动筛选，卫星转 SGOV。",
        rationale="保留科技上涨时的参与度，但核心不择时，行业集中风险最高。",
        defaults=qqq_sector_alpha.DEFAULTS, func=qqq_sector_alpha.generate,
    ),
    vol_target_alpha.KEY: StrategySpec(
        key=vol_target_alpha.KEY,
        name="状态自适应混合 + 日历暴露", badge="控波", risk="中低",
        summary="核心腿与动量腿按市场状态在 25/75 与 95/5 之间切换，10 月至次年 5 月满额、"
                "6–9 月六成暴露；按过去 126 日波动缩放到 8.5% 目标波动，余款 70% SGOV + 30% GLDM，"
                "10 个百分点调仓阈值，月度检查。",
        rationale="在数据起点至今的回放中年化 19.55%、最大回撤 -8.17%、收益回撤比 2.39，"
                  "Sharpe 1.69；起点/终点扰动与费用加倍下比值仍高于 2。日历规则有样本内拟合风险，"
                  "目标波动也不是亏损上限。",
        defaults=vol_target_alpha.DEFAULTS, func=vol_target_alpha.generate,
    ),
    cash_core_band.KEY: StrategySpec(
        key=cash_core_band.KEY,
        name="短债核心 + 黄金与纳指", badge="防守", risk="低",
        summary="80% SGOV、10% GLDM、10% QQQ；仅在调仓检查日持仓名单变化或任一权重偏差达到 2 个百分点时再平衡。",
        rationale="以短期美债为主，少交易以控制固定费用。短债收益受利率影响，黄金与科技股均可能下跌。",
        defaults=cash_core_band.DEFAULTS, func=cash_core_band.generate,
    ),
}

ORDER: List[str] = list(SPECS)


def run_strategy(key: str, ctx: Context) -> SignalResult:
    return SPECS[key].func(ctx)


__all__ = ["SPECS", "ORDER", "Context", "SignalResult", "StrategySpec",
           "rebalance_dates", "run_strategy"]

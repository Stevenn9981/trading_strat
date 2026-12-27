"""ETF 策略注册表；注册顺序用于界面和批量回测。"""
from __future__ import annotations

from typing import Dict, List

from . import cash_core_band, qqq_sector_alpha, vol_target_alpha, xs_momentum_core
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
        summary="81% SGOV、9% GLDM、10% QQQ；仅在调仓检查日持仓名单变化或任一权重偏差达到 4.5 个百分点时再平衡。",
        rationale="以短期美债为主，少交易以控制固定费用。2005 年以来 22 年长历史上年化 4.73%、"
                  "最大回撤 -4.55%（原 80/10/10、2pp 为 4.65% / -5.24%），交易笔数由 102 降至 36。"
                  "短债收益受利率影响，黄金与科技股均可能下跌。",
        defaults=cash_core_band.DEFAULTS, func=cash_core_band.generate,
    ),
    xs_momentum_core.KEY: StrategySpec(
        key=xs_momentum_core.KEY,
        name="跨资产动量 + QQQ 底仓", badge="低回撤", risk="中低",
        summary="每月末在 25 只跨资产 ETF 中按 12 个月减最近 2 个月动量选出最强 1 只"
                "（需动量为正且站上 100 日均线），风险仓 = 40% QQQ 底仓 + 60% 动量标的；"
                "按风险仓自身 126 日波动缩放到 5% 目标波动，余款 80% SGOV + 20% GLDM，"
                "10 个百分点调仓阈值，月度检查。",
        rationale="在 2005 年以来的 22 年长历史（含 2008、2015–16、2022）上最大回撤 -8.7%、"
                  "年化 8.3%，滚动前推样本外回撤 -7.6%；费用加倍与起点后移后回撤仍低于 10%。"
                  "收益低于近 5 年的控波策略，换来的是在更长历史上不破 10% 回撤。",
        defaults=xs_momentum_core.DEFAULTS, func=xs_momentum_core.generate,
    ),
}

ORDER: List[str] = list(SPECS)


def run_strategy(key: str, ctx: Context) -> SignalResult:
    return SPECS[key].func(ctx)


__all__ = ["SPECS", "ORDER", "Context", "SignalResult", "StrategySpec",
           "rebalance_dates", "run_strategy"]

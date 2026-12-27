"""ETF 策略注册表；注册顺序用于界面和批量回测。"""
from __future__ import annotations

from typing import Dict, List

from . import adaptive_growth, qqq_sector_alpha, vol_target_alpha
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
                "6–9 月六成暴露；动量篮子 19 只（含 EWJ、移出黄金），按过去 126 日波动缩放到"
                " 8.5% 目标波动，余款 70% SGOV + 30% GLDM，10 个百分点调仓阈值，月度检查。",
        rationale="默认窗口（每月入金 $1000）年化 26.15%、最大回撤 -7.39%、Sharpe 2.13、"
                  "Calmar 3.54、187 笔；费用加倍 25.24% / -7.46%，双周 23.69% / -8.13%，"
                  "22 年长历史 9.59% / -23.77%。当前篮子移出了 GLD/GLDM、加入 EWJ（近五年 EWJ 未被"
                  "选中，提升来自移出黄金）。日历规则有样本内拟合风险，目标波动也不是亏损上限。",
        defaults=vol_target_alpha.DEFAULTS, func=vol_target_alpha.generate,
    ),
    adaptive_growth.KEY: StrategySpec(
        key=adaptive_growth.KEY,
        name="状态自适应混合增强", badge="增强", risk="中高",
        summary="牛市（QQQ 在 100 日均线上且 252 日动量 > 0）时全部交给动量腿、熊市核心腿 95%；"
                "10 月至次年 5 月满额、6–9 月七成暴露；动量篮子 19 只（含 EWJ），"
                "用 126 日与 21 日下行波动按 25/75 加权把仓位缩放到 12% 目标波动，"
                "目标权重变化不足 6 个百分点时沿用上期目标，余款 50% SGOV + 50% GLDM，"
                "3 个百分点阈值，月度检查。",
        rationale="15% 回撤约束只作用于最近五年；按「每月入金 $1000 + 兼顾抗过拟合」口径从高暴露版"
                  "下调到 12% 目标波动与 50% 黄金防御仓：年化 46.53%、最大回撤 -10.63%、"
                  "期末 $275,810、Sharpe 2.32、Calmar 4.38、161 笔；最近五年全窗口 36.12% / -10.65%，"
                  "费用加倍 44.74% / -10.79%，双周 36.97% / -10.95%。"
                  "30 组参数邻域年化 39.86%–50.48%、回撤均在 12% 以内，是平滑高原；"
                  "22 年长历史 13.77% / -31.58%（本约束不覆盖），较高暴露版 -36.25% 更浅。"
                  "牛市不开核心腿使收益更依赖动量腿，日历与状态开关存在样本内拟合风险，波动预算不是亏损上限。",
        defaults=adaptive_growth.DEFAULTS, func=adaptive_growth.generate,
    ),
}

ORDER: List[str] = list(SPECS)


def run_strategy(key: str, ctx: Context) -> SignalResult:
    return SPECS[key].func(ctx)


__all__ = ["SPECS", "ORDER", "Context", "SignalResult", "StrategySpec",
           "rebalance_dates", "run_strategy"]

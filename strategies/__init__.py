"""ETF 策略注册表；注册顺序用于界面和批量回测。"""
from __future__ import annotations

from typing import Dict, List

from . import adaptive_growth, qqq_sector_alpha, vol_target_alpha
from .base import Context, SignalResult, StrategySpec, rebalance_dates

SPECS: Dict[str, StrategySpec] = {
    adaptive_growth.KEY: StrategySpec(
        key=adaptive_growth.KEY,
        name="状态自适应混合增强", badge="增强", risk="中高",
        summary="牛市（QQQ 在 100 日均线上且 252 日动量 > 0）时全部交给动量腿、熊市核心腿 95%；"
                "10 月至次年 5 月满额、6–9 月七成暴露；动量篮子 19 只（含 EWJ），"
                "用 126 日与 21 日下行波动按 25/75 加权把仓位缩放到 12% 目标波动，"
                "目标权重变化不足 6 个百分点时沿用上期目标，余款 50% SGOV + 50% GLDM"
                "（GLDM 未站上 100 日均线时黄金转 SGOV），"
                "3 个百分点阈值，月度检查。",
        rationale="15% 回撤约束只作用于最近五年。默认窗口（2023-01-03 至 2026-12-31，每月入金 $1000）年化 47.67%、最大回撤 -10.64%、期末 $282,342、Sharpe 2.45、Calmar 4.48、156 笔；最近五年全窗口 36.53% / -10.63%，费用加倍 45.79% / -10.79%，双周 38.09% / -10.95%，22 年长历史 13.59% / -31.06%。"
                  "黄金趋势过滤是看到 2026 年黄金下跌后才加的，近四年的改善带事后成分；22 年里它让回撤由 -31.58% 略收窄到 -31.06%、年化由 13.77% 降到 13.59%，作用是控制风险而非提高收益。"
                  "牛市不开核心腿使收益更依赖动量腿，日历与状态开关存在样本内拟合风险，波动预算不是亏损上限。",
        defaults=adaptive_growth.DEFAULTS, func=adaptive_growth.generate,
    ),
    vol_target_alpha.KEY: StrategySpec(
        key=vol_target_alpha.KEY,
        name="状态自适应混合 + 日历暴露", badge="控波", risk="中低",
        summary="核心腿与动量腿按市场状态在 25/75 与 95/5 之间切换，10 月至次年 5 月满额、"
                "6–9 月六成暴露；动量篮子 19 只（含 EWJ、移出黄金），按过去 126 日波动缩放到"
                " 8.5% 目标波动，余款 70% SGOV + 30% GLDM"
                "（GLDM 未站上 100 日均线时黄金转 SGOV），10 个百分点调仓阈值，月度检查。",
        rationale="默认窗口（2023-01-03 至 2026-12-31，每月入金 $1000）年化 27.28%、最大回撤 -6.68%、Sharpe 2.33、Calmar 4.09、177 笔；费用加倍 26.31% / -6.74%，双周 24.16% / -8.13%，22 年长历史 9.22% / -22.68%。"
                  "黄金趋势过滤是看到 2026 年黄金下跌后才加的，近四年的改善带事后成分；22 年里它让回撤由 -23.77% 略收窄到 -22.68%、年化由 9.59% 降到 9.22%，作用是控制风险而非提高收益。"
                  "日历规则有样本内拟合风险，目标波动也不是亏损上限。",
        defaults=vol_target_alpha.DEFAULTS, func=vol_target_alpha.generate,
    ),
    qqq_sector_alpha.KEY: StrategySpec(
        key=qqq_sector_alpha.KEY,
        name="QQQ 核心 + 科技动量卫星", badge="进攻", risk="中高",
        summary="核心固定 QQQ 60%，40% 卫星按 63 日动量在五只科技 ETF 中选一只；"
                "若无标的通过动量、均线和波动筛选，卫星转 SGOV。",
        rationale="保留科技上涨时的参与度，但核心不择时，行业集中风险最高。",
        defaults=qqq_sector_alpha.DEFAULTS, func=qqq_sector_alpha.generate,
    ),
}

ORDER: List[str] = list(SPECS)


def run_strategy(key: str, ctx: Context) -> SignalResult:
    return SPECS[key].func(ctx)


__all__ = ["SPECS", "ORDER", "Context", "SignalResult", "StrategySpec",
           "rebalance_dates", "run_strategy"]

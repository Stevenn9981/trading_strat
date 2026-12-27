"""第四轮：滚动前推（walk-forward）检验「选择规则」，而不是挑单个参数。

上一轮显示：在训练集上挑 Calmar 最高的单个参数，测试期排名几乎随机（秩相关 0.01）。
本轮先对全部候选各跑一次全期回测（信号只用截至 T 的数据，切片等价于样本外），
得到日收益流，然后按年滚动：
    折 2024：用 2022-2023 选，2024 测
    折 2025：用 2022-2024 选，2025 测
    折 2026：用 2022-2025 选，2026 测
比较多种选择规则在三个测试年的表现，规则事先固定：
    R1 训练 Calmar 第 1
    R2 训练 Sharpe 第 1
    R3 训练「最差单年收益」第 1（稳健）
    R4 训练 Calmar 前 K 等权集成（K=5/10/20）
    R5 训练「最差单年 Calmar」前 K 等权集成
    R6 训练合格者（回撤<=10%）全部等权集成
所有规则只在训练回撤 <=10% 的候选中挑选；集成 = 子策略日收益等权平均（≈ 资金等分给子策略）。

CLI：
    python search_wf.py --build     # 生成/缓存全部候选的日收益（较慢）
    python search_wf.py             # 读缓存做滚动检验
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("reports/wf_returns.parquet")
FOLDS = ((2024, "2023-12-31"), (2025, "2024-12-31"), (2026, "2025-12-31"))


def build():
    import search_vol_replacement as s1
    import search_vol_v3 as v3
    from backtest import run_backtest
    from data.store import load_panel
    from runner import default_params, evaluate
    from strategies.base import SignalResult

    panel = load_panel()
    research, miner = s1.Research(panel), v3.Miner(panel)
    out = {}
    cur = evaluate("vol_target_alpha", {"start_date": str(panel.dates[0].date())}, panel)[0]
    out["__当前控波"] = cur.twr_nav.pct_change(fill_method=None)
    qqq = evaluate("qqq_sector_alpha", {"start_date": str(panel.dates[0].date())}, panel)[0]
    out["__QQQ"] = qqq.benchmark_twr_nav.pct_change(fill_method=None)
    seen = set()
    pool = [("v1", c) for c in s1.configurations("all")]
    for st in ("all", "all2"):
        pool += [("v3", c) for c in v3.stage_configs(st)]
    for i, (src, c) in enumerate(pool):
        name = f"{src}:{c['name']}"
        if name in seen:
            continue
        seen.add(name)
        try:
            if src == "v1":
                params = {**default_params("cash_core_band"), "benchmark": "QQQ",
                          "rebalance_freq": c["freq"], "rebalance_band": c["band"]}
                r = run_backtest(panel, SignalResult(s1.signal_for(research, c), pd.DataFrame()), params)
            else:
                r = miner.run(c)
        except Exception as exc:  # noqa: BLE001
            print("跳过", name, exc)
            continue
        out[name] = r.twr_nav.pct_change(fill_method=None)
        if i % 100 == 0:
            print(i, len(pool), flush=True)
    df = pd.DataFrame(out).iloc[1:].fillna(0.)
    df.to_parquet(CACHE)
    print("已缓存", df.shape)


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    nav = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = nav.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else 0.
    dd = (nav / nav.cummax() - 1).min()
    vol = r.std() * np.sqrt(252)
    return dict(年化=100 * cagr, 回撤=100 * dd, Sharpe=(r.mean() * 252 - .04) / vol if vol else 0.,
                Calmar=cagr / abs(dd) if dd < 0 else 0.)


def yearly(r: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({y: perf(g) for y, g in r.groupby(r.index.year) if len(g) >= 100}).T


def train_table(R: pd.DataFrame, end: str) -> pd.DataFrame:
    tr = R.loc[:end]
    rows = {}
    for c in R.columns:
        if c.startswith("__"):
            continue
        p = perf(tr[c])
        ys = yearly(tr[c])
        rows[c] = dict(**p, 最差年收益=ys["年化"].min(), 最差年Calmar=ys["Calmar"].min())
    return pd.DataFrame(rows).T


def rules(t: pd.DataFrame) -> dict:
    q = t[t["回撤"].abs() <= 10]
    out = {
        "R1 Calmar第1": [q["Calmar"].idxmax()],
        "R2 Sharpe第1": [q["Sharpe"].idxmax()],
        "R3 最差年收益第1": [q["最差年收益"].idxmax()],
    }
    for k in (5, 10, 20):
        out[f"R4 Calmar前{k}集成"] = list(q["Calmar"].nlargest(k).index)
        out[f"R5 最差年Calmar前{k}集成"] = list(q["最差年Calmar"].nlargest(k).index)
    out["R6 合格者全集成"] = list(q.index)
    v3 = q[q.index.str.startswith("v3:")]
    out["R7 控波族合格者集成"] = list(v3.index)
    out["R8 合格者Calmar上半集成"] = list(q[q["Calmar"] >= q["Calmar"].median()].index)
    out["R9 合格且最差年>0集成"] = list(q[q["最差年收益"] > 0].index)
    m8 = v3[v3["回撤"].abs() <= 8]
    out["R10 控波族回撤<=8%年化第1"] = [m8["年化"].idxmax()]
    out["R11 控波族回撤<=8%年化前10集成"] = list(m8["年化"].nlargest(10).index)
    out["R12 控波族Calmar前10集成"] = list(v3["Calmar"].nlargest(10).index)
    return out


def stitched(R: pd.DataFrame) -> dict:
    """三个测试年首尾相接的样本外曲线（每年初按新规则换成员）。"""
    pieces = {}
    for year, end in FOLDS:
        t = train_table(R, end)
        test = R.loc[str(year)]
        for name, members in rules(t).items():
            pieces.setdefault(name, []).append(test[members].mean(axis=1))
        pieces.setdefault("当前控波(非样本外)", []).append(test["__当前控波"])
        pieces.setdefault("QQQ买入持有", []).append(test["__QQQ"])
    return {k: perf(pd.concat(v)) for k, v in pieces.items()}


def evaluate_rules(R: pd.DataFrame):
    res, picks = {}, {}
    for year, end in FOLDS:
        t = train_table(R, end)
        test = R.loc[str(year)]
        for name, members in rules(t).items():
            res.setdefault(name, {})[year] = perf(test[members].mean(axis=1))
            picks.setdefault(name, {})[year] = members[:5]
        res.setdefault("当前控波(全期选出,非样本外)", {})[year] = perf(test["__当前控波"])
        res.setdefault("QQQ买入持有", {})[year] = perf(test["__QQQ"])
    return res, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.build or not CACHE.exists():
        build()
    R = pd.read_parquet(CACHE)
    R.index = pd.to_datetime(R.index)
    print("候选", R.shape[1] - 2, "个；区间", R.index[0].date(), "~", R.index[-1].date())
    res, picks = evaluate_rules(R)
    rows = []
    for name, by in res.items():
        row = {"规则": name}
        for y, p in by.items():
            row[f"{y}年化"], row[f"{y}回撤"] = p["年化"], p["回撤"]
        row["三年平均年化"] = np.mean([p["年化"] for p in by.values()])
        row["最差回撤"] = min(p["回撤"] for p in by.values())
        rows.append(row)
    df = pd.DataFrame(rows).set_index("规则").round(2)
    pd.set_option("display.width", 200)
    print(df.to_string())
    st = pd.DataFrame(stitched(R)).T.round(2)
    print("\n2024-01 ~ 最新 拼接样本外：")
    print(st.to_string())
    print("\n各规则在 2026 折选中的成员（前 5）：")
    for name, by in picks.items():
        print(f"  {name}: {by[2026]}")
    Path("reports/wf_rules.json").write_text(json.dumps(
        {"table": df.reset_index().to_dict(orient="records"), "picks": picks},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()

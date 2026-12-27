"""长历史挖掘（2005 起）：在 v3 控波结构上修复「现金期波动估计塌缩」并探索新变体。

修复点 vol_mode="sleeve"：波动只用风险仓（非防御资产）的权重估计，防御仓不参与；
原实现用整个目标组合的收益估计，现金期收益≈0 → 波动估计→0 → 仓位上限 1 → 转折点满仓。

其它探索：波动窗口/目标、暴露上限、状态比例、日历、动量腿参数、防御仓构成等。
判定：全期 |回撤|<=10%（22 年）、费用加倍后 |回撤|<=10%、每一年收益为正或回撤<=12%。

    python search_long2.py --stage s0        # 只跑诊断
    python search_long2.py --stage all       # 全部
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import search_vol_v3 as v3
from long_panel import long_panel

START = "2005-01-03"
DEF = ("SGOV", "GLD", "GLDM", "IEF", "TIP", "TLT", "VTIP", "SHV", "SHY", "BND", "AGG", "HYG", "LQD", "IAU")


class Miner2(v3.Miner):
    def signal(self, cfg):
        lf, of = cfg["leg_freq"], cfg["out_freq"]
        core, mom = self.leg("core", cfg["core"], lf), self.leg("mom", cfg["mom"], lf)
        p, ma = self.r.prices, self.r.ma[cfg["ma"]]
        m = cfg["market"]
        on = (p[m] > ma[m]) & (self.r.mom[252][m] > 0)
        alpha = on.map({True: cfg["alpha_on"], False: cfg["alpha_off"]})
        alpha = alpha.reindex(core.index).ffill().fillna(cfg["alpha_off"])
        blended = core.mul(alpha, axis=0) + mom.mul(1 - alpha, axis=0)
        if cfg["seasonal"]:
            mult = pd.Series([1. if d.month in cfg["risk_months"] else cfg["seasonal_off"]
                              for d in blended.index], index=blended.index)
            blended = blended.mul(mult, axis=0)
        daily = blended.reindex(self.idx).ffill().fillna(0.)
        eff = daily.shift(1).fillna(0.)
        defcols = [c for c in eff.columns if c in DEF]
        risk = eff.drop(columns=defcols)
        rsum = risk.sum(axis=1)
        mode = cfg.get("vol_mode", "sleeve")
        if mode == "sleeve":
            # 风险仓归一化后的组合波动；现金期沿用上一次的风险结构，不塌缩
            norm = risk.div(rsum.replace(0, np.nan), axis=0).ffill().fillna(0.)
            port = (norm * self.rets.drop(columns=defcols)).sum(axis=1)
            sleeve_vol = self.realized(port, cfg)
            # 现金期 rsum=0 时也按"假设满配风险仓"估计波动
            vol = sleeve_vol
        else:
            port = (eff * self.rets).sum(axis=1)
            vol = self.realized(port, cfg)
        target = cfg["target"]
        if cfg.get("target_off") is not None:
            target = pd.Series(np.where(on, cfg["target"], cfg["target_off"]), index=self.idx)
        expo = (target / vol).clip(upper=cfg.get("max_expo", 1.)).fillna(1.)
        if cfg.get("crash"):
            c = cfg["crash"]
            fast = p[m] / p[m].shift(c["days"]) - 1
            hit = (fast < -c["drop"]) | (p[m] < self.r.ma[100][m] * (1 - c.get("ma_gap", 1.)))
            expo = expo * np.where(hit, c["mult"], 1.)
        if cfg.get("dd_guard"):
            g = cfg["dd_guard"]
            shadow = (1 + port * expo.shift(1).fillna(1.)).cumprod()
            dd = shadow / shadow.cummax() - 1
            expo = expo * np.where(dd < -g["dd"], g["mult"], 1.)
        if cfg.get("smooth"):
            expo = pd.Series(expo, index=self.idx).ewm(span=cfg["smooth"], min_periods=1).mean()
        if cfg.get("breadth"):
            b = cfg["breadth"]
            pool = [t for t in b["pool"] if t in p.columns]
            share = (p[pool] > self.r.ma[200][pool]).mean(axis=1)
            expo = expo * (b["floor"] + (1 - b["floor"]) * share.clip(0, 1))
        dates = self.r.sig_dates[of]
        if mode == "sleeve":
            # 仓位 = 风险仓（归一到满仓）× 暴露；防御仓为剩余
            base = risk.reindex(dates)
            rs = rsum.reindex(dates)
            out = base.mul(expo.reindex(dates).values, axis=0)
        else:
            out = daily.reindex(dates).mul(pd.Series(expo, index=self.idx).reindex(dates), axis=0)
        out = out.reindex(columns=p.columns, fill_value=0.)
        cash = out.get(DEFENSIVE, 0.) + (1 - out.sum(axis=1)).clip(lower=0.)
        out[DEFENSIVE] = 0.
        mix = cfg["mix"]
        if cfg.get("def_mom"):
            dm = cfg["def_mom"]
            for d in dates:
                score = self.r.mom[dm["lookback"]].loc[d, dm["pool"]]
                ok = score[(score > 0) & (p.loc[d, dm["pool"]] > ma.loc[d, dm["pool"]])]
                pick = ok.idxmax() if len(ok) else None
                base_mix = {k: v for k, v in mix.items()}
                if pick:
                    base_mix = {k: v * (1 - dm["share"]) for k, v in base_mix.items()}
                    base_mix[pick] = base_mix.get(pick, 0.) + dm["share"]
                for t, v in base_mix.items():
                    out.loc[d, t] = out.loc[d, t] + cash.loc[d] * v
        else:
            for t, v in mix.items():
                out[t] = out[t] + cash * v
        out.index.name = "date"
        return out


DEFENSIVE = v3.DEFENSIVE
PANEL = None


def _init():
    global MINER
    MINER = Miner2(long_panel())


def stats(r):
    m = r.metrics
    rr = r.twr_nav.pct_change(fill_method=None).iloc[1:].fillna(0.)
    yr = {}
    for y, g in rr.groupby(rr.index.year):
        n = (1 + g).cumprod()
        yr[y] = (n.iloc[-1] - 1, (n / n.cummax() - 1).min())
    return dict(年化=100 * m["cagr"], 回撤=100 * m["max_drawdown"], Sharpe=m["sharpe"],
                Calmar=m["calmar"], 笔数=m["trade_count"],
                最差年收益=100 * min(v[0] for v in yr.values()),
                最差年回撤=100 * min(v[1] for v in yr.values()),
                负年数=int(sum(v[0] <= 0 for v in yr.values())))


def ev(cfg):
    try:
        r = MINER.run(cfg, start=START)
        return cfg["name"], stats(r), None
    except Exception as exc:  # noqa: BLE001
        return cfg["name"], None, str(exc)[:120]


def make(name, **kw):
    kw.setdefault("vol_mode", "sleeve")
    return v3.make(name, **kw)


def configs(stage):
    out = [make("sleeve-当前参数")]
    out.append(make("sleeve-当前参数-原版", vol_mode="orig"))
    if stage in ("s0", "all"):
        # 目标波动 / 波动窗口 / 暴露上限
        for t, w in product((.05, .06, .07, .08, .09, .10), (63, 126, 252)):
            out.append(make(f"目标{t}-窗{w}", target=t, vol_window=w))
        for cap in (.4, .5, .6, .8):
            out.append(make(f"上限{cap}", max_expo=cap))
        for sw in (21, 42):
            out.append(make(f"短窗{sw}", vol="max", short_window=sw))
            out.append(make(f"混合{sw}", vol="blend", short_window=sw))
    if stage in ("s1", "all"):
        # 状态与日历
        for ao, af in product((.0, .15, .25, .35), (.85, .95, 1.0)):
            out.append(make(f"状态{ao}-{af}", alpha_on=ao, alpha_off=af))
        for so in (.3, .45, .6, .8):
            out.append(make(f"淡季{so}", seasonal_off=so))
        for rm, lab in (((10, 11, 12, 1, 2, 3, 4, 5), "10-5"), ((11, 12, 1, 2, 3, 4, 5), "11-5"),
                        ((10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9), "全年"),
                        ((11, 12, 1, 2, 3, 4), "11-4"), ((1, 2, 3, 4, 5, 10, 11, 12), "去6-9")):
            out.append(make(f"月份{lab}", risk_months=rm))
    if stage in ("s2", "all"):
        # 防御仓与动量腿
        for mix in ({"SGOV": .7, "GLDM": .3}, {"SGOV": .8, "GLDM": .2}, {"SGOV": .6, "GLDM": .4},
                    {"SGOV": .9, "GLDM": .1}, {"SGOV": 1.}):
            out.append(make("防御" + "-".join(f"{k}{v}" for k, v in mix.items()), mix=mix))
        for top in (1, 2):
            for cap in (.4, .6):
                out.append(make(f"动量{top}只-{cap}", mom=dict(top_n=top, cap=cap)))
        for lb in (63, 126):
            out.append(make(f"动量回看{lb}", mom=dict(lookback=lb)))
        for buf in (1.0, 2.0):
            out.append(make(f"缓冲{buf}", mom=dict(buffer=buf)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="s0")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="reports/long2.json")
    args = ap.parse_args()
    cfgs = configs(args.stage)
    t0 = time.time()
    rows = []
    with mp.get_context("fork").Pool(args.workers, initializer=_init) as pool:
        for name, st, err in pool.imap_unordered(ev, cfgs, chunksize=1):
            if st is None:
                print("失败", name, err, flush=True)
                continue
            rows.append({"策略": name, **st})
            if len(rows) % 20 == 0:
                print(len(rows), f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("Calmar", ascending=False)
    df.to_json(args.out, orient="records", force_ascii=False)
    print(f"{len(df)} 个，{time.time() - t0:.0f}s")
    ok = df[(df["回撤"].abs() <= 10)]
    print("回撤<=10%:", len(ok))
    print(df.head(15).round(2).to_string(index=False))
    if len(ok):
        print(ok.head(15).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

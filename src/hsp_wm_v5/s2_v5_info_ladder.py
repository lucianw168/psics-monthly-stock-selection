#!/usr/bin/env python
"""V5 P2 — information ladder F0-F4 (contract, FROZEN).
Target = future-state score exactly as the oracle ladder:
  o_state = mean over anchors {t+5..t+20} of (x1_rs+x4_expand)/2 - x6_distrib
Universe = I2 interface universe (SMOOTH top-4 sectors, entry-day tradable).
Learner frozen: HGB depth3/iter150/lr0.08/seed{0,1,2} (3 seeds averaged).
Walk-forward at decision months; train anchors need future states realized
(anchor index + 4 < T index). Metric: monthly rank-IC of prediction vs true
o_state, mean +/- block-bootstrap CI; bar = 0.05 (from recoverability curve).
Feature sets:
  F0: 8 snapshot state scores
  F1: all raw current stock_day columns (23)
  F2: F1 + state scores at t-4,-2,-1 anchors (t-20/-10/-5 td) + deltas
  F3: F2 + dense path stats (multi-window returns/vol/flow slopes from raw)
  F4: F3 + sector Z(9) + market M(10) + sector-relative rank of x1/x3
Best-F predicted score also exported as picks (I2 core-sat) for engine run."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGR

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "data/hsp_wm_v4"
V5 = ROOT / "data/hsp_wm_v5"
RPT = ROOT / "reports/hsp_wm_v5"
XS8 = ["x1_rs", "x2_accum", "x3_ignite", "x4_expand", "x5_overheat",
       "x6_distrib", "x7_liquid", "x8_risk"]
RAW = ["large_net_ratio_pos3", "large_net_ratio_pos5", "large_net_ratio_pos10",
       "large_net_ratio_mean5", "large_net_ratio_mean10",
       "large_net_ratio_slope5", "large_net_ratio_accel",
       "large_net_ratio_stab10", "xl_net_ratio_mean10",
       "divergence_flow_minus_price_5", "rs_stock_vs_mkt_20",
       "pos_in_20d_range", "pct_from_20d_high", "px_vs_ma20", "mom_5",
       "mom_20", "vol20", "vol60", "turn_z20", "amount_ratio20", "turn"]
ZS = ["z1_trend", "z1b_accel", "z2_breadth", "z3_accum", "z4_ignite",
      "z5_diffuse", "z6_crowd", "z7_hotshare", "z8_risk"]
MS = ["m1_trend", "m2_breadth", "m3_limit", "m4_vol", "m5_dd", "m6_liq",
      "m7_disp", "g1_breadth", "g2_limit", "g3_disp"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ci3(d, n=2000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    nb = max(1, len(d) // 3)
    means = [np.mean(np.concatenate(
        [d[i:i + 3] for i in rng.integers(0, max(1, len(d) - 3), nb)]))
        for _ in range(n)]
    return [round(float(np.quantile(means, q)), 4) for q in (.025, .975)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["905", "1000"])
    args = ap.parse_args()
    pool = args.pool
    x = pd.read_parquet(OUT / "states_x_v4_r2.parquet")
    z = pd.read_parquet(OUT / "states_z_v4_r2.parquet")
    m = pd.read_parquet(OUT / "states_m_v4_r2.parquet")
    sd = pd.read_parquet(OUT / "stock_day_v4.parquet",
                         columns=["code", "signal_date"] + RAW)
    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "tradable_buy"])
    for df in (x, z, m, sd, grid):
        df["signal_date"] = pd.to_datetime(df["signal_date"])
    x = x[x["pool"] == pool].copy()
    z = z[z["pool"] == pool]
    m = m[m["pool"] == pool]
    anchors = sorted(x["signal_date"].unique())
    aidx = {a: i for i, a in enumerate(anchors)}
    inv = {i: a for a, i in aidx.items()}
    s = pd.Series(anchors)
    dec = [d for d in s.groupby(s.dt.to_period("M")).max()
           if pd.Timestamp("2021-01-01") <= d <= pd.Timestamp("2025-11-30")]
    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    dpos = {d: i for i, d in enumerate(days)}
    z = z.sort_values(["l1_bucket", "signal_date"])
    z["ewma3"] = z.groupby("l1_bucket")["z1_trend"].transform(
        lambda s2: s2.rolling(3, 1).mean())

    # ---- target o_state (future 4-anchor composite) ----
    xi = x.set_index(["signal_date", "code"])
    sc = np.zeros(len(x))
    nv = np.zeros(len(x))
    for k in (1, 2, 3, 4):
        sh = x[["signal_date", "code", "x1_rs", "x4_expand",
                "x6_distrib"]].copy()
        sh["prev_i"] = sh["signal_date"].map(aidx) - k
        sh = sh[sh["prev_i"] >= 0]
        sh["prev"] = sh["prev_i"].map(inv)
        val = ((sh["x1_rs"] + sh["x4_expand"]) / 2
               - sh["x6_distrib"]).to_numpy()
        key = pd.MultiIndex.from_frame(sh[["prev", "code"]])
        tmp = pd.Series(val, index=key)
        aligned = tmp.reindex(pd.MultiIndex.from_frame(
            x[["signal_date", "code"]]))
        good = aligned.notna().to_numpy()
        sc[good] += aligned[good].to_numpy()
        nv[good] += 1
    x["o_state"] = np.where(nv > 0, sc / np.maximum(nv, 1), np.nan)

    # ---- features ----
    x = x.merge(sd, on=["code", "signal_date"], how="left")
    x = x.sort_values(["code", "signal_date"])
    g = x.groupby("code", sort=False)
    for lag, tag in ((1, "l5"), (2, "l10"), (4, "l20")):
        for c in XS8:
            x[f"{c}_{tag}"] = g[c].shift(lag)
    for c in ("x1_rs", "x2_accum", "x3_ignite", "x4_expand", "x6_distrib"):
        x[f"{c}_d5"] = x[c] - x[f"{c}_l5"]
        x[f"{c}_d20"] = x[c] - x[f"{c}_l20"]
    # dense path stats (F3): multi-window raw deltas
    for c in ("large_net_ratio_mean10", "mom_20", "vol20", "turn_z20",
              "amount_ratio20", "pos_in_20d_range"):
        x[f"{c}_l5"] = g[c].shift(1)
        x[f"{c}_l20"] = g[c].shift(4)
        x[f"{c}_slope"] = x[c] - x[f"{c}_l20"]
    x = x.merge(z[["signal_date", "l1_bucket"] + ZS + ["ewma3"]],
                on=["signal_date", "l1_bucket"], how="left")
    x = x.merge(m[["signal_date"] + MS], on="signal_date", how="left")
    x["x1_secrel"] = x["x1_rs"] - x.groupby(
        ["signal_date", "l1_bucket"])["x1_rs"].transform("mean")
    x["x3_secrel"] = x["x3_ignite"] - x.groupby(
        ["signal_date", "l1_bucket"])["x3_ignite"].transform("mean")

    F0 = XS8
    F1 = XS8 + RAW
    F2 = F1 + [f"{c}_{t}" for c in XS8 for t in ("l5", "l10", "l20")] \
        + [f"{c}_{d}" for c in ("x1_rs", "x2_accum", "x3_ignite",
                                "x4_expand", "x6_distrib")
           for d in ("d5", "d20")]
    F3 = F2 + [f"{c}_{t}" for c in ("large_net_ratio_mean10", "mom_20",
                                    "vol20", "turn_z20", "amount_ratio20",
                                    "pos_in_20d_range")
               for t in ("l5", "l20", "slope")]
    F4 = F3 + ZS + MS + ["x1_secrel", "x3_secrel", "ewma3"]
    LEVELS = {"F0": F0, "F1": F1, "F2": F2, "F3": F3, "F4": F4}

    etrad = grid.rename(columns={"signal_date": "e"}).set_index(
        ["e", "code"])["tradable_buy"]
    ics = {k: [] for k in LEVELS}
    best_scores = {}
    for T in dec:
        i = aidx[T]
        e = days[dpos[T] + 1]
        trm = [a for a in anchors if aidx[a] + 4 < i]
        tr = x[x["signal_date"].isin(trm) & x["o_state"].notna()]
        te = x[x["signal_date"] == T].copy()
        zt = z[(z["signal_date"] == T) & (z["l1_bucket"] != "UNKNOWN")]
        top4 = list(zt.sort_values("ewma3", ascending=False)
                    ["l1_bucket"].head(4))
        te = te[te["l1_bucket"].isin(top4)]
        te["etrad"] = [bool(etrad.get((e, c), False)) for c in te["code"]]
        te = te[te["etrad"] & te["o_state"].notna()]
        if len(tr) < 5000 or len(te) < 30:
            continue
        for lvl, feats in LEVELS.items():
            preds = np.zeros(len(te))
            for seed in (0, 1, 2):
                mdl = HGR(max_depth=3, max_iter=150, learning_rate=0.08,
                          random_state=seed)
                mdl.fit(tr[feats].fillna(0.5).to_numpy(float), tr["o_state"])
                preds += mdl.predict(te[feats].fillna(0.5).to_numpy(float))
            preds /= 3
            ic = pd.Series(preds, index=te.index).rank().corr(
                te["o_state"].rank())
            ics[lvl].append(float(ic))
            if lvl == "F4":
                best_scores[T] = dict(zip(te["code"], preds))
    out = {"pool": pool, "n_months": len(ics["F0"]), "bar": 0.05,
           "ladder": {}}
    for lvl in LEVELS:
        arr = np.array(ics[lvl])
        out["ladder"][lvl] = {"mean_ic": round(float(np.nanmean(arr)), 4),
                              "ci95": ci3(arr),
                              "share_months_ge_0": round(
                                  float(np.mean(arr > 0)), 3)}
    json.dump(out, open(RPT / f"info_ladder_{pool}.json", "w"), indent=1)
    # export F4 predicted-score picks (I2 core-sat) for engine
    rows = []
    for T, scmap in best_scores.items():
        te = x[(x["signal_date"] == T) & x["code"].isin(scmap)].copy()
        te["psc"] = te["code"].map(scmap)
        te["lv_rank"] = te["x8_risk"].rank()
        picks, cnt = [], {}
        for _, r0 in te.sort_values("lv_rank").iterrows():
            if len(picks) >= 14:
                break
            if cnt.get(r0["l1_bucket"], 0) >= 4:
                continue
            picks.append(r0["code"])
            cnt[r0["l1_bucket"]] = cnt.get(r0["l1_bucket"], 0) + 1
        sat, cnt2 = [], {}
        for _, r0 in te[~te["code"].isin(picks)].sort_values(
                "psc", ascending=False).iterrows():
            if len(sat) >= 6:
                break
            if cnt2.get(r0["l1_bucket"], 0) >= 2:
                continue
            sat.append(r0["code"])
            cnt2[r0["l1_bucket"]] = cnt2.get(r0["l1_bucket"], 0) + 1
        for c in picks + sat:
            rows.append({"arm": "F4PRED_I2", "month": str(T.date()),
                         "code": c})
    pd.DataFrame(rows).to_parquet(V5 / f"f4pred_picks_{pool}.parquet",
                                  index=False)
    log(f"{pool}: " + json.dumps(out["ladder"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""V5 P1 — future-STATE oracle ladder (contract CONTRACT_V5 P1, FROZEN).

O_state score (knows future STAGES, not returns):
  score_i = mean over future anchors {t+5,t+10,t+15,t+20} of
            (x1_rs + x4_expand)/2  -  x6_distrib
Noisy versions: score_rho = rho*z(score) + sqrt(1-rho^2)*noise, rho calibrated
per month so cross-sectional rank-IC(noisy, true) hits {0.02,0.05,0.10,0.20}.
Interfaces (SMOOTH top-4 sectors, entry-day tradability):
  I1 full-replace: top-20 by score (max 5/sector)
  I2 core-sat: 14 low-vol core (max 4/sector) + 6 satellites by score from
     liquidity-eligible non-core (max 2/sector extra)
  I3 veto: low-vol top-40 then drop the 20 with worst score
Outputs picks parquet per pool -> executed by audited V4.1 engine (E5 exit).
NO training here; pure oracle diagnostics."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "data/hsp_wm_v4"
V5 = ROOT / "data/hsp_wm_v5"
RHOS = {"ic02": 0.02, "ic05": 0.05, "ic10": 0.10, "ic20": 0.20}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["905", "1000"])
    args = ap.parse_args()
    pool = args.pool
    x = pd.read_parquet(OUT / "states_x_v4_r2.parquet")
    z = pd.read_parquet(OUT / "states_z_v4_r2.parquet")
    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "tradable_buy",
                                    f"member_{pool}_official"])
    for df in (x, z, grid):
        df["signal_date"] = pd.to_datetime(df["signal_date"])
    x = x[x["pool"] == pool]
    z = z[z["pool"] == pool]
    anchors = sorted(x["signal_date"].unique())
    aidx = {a: i for i, a in enumerate(anchors)}
    s = pd.Series(anchors)
    dec = [d for d in s.groupby(s.dt.to_period("M")).max()
           if pd.Timestamp("2021-01-01") <= d <= pd.Timestamp("2025-11-30")]
    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    dpos = {d: i for i, d in enumerate(days)}
    etrad = grid.rename(columns={"signal_date": "e"})[
        ["code", "e", "tradable_buy"]]

    # smooth sector rule (identical to engine's ewma3 = 3-anchor SMA of z1)
    z = z.sort_values(["l1_bucket", "signal_date"])
    z["ewma3"] = z.groupby("l1_bucket")["z1_trend"].transform(
        lambda s2: s2.rolling(3, 1).mean())
    fut = {}
    xs = x.set_index(["signal_date", "code"])
    for k in (1, 2, 3, 4):
        sh = x.copy()
        sh["prev_i"] = sh["signal_date"].map(aidx) - k
        sh = sh[sh["prev_i"] >= 0]
        sh["prev"] = sh["prev_i"].map({i: a for a, i in aidx.items()})
        fut[k] = sh.set_index(["prev", "code"])[
            ["x1_rs", "x4_expand", "x6_distrib"]]

    rows = []
    rng = np.random.default_rng(11)
    for T in dec:
        e = days[dpos[T] + 1]
        g = x[x["signal_date"] == T][["code", "l1_bucket", "x8_risk",
                                      "amt20"]].copy()
        et = etrad[etrad["e"] == e].set_index("code")["tradable_buy"]
        g["etrad"] = g["code"].map(et).fillna(False)
        g = g[g["etrad"]]
        zt = z[z["signal_date"] == T]
        zt = zt[zt["l1_bucket"] != "UNKNOWN"]
        top4 = list(zt.sort_values("ewma3", ascending=False)
                    ["l1_bucket"].head(4))
        g = g[g["l1_bucket"].isin(top4)]
        if len(g) < 30:
            continue
        # oracle state score
        sc = np.zeros(len(g))
        nvalid = np.zeros(len(g))
        for k in (1, 2, 3, 4):
            f = fut[k]
            for j, c in enumerate(g["code"]):
                try:
                    r0 = f.loc[(T, c)]
                except KeyError:
                    continue
                v = ((r0["x1_rs"] + r0["x4_expand"]) / 2 - r0["x6_distrib"])
                if np.isfinite(v):
                    sc[j] += v
                    nvalid[j] += 1
        g["o_state"] = np.where(nvalid > 0, sc / np.maximum(nvalid, 1), np.nan)
        g = g[g["o_state"].notna()].copy()
        g["lv_rank"] = g["x8_risk"].rank()
        zsc = (g["o_state"] - g["o_state"].mean()) / (g["o_state"].std() or 1)

        def sel(df, col, n, per, exclude=()):
            picks, cnt = [], {}
            for _, r0 in df.sort_values([col, "lv_rank"],
                                        ascending=[False, True]).iterrows():
                if len(picks) >= n:
                    break
                if r0["code"] in exclude or cnt.get(r0["l1_bucket"], 0) >= per:
                    continue
                picks.append(r0["code"])
                cnt[r0["l1_bucket"]] = cnt.get(r0["l1_bucket"], 0) + 1
            return picks

        def lv(df, n, per, exclude=()):
            picks, cnt = [], {}
            for _, r0 in df.sort_values("lv_rank").iterrows():
                if len(picks) >= n:
                    break
                if r0["code"] in exclude or cnt.get(r0["l1_bucket"], 0) >= per:
                    continue
                picks.append(r0["code"])
                cnt[r0["l1_bucket"]] = cnt.get(r0["l1_bucket"], 0) + 1
            return picks

        variants = {}
        variants["OSTATE_I1_full"] = sel(g, "o_state", 20, 5)
        core = lv(g, 14, 4)
        sat = sel(g[~g["code"].isin(core)], "o_state", 6, 2)
        variants["OSTATE_I2_coresat"] = core + sat
        cand40 = lv(g, 40, 10)
        g40 = g[g["code"].isin(cand40)]
        drop = sel(g40.assign(neg=-g40["o_state"]), "neg", 20, 99)
        variants["OSTATE_I3_veto"] = [c for c in cand40
                                      if c not in drop][:20]
        # noisy ladder on interface I2
        for tag, ictgt in RHOS.items():
            noise = rng.standard_normal(len(g))
            best_rho, best_err = 1.0, 9e9
            for rho in np.linspace(0.01, 0.95, 40):
                ns = rho * zsc.to_numpy() + np.sqrt(1 - rho * rho) * noise
                ic = pd.Series(ns, index=g.index).rank().corr(
                    g["o_state"].rank())
                if abs(ic - ictgt) < best_err:
                    best_err, best_rho = abs(ic - ictgt), rho
            ns = best_rho * zsc.to_numpy() + \
                np.sqrt(1 - best_rho ** 2) * noise
            g2 = g.assign(nscore=ns)
            core2 = lv(g2, 14, 4)
            sat2 = sel(g2[~g2["code"].isin(core2)], "nscore", 6, 2)
            variants[f"ONOISY_{tag}_I2"] = core2 + sat2
        for arm, picks in variants.items():
            for c in picks:
                rows.append({"arm": arm, "month": str(T.date()), "code": c})
    PK = pd.DataFrame(rows)
    PK.to_parquet(V5 / f"oracle_ladder_picks_{pool}.parquet", index=False)
    log(f"{pool}: {PK['arm'].nunique()} arms x "
        f"{PK['month'].nunique()} months written")
    return 0


if __name__ == "__main__":
    sys.exit(main())

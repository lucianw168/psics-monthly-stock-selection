#!/usr/bin/env python
"""V5.1 diagnostic — WHY does CSI500 fail? (no training; oracle-side tests)

Q1 TRANSLATION: does REALIZED future state map to returns at all?
   monthly rank-IC of realized innov / o_state / cur vs forward y_ex_idx@H20,
   per pool, on the I2 universe (top-4 smooth sectors, tradable).
   If even TRUE innov has ~0 or negative return-IC in 905, no predictor can
   succeed through the current "hotter future = buy" decoder.
Q2 REVERSAL: quintile portfolios by realized innov -> mean forward y_ex_idx
   (does Q5 'future-hottest' reverse in 905 but continue in 1000?).
Q3 EVENT SPARSITY: F5 event rates among members (limit-up close, lianban>=2,
   zhaban, LHB appearance, 5d) 905 vs 1000 - is the 打板 layer near-silent
   in mid-caps?
Q4 PERSISTENCE STRENGTH: IC(cur, forward y_ex) per pool (why A1 wins in 905).
Q5 CROWDING: among top-decile cur stocks, forward y_ex mean per pool
   (mean-reversion of already-hot states)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "data/hsp_wm_v4"
V5 = ROOT / "data/hsp_wm_v5"
RPT = ROOT / "reports/hsp_wm_v5"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    x = pd.read_parquet(OUT / "states_x_v4_r2.parquet")
    z = pd.read_parquet(OUT / "states_z_v4_r2.parquet")
    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "tradable_buy",
                                    "member_905_official",
                                    "member_1000_official"])
    ign = pd.read_parquet(V5 / "ignition_stock_day.parquet")
    lhb = pd.read_parquet(V5 / "lhb_stock_day.parquet")
    for df in (x, z, grid, ign, lhb):
        df["signal_date"] = pd.to_datetime(df["signal_date"])
    out = {}
    for pool in ("905", "1000"):
        xp = x[x["pool"] == pool].copy()
        zp = z[z["pool"] == pool].copy()
        L = pd.read_parquet(OUT / f"labels_v4_r2_{pool}.parquet")
        L["signal_date"] = pd.to_datetime(L["anchor"])
        L20 = L[L["H"] == 20][["signal_date", "code", "y_ex_idx", "y_mfe",
                               "return_valid"]]
        anchors = sorted(xp["signal_date"].unique())
        aidx = {a: i for i, a in enumerate(anchors)}
        inv = {i: a for a, i in aidx.items()}
        sc = np.zeros(len(xp))
        nv = np.zeros(len(xp))
        for k in (1, 2, 3, 4):
            sh = xp[["signal_date", "code", "x1_rs", "x4_expand",
                     "x6_distrib"]].copy()
            sh["pi"] = sh["signal_date"].map(aidx) - k
            sh = sh[sh["pi"] >= 0]
            sh["prev"] = sh["pi"].map(inv)
            val = ((sh["x1_rs"] + sh["x4_expand"]) / 2
                   - sh["x6_distrib"]).to_numpy()
            tmp = pd.Series(val, index=pd.MultiIndex.from_frame(
                sh[["prev", "code"]]))
            al = tmp.reindex(pd.MultiIndex.from_frame(
                xp[["signal_date", "code"]]))
            good = al.notna().to_numpy()
            sc[good] += al[good].to_numpy()
            nv[good] += 1
        xp["o_state"] = np.where(nv > 0, sc / np.maximum(nv, 1), np.nan)
        xp["cur"] = (xp["x1_rs"] + xp["x4_expand"]) / 2 - xp["x6_distrib"]
        xp["innov"] = xp["o_state"] - xp["cur"]
        xp = xp.merge(L20, on=["signal_date", "code"], how="left")
        zp = zp.sort_values(["l1_bucket", "signal_date"])
        zp["ewma3"] = zp.groupby("l1_bucket")["z1_trend"].transform(
            lambda s: s.rolling(3, 1).mean())
        s = pd.Series(anchors)
        dec = [d for d in s.groupby(s.dt.to_period("M")).max()
               if pd.Timestamp("2021-01-01") <= d
               <= pd.Timestamp("2025-11-30")]
        rows = []
        q5rows = []
        for T in dec:
            zt = zp[(zp["signal_date"] == T)
                    & (zp["l1_bucket"] != "UNKNOWN")]
            top4 = list(zt.sort_values("ewma3", ascending=False)
                        ["l1_bucket"].head(4))
            te = xp[(xp["signal_date"] == T) & xp["l1_bucket"].isin(top4)
                    & xp["tradable_buy"] & xp["return_valid"]
                    & xp["innov"].notna()]
            if len(te) < 30:
                continue
            r = {}
            for src in ("innov", "o_state", "cur"):
                r[f"ic_{src}"] = float(te[src].rank().corr(
                    te["y_ex_idx"].rank()))
            r["ic_innov_tp"] = float(te["innov"].rank().corr(
                (te["y_mfe"] >= 0.10).astype(float).rank()))
            rows.append(r)
            q = pd.qcut(te["innov"], 5, labels=False, duplicates="drop")
            for qi in range(5):
                q5rows.append({"q": qi, "ret": float(
                    te.loc[q == qi, "y_ex_idx"].mean())})
            hot = te[te["cur"] >= te["cur"].quantile(0.9)]
            q5rows.append({"q": "hot_cur_top10", "ret": float(
                hot["y_ex_idx"].mean())})
        R = pd.DataFrame(rows)
        Q = pd.DataFrame(q5rows).groupby("q")["ret"].mean()
        # event sparsity among members
        mem = grid[grid[f"member_{pool}_official"]][["code", "signal_date"]]
        ig = mem.merge(ign, on=["code", "signal_date"], how="left")
        lh = mem.merge(lhb, on=["code", "signal_date"], how="left")
        out[pool] = {
            "Q1_translation_ic": {c: round(float(R[c].mean()), 4)
                                  for c in R.columns},
            "Q2_innov_quintile_fwd_ex": {str(k): round(float(v), 4)
                                         for k, v in Q.items()},
            "Q3_event_rates_per_stockday": {
                "limitup_close": round(float((ig["lianban"] >= 1).mean()), 5),
                "lianban_ge2": round(float((ig["lianban"] >= 2).mean()), 5),
                "zhaban": round(float(ig["zhaban"].fillna(0).astype(bool)
                                      .mean()), 5),
                "lhb_appearance": round(float(lh["lhb_records"].notna()
                                              .mean()), 5)},
            "n_months": len(R)}
        log(f"{pool}: {json.dumps(out[pool]['Q1_translation_ic'])}")
    json.dump(out, open(RPT / "diag905_verdict.json", "w"), indent=1)
    log("diag done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

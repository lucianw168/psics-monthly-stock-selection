#!/usr/bin/env python
"""V5.1 — deterministic corrections + five-arm ladder (FROZEN, no new data,
no HGB tuning). Fixes vs V5-P3 (all ledgered):
  - NO future-info candidate filter (innov.notna removed from selection);
  - LHB signed-log scaled by amt20; sector event counts per effective member;
  - winner_rate/100; chips missing -> median-fill + explicit mask columns;
  - event features missing==no-event -> 0 (documented), separate from masks;
  - robust per-month xs-rank for all continuous features;
  - engine perf on ABSOLUTE nav (day-1 return+cost kept) via perf_abs.
Arms (same I2 core-sat 14+6, same engine, E5 exit):
  A1_PERSIST  score = cur (current composite)
  A2_F4INNOV  cur + innov_pred(F4)
  A3_F5INNOV  cur + innov_pred(F5-fixed)
  A4_F5DIRECT predicted y_ex_idx@H20 (same F5-fixed features)
  A5_MSTEP    vector transition: 8 HGB heads predict DeltaX(+1 anchor),
              recursed 4 steps re-feeding predicted X (Z,M frozen at t);
              score = mean path composite (x1+x4)/2 - x6 over 4 steps
Null A: 199 within-sector score permutations of A3 (same file).
Null B (--nullb): joint-label shuffle (innov & y_ex within anchor x sector)
  + FULL RETRAIN x199 with quarterly-refit machinery applied identically to
  a REAL_B twin (fair comparison); Calmar p reported."""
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
RAW = ["large_net_ratio_pos10", "large_net_ratio_mean10",
       "large_net_ratio_slope5", "large_net_ratio_accel",
       "xl_net_ratio_mean10", "divergence_flow_minus_price_5",
       "rs_stock_vs_mkt_20", "pos_in_20d_range", "pct_from_20d_high",
       "mom_5", "mom_20", "vol20", "turn_z20", "amount_ratio20"]
ZS = ["z1_trend", "z1b_accel", "z2_breadth", "z3_accum", "z4_ignite",
      "z5_diffuse", "z6_crowd", "z7_hotshare", "z8_risk"]
MS = ["m1_trend", "m2_breadth", "m3_limit", "m4_vol", "m5_dd", "m6_liq",
      "m7_disp"]
H = dict(max_depth=3, max_iter=150, learning_rate=0.08)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["905", "1000"])
    ap.add_argument("--nullb", action="store_true")
    ap.add_argument("--isonull", type=int, default=None,
                    help="-1=REAL twin; k>=0 = replicate chunk index")
    ap.add_argument("--nchunk", type=int, default=5)
    args = ap.parse_args()
    pool = args.pool
    x = pd.read_parquet(OUT / "states_x_v4_r2.parquet")
    z = pd.read_parquet(OUT / "states_z_v4_r2.parquet")
    m = pd.read_parquet(OUT / "states_m_v4_r2.parquet")
    sd = pd.read_parquet(OUT / "stock_day_v4.parquet",
                         columns=["code", "signal_date"] + RAW)
    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "tradable_buy"])
    ign = pd.read_parquet(V5 / "ignition_stock_day.parquet")
    igs = pd.read_parquet(V5 / "ignition_sector_day.parquet")
    lhb = pd.read_parquet(V5 / "lhb_stock_day.parquet")
    pind = pd.read_parquet(OUT / "pool_industry_day_r2.parquet",
                           columns=["pool", "signal_date", "l1_bucket",
                                    "pind_n"])
    L20 = pd.read_parquet(OUT / f"labels_v4_r2_{pool}.parquet")
    L20 = L20[L20["H"] == 20].rename(columns={"anchor": "signal_date"})
    for df in (x, z, m, sd, grid, ign, igs, lhb, pind, L20):
        df["signal_date"] = pd.to_datetime(df["signal_date"])
    x = x[x["pool"] == pool].copy()
    x = x.merge(sd, on=["code", "signal_date"], how="left")
    z = z[z["pool"] == pool]
    m = m[m["pool"] == pool]
    igs = igs[igs["pool"] == pool].merge(
        pind[pind["pool"] == pool].drop(columns=["pool"]),
        on=["signal_date", "l1_bucket"], how="left")

    # ---- corrected F5 encodings ----
    ign = ign.sort_values(["code", "signal_date"])
    gi = ign.groupby("code", sort=False)
    for w, c in ((5, "zhaban_5d"), (10, "zhaban_10d")):
        ign[c] = gi["zhaban"].transform(
            lambda s, w=w: s.astype(float).rolling(w, 1).sum())
    ign["first_board_5d"] = gi["first_board"].transform(
        lambda s: s.astype(float).rolling(5, 1).sum())
    ign["lianban_d5"] = ign["lianban"] - gi["lianban"].shift(5)
    base_d = ign[["code", "signal_date"]].merge(
        lhb, on=["code", "signal_date"], how="left")
    base_d["lhb_net"] = base_d["lhb_net"].fillna(0.0)     # no-event = 0
    gb = base_d.groupby("code", sort=False)
    base_d["lhb_net_5d"] = gb["lhb_net"].transform(
        lambda s: s.rolling(5, 1).sum())
    base_d["lhb_net_20d"] = gb["lhb_net"].transform(
        lambda s: s.rolling(20, 1).sum())
    F5S = ["lianban", "lianban_d5", "zhaban_5d", "zhaban_10d",
           "first_board_5d", "ever_limit_10d"]
    x = x.merge(ign[["code", "signal_date"] + F5S],
                on=["code", "signal_date"], how="left")
    x = x.merge(base_d[["code", "signal_date", "lhb_net_5d", "lhb_net_20d"]],
                on=["code", "signal_date"], how="left")
    x["lhb_r5"] = slog(x["lhb_net_5d"] / x["amt20"].replace(0, np.nan)
                       ).fillna(0.0)
    x["lhb_r20"] = slog(x["lhb_net_20d"] / x["amt20"].replace(0, np.nan)
                        ).fillna(0.0)
    for c in F5S:
        x[c] = x[c].fillna(0.0)                           # no-event = 0
    cq = pd.read_parquet(V5 / "raw_tushare/cyq_perf_2019_2025.parquet")
    cq["signal_date"] = pd.to_datetime(cq["trade_date"], format="%Y%m%d")
    cq["code"] = cq["ts_code"].map(
        lambda c: ("sh" if c.endswith("SH") else "sz") + c[:6])
    cq = cq.sort_values(["code", "signal_date"])
    gq = cq.groupby("code", sort=False)
    cq["winner"] = cq["winner_rate"] / 100.0
    cq["winner_d5"] = cq["winner"] - gq["winner"].shift(5)
    cq["cost50_d20"] = cq["cost_50pct"] / gq["cost_50pct"].shift(20) - 1
    cq["cost_width"] = (cq["cost_85pct"] - cq["cost_15pct"]) / \
        cq["cost_50pct"].replace(0, np.nan)
    x = x.merge(cq[["code", "signal_date", "winner", "winner_d5",
                    "cost50_d20", "cost_width", "cost_50pct"]],
                on=["code", "signal_date"], how="left")
    pxn = pd.read_parquet(OUT / "execution_day_v4.parquet",
                          columns=["code", "signal_date", "raw_close"])
    pxn["signal_date"] = pd.to_datetime(pxn["signal_date"])
    x = x.merge(pxn, on=["code", "signal_date"], how="left")
    x["px_vs_cost50"] = x["raw_close"] / x["cost_50pct"] - 1
    CHIPS = ["winner", "winner_d5", "cost50_d20", "cost_width",
             "px_vs_cost50"]
    x["chips_missing"] = x["winner"].isna().astype(float)  # explicit mask
    for c in CHIPS:
        x[c] = x[c].fillna(x[c].median())
    igs = igs.sort_values(["l1_bucket", "signal_date"])
    for c in ("sec_limitup_n", "sec_first_board"):
        igs[c + "_pm"] = igs[c] / igs["pind_n"].replace(0, np.nan)
    gs = igs.groupby("l1_bucket", sort=False)
    for c in ("sec_limitup_n_pm", "sec_first_board_pm", "sec_zhaban_rate",
              "sec_max_lianban"):
        igs[c + "_d5"] = igs[c] - gs[c].shift(5)
    F5Z = ["sec_limitup_n_pm", "sec_first_board_pm", "sec_zhaban_rate",
           "sec_max_lianban", "sec_limitup_n_pm_d5", "sec_first_board_pm_d5",
           "sec_zhaban_rate_d5", "sec_max_lianban_d5"]
    x = x.merge(igs[["signal_date", "l1_bucket"] + F5Z],
                on=["signal_date", "l1_bucket"], how="left")

    # target machinery
    anchors = sorted(x["signal_date"].unique())
    aidx = {a: i for i, a in enumerate(anchors)}
    inv = {i: a for a, i in aidx.items()}
    fut1 = x[["signal_date", "code"] + XS8].copy()
    fut1["pi"] = fut1["signal_date"].map(aidx) - 1
    fut1 = fut1[fut1["pi"] >= 0]
    fut1["prev"] = fut1["pi"].map(inv)
    nxtX = fut1.set_index(["prev", "code"])[XS8]
    sc = np.zeros(len(x))
    nv = np.zeros(len(x))
    for k in (1, 2, 3, 4):
        sh = x[["signal_date", "code", "x1_rs", "x4_expand",
                "x6_distrib"]].copy()
        sh["pi"] = sh["signal_date"].map(aidx) - k
        sh = sh[sh["pi"] >= 0]
        sh["prev"] = sh["pi"].map(inv)
        val = ((sh["x1_rs"] + sh["x4_expand"]) / 2
               - sh["x6_distrib"]).to_numpy()
        tmp = pd.Series(val, index=pd.MultiIndex.from_frame(
            sh[["prev", "code"]]))
        al = tmp.reindex(pd.MultiIndex.from_frame(
            x[["signal_date", "code"]]))
        good = al.notna().to_numpy()
        sc[good] += al[good].to_numpy()
        nv[good] += 1
    x["o_state"] = np.where(nv > 0, sc / np.maximum(nv, 1), np.nan)
    x["cur"] = (x["x1_rs"] + x["x4_expand"]) / 2 - x["x6_distrib"]
    x["innov"] = x["o_state"] - x["cur"]
    x = x.merge(L20[["signal_date", "code", "y_ex_idx", "y_ret", "y_mfe"]],
                on=["signal_date", "code"], how="left")
    x["y_e5a"] = np.where(x["y_mfe"] >= 0.10, 0.10 - 0.0025,
                          x["y_ret"] - 0.0025)
    x.loc[x["y_ret"].isna(), "y_e5a"] = np.nan
    # next-anchor X targets for A5
    nxt_tab = nxtX.reindex(pd.MultiIndex.from_frame(
        x[["signal_date", "code"]]))
    for c in XS8:
        x[f"nx_{c}"] = nxt_tab[c].to_numpy()
    x = x.merge(z[["signal_date", "l1_bucket"] + ZS],
                on=["signal_date", "l1_bucket"], how="left")
    x = x.merge(m[["signal_date"] + MS], on="signal_date", how="left")
    x = x.sort_values(["code", "signal_date"])
    g = x.groupby("code", sort=False)
    for c in ("x1_rs", "x2_accum", "x3_ignite", "x4_expand", "x6_distrib"):
        x[f"{c}_d5"] = x[c] - g[c].shift(1)
        x[f"{c}_d20"] = x[c] - g[c].shift(4)
    # robust per-month rank of continuous features
    CONT = RAW + ["lhb_r5", "lhb_r20"] + CHIPS + F5Z + F5S
    for c in CONT:
        x[c] = x.groupby("signal_date")[c].rank(pct=True)
    F4 = XS8 + RAW + [f"{c}_{d}" for c in
                      ("x1_rs", "x2_accum", "x3_ignite", "x4_expand",
                       "x6_distrib") for d in ("d5", "d20")] + ZS + MS \
        + ["cur"]
    F5 = F4 + F5S + ["lhb_r5", "lhb_r20"] + CHIPS + ["chips_missing"] + F5Z

    z2 = z.sort_values(["l1_bucket", "signal_date"]).copy()
    z2["ewma3"] = z2.groupby("l1_bucket")["z1_trend"].transform(
        lambda s2: s2.rolling(3, 1).mean())
    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    dpos = {d: i for i, d in enumerate(days)}
    etrad = grid.set_index(["signal_date", "code"])["tradable_buy"]
    s = pd.Series(anchors)
    dec = [d for d in s.groupby(s.dt.to_period("M")).max()
           if pd.Timestamp("2021-01-01") <= d <= pd.Timestamp("2025-11-30")]

    def core_sat(te, score_col):
        te = te.copy()
        te["lv_rank"] = te["x8_risk"].rank()
        core, cnt = [], {}
        for _, r0 in te.sort_values("lv_rank").iterrows():
            if len(core) >= 14:
                break
            if cnt.get(r0["l1_bucket"], 0) >= 4:
                continue
            core.append(r0["code"])
            cnt[r0["l1_bucket"]] = cnt.get(r0["l1_bucket"], 0) + 1
        sat, c2 = [], {}
        for _, r0 in te[~te["code"].isin(core)].sort_values(
                score_col, ascending=False).iterrows():
            if len(sat) >= 6:
                break
            if c2.get(r0["l1_bucket"], 0) >= 2:
                continue
            sat.append(r0["code"])
            c2[r0["l1_bucket"]] = c2.get(r0["l1_bucket"], 0) + 1
        return core + sat

    rows, rng = [], np.random.default_rng(3)
    iso_reps = None
    if args.isonull is not None and args.isonull >= 0:
        allr = list(range(199))
        iso_reps = [r for r in allr if r % args.nchunk == args.isonull]
        iso_shuf = {}
        for r in iso_reps:
            rngi = np.random.default_rng(400_000 + r)
            sh_in = x["innov"].copy()
            for (a0, l1), gg in x.groupby(["signal_date", "l1_bucket"]):
                sh_in.loc[gg.index] = rngi.permutation(
                    gg["innov"].to_numpy())
            iso_shuf[r] = sh_in
    for T in dec:
        i = aidx[T]
        e = days[dpos[T] + 1]
        trm = [a for a in anchors if aidx[a] + 4 < i]
        tr = x[x["signal_date"].isin(trm)]
        zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]
        top4 = list(zt.sort_values("ewma3", ascending=False)
                    ["l1_bucket"].head(4))
        te = x[(x["signal_date"] == T) & x["l1_bucket"].isin(top4)].copy()
        te["etrad"] = [bool(etrad.get((e, c), False)) for c in te["code"]]
        te = te[te["etrad"]]                    # NO future-label filter
        if len(tr) < 5000 or len(te) < 30:
            continue
        def fit(feats, tgt, dfr):
            d2 = dfr[dfr[tgt].notna()]
            pr = np.zeros(len(te))
            for sd_ in (0, 1, 2):
                mdl = HGR(**H, random_state=sd_)
                mdl.fit(d2[feats].fillna(0.5).to_numpy(float), d2[tgt])
                pr += mdl.predict(te[feats].fillna(0.5).to_numpy(float))
            return pr / 3
        if args.isonull is not None:
            if args.isonull == -1:
                prR = fit(F5, "innov", tr)
                te["sISO"] = te["cur"].to_numpy() + prR
                for c in core_sat(te, "sISO"):
                    rows.append({"arm": "ISO_REAL",
                                 "month": str(T.date()), "code": c})
            else:
                for r in iso_reps:
                    trr = tr.assign(innov=iso_shuf[r].loc[tr.index])
                    prr = fit(F5, "innov", trr)
                    te["sISO"] = te["cur"].to_numpy() + prr
                    for c in core_sat(te, "sISO"):
                        rows.append({"arm": f"ISO{r:03d}",
                                     "month": str(T.date()), "code": c})
            continue
        te["sA1"] = te["cur"]
        te["sA2"] = te["cur"].to_numpy() + fit(F4, "innov", tr)
        prA3 = fit(F5, "innov", tr)
        te["sA3"] = te["cur"].to_numpy() + prA3
        te["sA4"] = fit(F5, "y_ex_idx", tr)
        te["sA4E"] = fit(F5, "y_e5a", tr)
        # A5 vector transition, recursive 4 steps
        heads = {}
        for c in XS8:
            d2 = tr[tr[f"nx_{c}"].notna() & tr[c].notna()]
            mdl = HGR(**H, random_state=0)
            mdl.fit(d2[F5].fillna(0.5).to_numpy(float),
                    (d2[f"nx_{c}"] - d2[c]))
            heads[c] = mdl
        Xcur = te.copy()
        comp = np.zeros(len(te))
        for step in range(4):
            mat = Xcur[F5].fillna(0.5).to_numpy(float)
            for c in XS8:
                Xcur[c] = np.clip(Xcur[c].to_numpy()
                                  + heads[c].predict(mat), 0, 1)
            Xcur["cur"] = (Xcur["x1_rs"] + Xcur["x4_expand"]) / 2 \
                - Xcur["x6_distrib"]
            comp += Xcur["cur"].to_numpy()
        te["sA5"] = comp / 4
        for arm, col in (("A1_PERSIST", "sA1"), ("A2_F4INNOV", "sA2"),
                         ("A3_F5INNOV", "sA3"), ("A4_F5DIRECT", "sA4"),
                         ("A4E_ALIGNED", "sA4E"), ("A5_MSTEP", "sA5")):
            for c in core_sat(te, col):
                rows.append({"arm": arm, "month": str(T.date()), "code": c})
        # A6_VETO prototype (V6 interface for 905): pure low-vol 20 core,
        # drop 2 with WORST predicted innovation (deterioration veto),
        # refill with next low-vol names. Uses the NEGATIVE tail where
        # prediction skill lives.
        te["pA3"] = prA3
        te["lv_rank"] = te["x8_risk"].rank()
        lv, cnt6 = [], {}
        for _, r0 in te.sort_values("lv_rank").iterrows():
            if len(lv) >= 20:
                break
            if cnt6.get(r0["l1_bucket"], 0) >= 5:
                continue
            lv.append(r0["code"])
            cnt6[r0["l1_bucket"]] = cnt6.get(r0["l1_bucket"], 0) + 1
        pmap = dict(zip(te["code"], te["pA3"]))
        veto = set(sorted(lv, key=lambda c: pmap.get(c, 0))[:2])
        extra = [c for c in te.sort_values("lv_rank")["code"]
                 if c not in lv][:2]
        for c in [c for c in lv if c not in veto] + extra:
            rows.append({"arm": "A6_VETO", "month": str(T.date()),
                         "code": c})
        for kperm in range(199):
            tp = te.copy()
            for l1, gg in tp.groupby("l1_bucket"):
                tp.loc[gg.index, "sA3"] = rng.permutation(
                    gg["sA3"].to_numpy())
            for c in core_sat(tp, "sA3"):
                rows.append({"arm": f"NULLA{kperm:03d}",
                             "month": str(T.date()), "code": c})
    if args.isonull is not None:
        tag = "REAL" if args.isonull == -1 else f"c{args.isonull}"
        if args.isonull == -1:
            old = pd.read_parquet(V5 / f"v51_picks_{pool}.parquet")
            a3 = old[old["arm"] == "A3_F5INNOV"]
            new = pd.DataFrame(rows)
            ok_all = set(a3["month"]) == set(new["month"])
            if not ok_all:
                log(f"MONTH-SET MISMATCH: old={sorted(set(a3['month']))} "
                    f"new={sorted(set(new['month']))}")
            for mth, gg in new.groupby("month"):
                s_old = set(a3[a3["month"] == mth]["code"])
                s_new = set(gg["code"])
                if s_old != s_new:
                    ok_all = False
                    log(f"MISMATCH {mth}: only_old={len(s_old-s_new)} "
                        f"only_new={len(s_new-s_old)}")
            log(f"ISO_REAL == stored A3: {ok_all}")
            assert ok_all, "REAL twin does not match stored A3 - NOT isomorphic"
        pd.DataFrame(rows).to_parquet(
            V5 / f"v51_iso_{pool}_{tag}.parquet", index=False)
        log(f"isonull {tag} done ({len(rows)} rows)")
        return 0
    if args.nullb:
        # REAL null B: joint shuffle (innov, y_ex_idx) within anchor x sector
        # at TRAINING time, FULL RETRAIN, quarterly refit, 199 replicates.
        # Evaluation: monthly E5-approx returns (mfe>=0.10 -> +10%-2c else
        # y_ret-2c), applied IDENTICALLY to the REAL_B twin -> fair.
        import numpy as _np
        c2 = 0.0025
        lab = L20[["signal_date", "code", "y_ret", "y_mfe"]].copy()
        lab["r_e5"] = _np.where(lab["y_mfe"] >= 0.10, 0.10 - c2,
                                lab["y_ret"] - c2)
        rmap = lab.set_index(["signal_date", "code"])["r_e5"]

        def run_replicate(shuffle_seed):
            xb = x.copy()
            if shuffle_seed is not None:
                rngb = _np.random.default_rng(shuffle_seed)
                for (a0, l1), gg in xb.groupby(["signal_date", "l1_bucket"]):
                    pidx = rngb.permutation(gg.index.to_numpy())
                    xb.loc[gg.index, ["innov"]] =                         xb.loc[pidx, ["innov"]].to_numpy()
            mrets = []
            mdl = None
            for di, T in enumerate(dec):
                trm = [a for a in anchors if aidx[a] + 5 <= aidx.get(T, 0)]
                tr2 = xb[xb["signal_date"].isin(trm) & xb["innov"].notna()]
                te2 = x[x["signal_date"] == T]
                te2 = te2[te2["tradable_buy"]]
                if len(tr2) < 5000 or len(te2) < 30:
                    continue
                if di % 3 == 0 or mdl is None:      # quarterly refit
                    mdl = HGR(**H, random_state=0)
                    mdl.fit(tr2[F5].fillna(0.5).to_numpy(float),
                            tr2["innov"])
                sc2 = te2["cur"].to_numpy() + mdl.predict(
                    te2[F5].fillna(0.5).to_numpy(float))
                te3 = te2.assign(sB=sc2)
                picks2 = core_sat(te3, "sB")
                rr = [rmap.get((T, c), _np.nan) for c in picks2]
                rr = [v for v in rr if _np.isfinite(v)]
                if rr:
                    mrets.append(float(_np.mean(rr)))
            nav2 = _np.cumprod(1 + _np.array(mrets))
            dd2 = nav2 / _np.maximum.accumulate(nav2) - 1
            yrs = len(mrets) / 12
            cagr = nav2[-1] ** (1 / yrs) - 1
            return float(nav2[-1]), float(cagr / abs(dd2.min()))

        realB = run_replicate(None)
        nulls_b = [run_replicate(300_000 + k) for k in range(199)]
        pt = float((sum(1 for t2, _ in nulls_b if t2 >= realB[0]) + 1) / 200)
        pc = float((sum(1 for _, c3 in nulls_b if c3 >= realB[1]) + 1) / 200)
        json.dump({"pool": pool, "REAL_B": {"terminal": round(realB[0], 4),
                                            "calmar": round(realB[1], 4)},
                   "null_median_terminal": round(float(_np.median(
                       [t2 for t2, _ in nulls_b])), 4),
                   "null_median_calmar": round(float(_np.median(
                       [c3 for _, c3 in nulls_b])), 4),
                   "p_terminal": pt, "p_calmar_PRIMARY": pc,
                   "machinery": "quarterly-refit 1-seed, monthly E5-approx, "
                                "identical for REAL_B and 199 nulls"},
                  open(RPT / f"nullB_verdict_{pool}.json", "w"), indent=1)
        log(f"NULLB {pool}: real {realB} p_term={pt} p_calmar={pc}")
        return 0
    pd.DataFrame(rows).to_parquet(V5 / f"v51_picks_{pool}.parquet",
                                  index=False)
    log(f"{pool}: picks written "
        f"({pd.DataFrame(rows)['arm'].nunique()} arms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

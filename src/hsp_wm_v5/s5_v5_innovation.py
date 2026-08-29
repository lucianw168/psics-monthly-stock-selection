#!/usr/bin/env python
"""V5 P3 — innovation-targeted world-model optimization (FROZEN spec).

Target: innov = o_state - cur  (the valuable, orthogonal part;
        o_state = future 4-anchor composite, cur = current composite).
New F5 information (the previously missing 打板 layer):
  ignition:  lianban, d(lianban,5d), zhaban_5d/10d, first_board_5d,
             locked_seal_5d, ever_limit_10d
  LHB:       lhb_net_5d/20d (scaled by amt20), lhb_records_20d,
             days_since_lhb (capped 60)
  chips:     winner_rate, px/cost_50pct-1, (cost_85-cost_15)/cost_50,
             d5(winner_rate), d20(cost_50)
  sector:    sec_limitup_n, sec_max_lianban, sec_first_board,
             sec_zhaban_rate + their 5d changes (pool-specific)
Arms (all reported, no cherry-pick):
  M1 innov-direct on F4+F5 | M2 o_state on F4+F5 (implied innov = pred-cur)
  M3 innov-direct on F4 only (ablation: value of the new data)
Learner frozen: HGB depth3/iter150/lr0.08, seeds {0,1,2} averaged.
Metric: monthly rank-IC(pred innov, realized innov) on I2 universe; bar 0.05.
Engine export: M1 score = cur + innov_pred -> I2 core-sat picks parquet."""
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
    ign = pd.read_parquet(V5 / "ignition_stock_day.parquet")
    igs = pd.read_parquet(V5 / "ignition_sector_day.parquet")
    lhb = pd.read_parquet(V5 / "lhb_stock_day.parquet")
    for df in (x, z, m, sd, grid, ign, igs, lhb):
        df["signal_date"] = pd.to_datetime(df["signal_date"])
    x = x[x["pool"] == pool].copy()
    x = x.merge(sd, on=["code", "signal_date"], how="left")
    z = z[z["pool"] == pool]
    m = m[m["pool"] == pool]
    igs = igs[igs["pool"] == pool]

    # ---- daily rolling F5 stock features -> sampled at anchors ----
    ign = ign.sort_values(["code", "signal_date"])
    gi = ign.groupby("code", sort=False)
    ign["zhaban_5d"] = gi["zhaban"].transform(
        lambda s: s.astype(float).rolling(5, 1).sum())
    ign["zhaban_10d"] = gi["zhaban"].transform(
        lambda s: s.astype(float).rolling(10, 1).sum())
    ign["first_board_5d"] = gi["first_board"].transform(
        lambda s: s.astype(float).rolling(5, 1).sum())
    ign["locked_seal_5d"] = gi["locked_seal"].transform(
        lambda s: s.astype(float).rolling(5, 1).sum())
    ign["lianban_l5"] = gi["lianban"].shift(5)
    ign["lianban_d5"] = ign["lianban"] - ign["lianban_l5"]
    lhb = lhb.sort_values(["code", "signal_date"])
    # merge lhb onto ignition daily grid (all trading days per code)
    base_d = ign[["code", "signal_date"]].merge(
        lhb, on=["code", "signal_date"], how="left")
    base_d["lhb_net"] = base_d["lhb_net"].fillna(0.0)
    base_d["lhb_rec"] = base_d["lhb_records"].fillna(0.0)
    gb = base_d.groupby("code", sort=False)
    base_d["lhb_net_5d"] = gb["lhb_net"].transform(
        lambda s: s.rolling(5, 1).sum())
    base_d["lhb_net_20d"] = gb["lhb_net"].transform(
        lambda s: s.rolling(20, 1).sum())
    base_d["lhb_records_20d"] = gb["lhb_rec"].transform(
        lambda s: s.rolling(20, 1).sum())
    on_lhb = base_d["lhb_rec"] > 0
    last_d = base_d["signal_date"].where(on_lhb)
    base_d["_last_lhb"] = last_d.groupby(base_d["code"]).ffill()
    base_d["days_since_lhb"] = (
        (base_d["signal_date"] - base_d["_last_lhb"]).dt.days
        .clip(upper=60).fillna(60))
    F5S = ["lianban", "lianban_d5", "zhaban_5d", "zhaban_10d",
           "first_board_5d", "locked_seal_5d", "ever_limit_10d"]
    F5L = ["lhb_net_5d", "lhb_net_20d", "lhb_records_20d", "days_since_lhb"]
    x = x.merge(ign[["code", "signal_date"] + F5S],
                on=["code", "signal_date"], how="left")
    x = x.merge(base_d[["code", "signal_date"] + F5L],
                on=["code", "signal_date"], how="left")
    # chips
    F5C = []
    cyq_p = V5 / "raw_tushare/cyq_perf_2019_2025.parquet"
    if cyq_p.exists():
        cq = pd.read_parquet(cyq_p)
        cq["signal_date"] = pd.to_datetime(cq["trade_date"], format="%Y%m%d")
        cq["code"] = cq["ts_code"].map(
            lambda c: ("sh" if c.endswith("SH") else "sz") + c[:6])
        cq = cq.sort_values(["code", "signal_date"])
        gq = cq.groupby("code", sort=False)
        cq["winner_d5"] = cq["winner_rate"] - gq["winner_rate"].shift(5)
        cq["cost50_d20"] = cq["cost_50pct"] / gq["cost_50pct"].shift(20) - 1
        cq["cost_width"] = (cq["cost_85pct"] - cq["cost_15pct"]) / \
            cq["cost_50pct"].replace(0, np.nan)
        keep = ["code", "signal_date", "winner_rate", "cost_50pct",
                "cost_width", "winner_d5", "cost50_d20"]
        x = x.merge(cq[keep], on=["code", "signal_date"], how="left")
        px_now = pd.read_parquet(OUT / "execution_day_v4.parquet",
                                 columns=["code", "signal_date", "raw_close"])
        px_now["signal_date"] = pd.to_datetime(px_now["signal_date"])
        x = x.merge(px_now, on=["code", "signal_date"], how="left")
        x["px_vs_cost50"] = x["raw_close"] / x["cost_50pct"] - 1
        F5C = ["winner_rate", "cost_width", "winner_d5", "cost50_d20",
               "px_vs_cost50"]
    # sector ignition (pool-specific) + 5d changes
    igs = igs.sort_values(["l1_bucket", "signal_date"])
    gs = igs.groupby("l1_bucket", sort=False)
    for c in ("sec_limitup_n", "sec_first_board", "sec_zhaban_rate",
              "sec_max_lianban"):
        igs[f"{c}_d5"] = igs[c] - gs[c].shift(5)
    F5Z = ["sec_limitup_n", "sec_max_lianban", "sec_first_board",
           "sec_zhaban_rate", "sec_limitup_n_d5", "sec_first_board_d5",
           "sec_zhaban_rate_d5", "sec_max_lianban_d5"]
    x = x.merge(igs[["signal_date", "l1_bucket"] + F5Z],
                on=["signal_date", "l1_bucket"], how="left")

    # ---- target ----
    anchors = sorted(x["signal_date"].unique())
    aidx = {a: i for i, a in enumerate(anchors)}
    inv = {i: a for a, i in aidx.items()}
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

    # history lags (from info ladder F2) + sector/market context
    x = x.sort_values(["code", "signal_date"])
    g = x.groupby("code", sort=False)
    for c in ("x1_rs", "x2_accum", "x3_ignite", "x4_expand", "x6_distrib"):
        x[f"{c}_l5"] = g[c].shift(1)
        x[f"{c}_d5"] = x[c] - x[f"{c}_l5"]
        x[f"{c}_l20"] = g[c].shift(4)
        x[f"{c}_d20"] = x[c] - x[f"{c}_l20"]
    x = x.merge(z[["signal_date", "l1_bucket"] + ZS],
                on=["signal_date", "l1_bucket"], how="left")
    x = x.merge(m[["signal_date"] + MS], on="signal_date", how="left")
    z2 = z.sort_values(["l1_bucket", "signal_date"]).copy()
    z2["ewma3"] = z2.groupby("l1_bucket")["z1_trend"].transform(
        lambda s2: s2.rolling(3, 1).mean())

    F4 = XS8 + RAW + [f"{c}_{t}" for c in
                      ("x1_rs", "x2_accum", "x3_ignite", "x4_expand",
                       "x6_distrib") for t in ("l5", "d5", "l20", "d20")] \
        + ZS + MS + ["cur"]
    F5 = F4 + F5S + F5L + F5C + F5Z
    LEV = {"M1_innov_F5": (F5, "innov"), "M2_ostate_F5": (F5, "o_state"),
           "M3_innov_F4": (F4, "innov")}

    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    dpos = {d: i for i, d in enumerate(days)}
    etrad = grid.set_index(["signal_date", "code"])["tradable_buy"]
    s = pd.Series(anchors)
    dec = [d for d in s.groupby(s.dt.to_period("M")).max()
           if pd.Timestamp("2021-01-01") <= d <= pd.Timestamp("2025-11-30")]
    ics = {k: [] for k in LEV}
    picks_rows = []
    for T in dec:
        i = aidx[T]
        e = days[dpos[T] + 1]
        trm = [a for a in anchors if aidx[a] + 4 < i]
        tr = x[x["signal_date"].isin(trm) & x["innov"].notna()]
        zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]
        top4 = list(zt.sort_values("ewma3", ascending=False)
                    ["l1_bucket"].head(4))
        te = x[(x["signal_date"] == T)
               & x["l1_bucket"].isin(top4)].copy()
        te["etrad"] = [bool(etrad.get((e, c), False)) for c in te["code"]]
        te = te[te["etrad"] & te["innov"].notna()]
        if len(tr) < 5000 or len(te) < 30:
            continue
        preds_store = {}
        for name, (feats, tgt) in LEV.items():
            pr = np.zeros(len(te))
            for seed in (0, 1, 2):
                mdl = HGR(max_depth=3, max_iter=150, learning_rate=0.08,
                          random_state=seed)
                mdl.fit(tr[feats].fillna(0.5).to_numpy(float), tr[tgt])
                pr += mdl.predict(te[feats].fillna(0.5).to_numpy(float))
            pr /= 3
            if tgt == "o_state":
                pr = pr - te["cur"].to_numpy()      # implied innovation
            preds_store[name] = pr
            # PARTIAL innovation-IC: orthogonalize BOTH pred and realized
            # innov against rank(cur) per month (kills the mechanical
            # mean-reversion channel; cur is in features so plain IC ~0.8
            # is an artifact)
            rc = te["cur"].rank().to_numpy(float)
            rp = pd.Series(pr, index=te.index).rank().to_numpy(float)
            ri = te["innov"].rank().to_numpy(float)
            b1 = np.polyfit(rc, rp, 1)
            b2 = np.polyfit(rc, ri, 1)
            res_p = rp - np.polyval(b1, rc)
            res_i = ri - np.polyval(b2, rc)
            ic = float(pd.Series(res_p).corr(pd.Series(res_i),
                                             method="spearman"))
            ics[name].append(ic)
        # engine picks for M1: score = cur + innov_pred, I2 core-sat
        te["score"] = te["cur"].to_numpy() + preds_store["M1_innov_F5"]
        te["lv_rank"] = te["x8_risk"].rank()
        core, cnt = [], {}
        for _, r0 in te.sort_values("lv_rank").iterrows():
            if len(core) >= 14:
                break
            if cnt.get(r0["l1_bucket"], 0) >= 4:
                continue
            core.append(r0["code"])
            cnt[r0["l1_bucket"]] = cnt.get(r0["l1_bucket"], 0) + 1
        sat, cnt2 = [], {}
        for _, r0 in te[~te["code"].isin(core)].sort_values(
                "score", ascending=False).iterrows():
            if len(sat) >= 6:
                break
            if cnt2.get(r0["l1_bucket"], 0) >= 2:
                continue
            sat.append(r0["code"])
            cnt2[r0["l1_bucket"]] = cnt2.get(r0["l1_bucket"], 0) + 1
        for c in core + sat:
            picks_rows.append({"arm": "M1_WM_I2", "month": str(T.date()),
                               "code": c})
        # 199 within-sector permutations of the satellite score (own null)
        rngn = np.random.default_rng(1234 + i)
        base_pool = te[~te["code"].isin(core)].copy()
        for kperm in range(199):
            bp = base_pool.copy()
            for l1, gg in bp.groupby("l1_bucket"):
                bp.loc[gg.index, "score"] = rngn.permutation(
                    gg["score"].to_numpy())
            satp, cntp = [], {}
            for _, r0 in bp.sort_values("score", ascending=False).iterrows():
                if len(satp) >= 6:
                    break
                if cntp.get(r0["l1_bucket"], 0) >= 2:
                    continue
                satp.append(r0["code"])
                cntp[r0["l1_bucket"]] = cntp.get(r0["l1_bucket"], 0) + 1
            for c in core + satp:
                picks_rows.append({"arm": f"NULL{kperm:03d}",
                                   "month": str(T.date()), "code": c})
    out = {"pool": pool, "bar_innovation_ic": 0.05,
           "n_months": len(ics["M1_innov_F5"]), "arms": {}}
    for name in LEV:
        arr = np.array(ics[name])
        out["arms"][name] = {"mean_innov_ic": round(float(np.nanmean(arr)), 4),
                             "ci95": ci3(arr),
                             "share_pos": round(float(np.mean(arr > 0)), 3)}
    out["data_increment_M1_minus_M3"] = round(
        float(np.nanmean(np.array(ics["M1_innov_F5"])
                         - np.array(ics["M3_innov_F4"]))), 4)
    json.dump(out, open(RPT / f"innovation_verdict_{pool}.json", "w"),
              indent=1)
    pd.DataFrame(picks_rows).to_parquet(
        V5 / f"m1_wm_picks_{pool}.parquet", index=False)
    log(f"{pool}: " + json.dumps(out["arms"]) +
        f" dataIncr={out['data_increment_M1_minus_M3']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

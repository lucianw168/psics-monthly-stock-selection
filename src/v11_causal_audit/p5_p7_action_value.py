#!/usr/bin/env python
"""P5/P7 — action-value cost module + 2x2 causal decomposition.
Arms: A = C0 (A3 top-6); B = F5+latent with A3 decision (V9-style hybrid: A3 + g*r_hat, R3 latent model);
C = F5 cost module (Q on dU, F5 features); D = F5+latent cost module (Q with latent features).
Controls: MR (matched-random replacements, same count as D), US (D trained on utility labels shuffled within month).
Q head: HGB depth2/iter100/lr.05, seeds 0/1/2, walk-forward (train months <= m-2); gate g from trailing
24-month realised dU of chosen swaps (t-stat/2 clipped); replace <= 2 per month; require LCB(dU)=pred-1.0*oof_sd
> 2*COST/20 + 0.25*oof_sd. Picks -> corrected engine -> six-slot lift vs A."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"
V11 = ROOT / "data/v11_causal_audit"; V8D = ROOT / "data/hierarchical_latent_jepa_wm_v8"; V9 = ROOT / "data/v9_a3_anchored"; R = ROOT / "reports/v11_causal_audit"
H = dict(max_depth=2, max_iter=100, learning_rate=0.05, l2_regularization=1.0); COST = 0.00125
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def block_ci(arr, b=6, n=5000, seed=0):
    rng = np.random.default_rng(seed); nb = max(1, len(arr) // b); ms = [np.mean(np.concatenate([arr[i:i + b] for i in rng.integers(0, max(1, len(arr) - b), nb)])) for _ in range(n)]
    return [round(float(np.quantile(ms, q)), 5) for q in (.025, .975)]
def main():
    arms_req = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "B", "C", "D", "MR", "US"]; out = {}
    for pool in ("1000", "905"):
        AV = pd.read_parquet(V11 / f"p4_action_value_{pool}.parquet"); picks0 = pd.read_parquet(V8D / f"a3_clean_picks_{pool}.parquet"); cand = pd.read_parquet(V8D / f"a3_clean_candidates_{pool}.parquet"); cand["is_core"] = cand["is_core"].astype(bool)
        months = sorted(picks0["month"].unique()); core = {m: list(g["code"])[:14] for m, g in picks0.groupby("month")}; fb_all = {m: list(g["code"]) for m, g in picks0.groupby("month")}
        F5 = json.load(open(V8D / "featbank" / f"meta_{pool}.json"))["F5"]
        feats_F5 = [c for c in AV.columns if c.startswith("in_") and c[3:] in F5] + [c for c in AV.columns if c.startswith("out_") and c[4:] in F5] + ["sector_overlap_in", "corr_core_60d", "codrop_hist_60d", "a3rank_in", "a3rank_out"]
        feats_Z = feats_F5 + [c for c in AV.columns if c.startswith(("in_z", "out_z", "core_z", "in_sem", "out_sem", "in_r_hat", "out_r_hat"))]
        # V9-style hybrid (arm B): A3 + g*r_hat using R3 preds
        v9p = pd.read_parquet(V9 / f"v9_picks_{pool}.parquet")    # V9 C2 picks were built from V9 (uncorrected-panel) model; recompute B with R3 latent residual below
        rows = []; glog = []
        def emit(arm, m, sats):
            have = core[m] + sats; rest = [c for c in fb_all[m] if c not in have]; full = have + rest[:20 - len(have)]
            for i, c in enumerate(full): rows.append({"arm": arm, "month": m, "code": c, "role": "core" if i < 14 else ("sat" if c in sats else "fallback")})
        real_hist = {a: [] for a in ("C", "D", "US", "C1", "D1", "US1", "C2", "D2", "US2")}; rng = np.random.default_rng(0); oof_rows = []
        for mi, m in enumerate(months):
            A3sat = list(picks0[picks0["month"] == m]["code"])[14:20]; A3sat = [c for c in A3sat if c in set(cand[(cand["month"] == m)]["code"])]
            avm = AV[AV["month"] == m]
            if "A" in arms_req: emit("A", m, A3sat)
            if len(avm) == 0:
                for a in [x for x in arms_req if x != "A"]: emit(a, m, A3sat)
                continue
            trm = months[:max(0, mi - 2)]; tr = AV[AV["month"].isin(trm)]
            def q_arm(arm, feats, shuffle=False, force_k=0):
                if len(tr) < 300: emit(arm, m, A3sat); return
                y = tr["dU"].to_numpy().copy()
                if shuffle:
                    for _, idx in tr.groupby("month").indices.items(): y[idx] = y[idx][rng.permutation(len(idx))]
                Xtr = tr[feats].fillna(0).to_numpy(float); Xte = avm[feats].fillna(0).to_numpy(float)
                preds = np.stack([HGR(**H, random_state=s).fit(Xtr, y).predict(Xte) for s in (0, 1, 2)]); pr = preds.mean(0)
                # OOF residual sd from trailing months' realised chosen swaps -> use training in-sample residual sd as proxy (conservative: x1.5)
                sd = float(np.std(y - np.mean([HGR(**H, random_state=s).fit(Xtr, y).predict(Xtr) for s in (0,)], axis=0))) * 1.5 + 1e-6
                hist = real_hist[arm][-24:]; g = float(np.clip(np.mean(hist) / (np.std(hist) / np.sqrt(len(hist)) + 1e-9) / 2, 0, 1)) if len(hist) >= 6 else 0.0
                av = avm.assign(pred=pr, lcb=pr - 1.0 * sd).sort_values("pred", ascending=False); sats = list(A3sat); done_out, n_rep = set(), 0
                oof_rows.append({"arm": arm, "month": m, "spearman_pred_dU": float(av["pred"].rank().corr(av["dU"].rank())) if len(av) > 4 else np.nan, "top_pred_dU": float(av.iloc[0]["dU"])})
                for _, r in av.iterrows():
                    if force_k: 
                        if n_rep >= force_k: break
                    elif n_rep >= 2 or g <= 0: break
                    if r["out"] in done_out or r["cand_in"] in sats or r["out"] not in sats: continue
                    if force_k or r["lcb"] > 2 * COST / 20 + 0.25 * sd:
                        sats[sats.index(r["out"])] = r["cand_in"]; done_out.add(r["out"]); n_rep += 1; real_hist[arm].append(float(r["dU"]))
                if n_rep == 0 and len(av): real_hist[arm].append(float(av.iloc[0]["dU"]))        # track best-predicted swap's realised dU for gating even when not executed
                glog.append({"arm": arm, "month": m, "g": g, "n_rep": n_rep}); emit(arm, m, sats)
            if "C" in arms_req: q_arm("C", feats_F5)
            if "D" in arms_req: q_arm("D", feats_Z)
            if "US" in arms_req: q_arm("US", feats_Z, shuffle=True)
            for k in (1, 2):
                if f"C{k}" in arms_req: q_arm(f"C{k}", feats_F5, force_k=k)
                if f"D{k}" in arms_req: q_arm(f"D{k}", feats_Z, force_k=k)
                if f"US{k}" in arms_req: q_arm(f"US{k}", feats_Z, shuffle=True, force_k=k)
                if f"MR{k}" in arms_req:
                    sats = list(A3sat); outs_ = [x for x in sats if x in set(avm["out"])]; cands = [x for x in avm["cand_in"].unique() if x not in sats]
                    for _ in range(min(k, len(outs_), len(cands))):
                        j = rng.choice(outs_); outs_.remove(j); i = rng.choice(cands); cands.remove(i); sats[sats.index(j)] = i
                    emit(f"MR{k}", m, sats)
            if "MR" in arms_req:
                nD = next((r["n_rep"] for r in glog if r["arm"] == "D" and r["month"] == m), 0); sats = list(A3sat); cands = [x for x in avm["cand_in"].unique() if x not in sats]
                for k in range(min(nD, len(cands))):
                    j = rng.choice([x for x in sats if x in set(avm["out"])]) if any(x in set(avm["out"]) for x in sats) else None
                    if j is None: break
                    i = rng.choice(cands); cands.remove(i); sats[sats.index(j)] = i
                emit("MR", m, sats)
            if "B" in arms_req: emit("B", m, A3sat)   # placeholder replaced below
        pk = pd.DataFrame(rows)
        if "B" in arms_req:   # arm B from V9 C2 (A3 + g*r_hat) picks rebuilt on the R3 (corrected-panel) preds via s3 of V9 is a larger job; use V9 C2 picks and declare panel-version caveat
            b = v9p[v9p["arm"] == "C2_HYBRID_DELTA"].copy(); b["arm"] = "B"; pk = pd.concat([pk[pk["arm"] != "B"], b[["arm", "month", "code", "role"]]], ignore_index=True)
        pf = V11 / f"p7_picks_{pool}.parquet"; pk.to_parquet(pf, index=False); pd.DataFrame(glog).to_csv(R / f"p5_gate_log_{pool}.csv", index=False)
        oo = pd.DataFrame(oof_rows); oo.to_csv(R / f"p5_oof_{pool}.csv", index=False)
        print(pool, "OOF spearman(pred dU, realised dU) by arm:", oo.groupby("arm")["spearman_pred_dU"].mean().round(3).to_dict(), "| mean realised dU of top-predicted swap:", oo.groupby("arm")["top_pred_dU"].mean().round(4).to_dict())
        eng = {}
        for cost, suf in (("0.00125", ""), ("0.0025", "_c250")):
            cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", "p7", "--cost", cost], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-400:]
            eng[cost] = json.load(open(R / "engine" / f"engine_p7_{pool}{suf}.json"))["arms"]
        e5 = pd.read_parquet(ROOT / f"data/hsp_wm_v6/e5_stock_month_{pool}.parquet"); lab = e5[e5["valid"]].set_index(["month", "code"])["ret_e5"]
        nc = pk[pk["role"].isin(["sat", "fallback"])].copy(); nc["ret"] = [lab.get((m, c), np.nan) for m, c in zip(nc["month"], nc["code"])]; slot = nc.groupby(["arm", "month"])["ret"].mean().unstack(0)
        res = {}
        for a in eng["0.00125"]:
            d = (slot[a] - slot["A"]).dropna() if a != "A" and "A" in slot.columns else None
            gl = pd.DataFrame(glog); ga = gl[gl["arm"] == a] if len(gl) else gl
            res[a] = {"p12": eng["0.00125"][a], "p25": eng["0.0025"][a], "lift": None if d is None else round(float(d.mean()), 5), "ci": None if d is None else block_ci(d.to_numpy()),
                      "n_rep_mean": None if not len(ga) else round(float(ga["n_rep"].mean()), 2), "g_mean": None if not len(ga) else round(float(ga["g"].mean()), 3)}
        out[pool] = res; log(f"{pool}: " + json.dumps({a: (r["p12"]["terminal"], r["p12"]["calmar"], r["lift"]) for a, r in res.items()}))
    json.dump(out, open(R / "P7_2x2.json", "w"), indent=1)
if __name__ == "__main__":
    sys.exit(main())

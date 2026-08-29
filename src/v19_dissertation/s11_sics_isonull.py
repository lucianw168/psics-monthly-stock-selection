#!/usr/bin/env python
"""V5 P4 - SICS label-permutation null on the CURRENT machinery (monthly refit, 3 seeds, V11 daily engine).
REAL: asserts picks == a3_clean_picks (set+order) and engine == 3.4426/1.6964. BATCH k: replicates 8k..8k+7,
innov shuffled within (signal_date, l1_bucket) with rng 400000+r (V5.1.1 recipe, NaNs move with the permutation)."""
import json, subprocess, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"; V8D = ROOT / "data/hierarchical_latent_jepa_wm_v8"; OUT = ROOT / "data/v5_submission"
PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"; ER = ROOT / "reports/v11_causal_audit/engine"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def core_sat(te, score_col):
    te = te.copy(); te["lv_rank"] = te["x8_risk"].rank(); core, cnt = [], {}
    for _, r0 in te.sort_values("lv_rank").iterrows():
        if len(core) >= 14: break
        if cnt.get(r0["l1_bucket"], 0) >= 4: continue
        core.append(r0["code"]); cnt[r0["l1_bucket"]] = cnt.get(r0["l1_bucket"], 0) + 1
    sat, c2 = [], {}
    for _, r0 in te[~te["code"].isin(core)].sort_values(score_col, ascending=False).iterrows():
        if len(sat) >= 6: break
        if c2.get(r0["l1_bucket"], 0) >= 2: continue
        sat.append(r0["code"]); c2[r0["l1_bucket"]] = c2.get(r0["l1_bucket"], 0) + 1
    fb, l1m = [], te.set_index("code")["l1_bucket"]
    for cap in (2, 4, 999):
        for _, r0 in te[~te["code"].isin(core + sat + fb)].sort_values("lv_rank").iterrows():
            if len(core) + len(sat) + len(fb) >= 20: break
            if (c2.get(r0["l1_bucket"], 0) + sum(1 for f in fb if l1m[f] == r0["l1_bucket"])) >= cap: continue
            fb.append(r0["code"])
        if len(core) + len(sat) + len(fb) >= 20: break
    return core + sat + fb
def run_pass(x, z2, dec, anchors, aidx, F5, arm):
    rows = []
    for T in dec:
        trm = [a for a in anchors if aidx[a] + 4 < aidx[T]]; tr = x[x["signal_date"].isin(trm)]
        zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]; top4 = list(zt.sort_values("ewma3", ascending=False)["l1_bucket"].head(4))
        te = x[(x["signal_date"] == T) & x["l1_bucket"].isin(top4)].copy()
        if len(tr) < 5000 or len(te) < 30:
            te["s"] = -te["x8_risk"].rank()
        else:
            d2 = tr[tr["innov"].notna()]; pr = np.zeros(len(te))
            for sd_ in (0, 1, 2): pr += HGR(max_depth=3, max_iter=150, learning_rate=0.08, random_state=sd_).fit(d2[F5].fillna(0.5).to_numpy(float), d2["innov"].to_numpy()).predict(te[F5].fillna(0.5).to_numpy(float))
            te["s"] = te["cur"].to_numpy() + pr / 3
        for c in core_sat(te, "s"): rows.append({"arm": arm, "month": str(T.date()), "code": c})
    return pd.DataFrame(rows)
def main():
    pool, mode = sys.argv[1], sys.argv[2]
    meta = json.load(open(FB / f"meta_{pool}.json")); F5 = meta["F5"]; anchors = [pd.Timestamp(a) for a in meta["anchors"]]; dec = [pd.Timestamp(d) for d in meta["dec"]]; aidx = {a: i for i, a in enumerate(anchors)}
    x = pd.read_parquet(FB / f"feat_{pool}.parquet"); x["signal_date"] = pd.to_datetime(x["signal_date"])
    z2 = pd.read_parquet(FB / f"z2_{pool}.parquet"); z2["signal_date"] = pd.to_datetime(z2["signal_date"])
    if mode == "REAL":
        of = OUT / f"sics_real_{pool}.json"
        if of.exists(): log("real exists"); return
        pk = run_pass(x, z2, dec, anchors, aidx, F5, "SICS_REAL")
        old = pd.read_parquet(V8D / f"a3_clean_picks_{pool}.parquet")
        ok = all(list(old[old["month"] == m]["code"]) == list(g["code"]) for m, g in pk.groupby("month")) and set(old["month"]) == set(pk["month"])
        log(f"{pool} SICS REAL twin == product picks (ordered): {ok}"); assert ok
        pf = OUT / f"sics_real_picks_{pool}.parquet"; pk.to_parquet(pf, index=False)
        cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", f"v5real{pool}"], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-300:]
        arms = json.load(open(ER / f"engine_v5real{pool}_{pool}.json"))["arms"]; json.dump(arms, open(of, "w"), indent=1)
        exp = {"1000": 3.4426, "905": 1.6964}[pool]; log(f"{pool} REAL engine: {arms['SICS_REAL']['terminal']} (expect {exp})"); assert abs(arms["SICS_REAL"]["terminal"] - exp) < 1e-6
        return
    k = int(sys.argv[3]); of = OUT / f"sics_batch_{pool}_{k:03d}.json"
    if of.exists(): log(f"batch {k} exists"); return
    pks = []
    for r in range(8 * k, min(8 * k + 8, 199)):
        rng = np.random.default_rng(400_000 + r); xs = x.copy(); v = xs["innov"].to_numpy().copy()
        for _, ii in xs.groupby(["signal_date", "l1_bucket"]).indices.items():
            if len(ii) > 1: v[ii] = v[rng.permutation(ii)]
        xs["innov"] = v
        pks.append(run_pass(xs, z2, dec, anchors, aidx, F5, f"N{r:03d}")); log(f"{pool} r{r} done")
    allpk = pd.concat(pks); pf = OUT / f"sics_batch_picks_{pool}_{k:03d}.parquet"; allpk.to_parquet(pf, index=False)
    cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", f"v5b{pool}{k:03d}"], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-300:]
    arms = json.load(open(ER / f"engine_v5b{pool}{k:03d}_{pool}.json"))["arms"]; json.dump(arms, open(of, "w"), indent=1); pf.unlink(); log(f"{pool} batch {k} engined")
if __name__ == "__main__": main()

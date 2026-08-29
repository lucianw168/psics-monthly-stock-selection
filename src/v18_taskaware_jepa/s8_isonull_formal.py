#!/usr/bin/env python
"""V18.1 — TRULY isomorphic paired null for D1T0 (formal machinery: monthly refit, 3 seeds, daily engine).
Per replicate r: innov shuffled within (signal_date, l1_bucket) with rng 600000+r, SAME shuffled labels for both arms:
LAT = HGB(F5 + D1T0 latents) exactly as s5_readout_collect C_D1T0 (incl. fallback branches); F5 = HGB(F5) on the SAME rows.
Engine: batched (8 replicates = 16 arms per picks file -> no ledger spam), 12.5 bp.
usage: s8_isonull_formal.py POOL REAL     -> REAL twin (asserts LAT picks == stored C_D1T0), ledgered
       s8_isonull_formal.py POOL BATCH k  -> replicates r in [8k, 8k+8) """
import glob, json, subprocess, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"; LAT = ROOT / "data/v18_taskaware_jepa/latents"; OUT = ROOT / "data/v18_taskaware_jepa/iso_formal"
PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"; ER = ROOT / "reports/v11_causal_audit/engine"
OUT.mkdir(exist_ok=True)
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
def load_cell(pool, cell="D1T0"):
    pat = f"latents4_D1T0_{pool}_*_shift250.npz" if cell == "D1T0s" else f"latents4_{cell}_{pool}_*.npz"
    parts = []
    for f in sorted(glob.glob(str(LAT / pat))):
        if cell != "D1T0s" and "shift" in f: continue
        z = np.load(f, allow_pickle=True); days = pd.to_datetime(z["days"]); codes = np.asarray(z["codes"])
        df = pd.DataFrame({"signal_date": days[z["t"]], "code": codes[z["code"]]})
        for k in ("zw", "zs", "zsec", "zm", "ps_20"):
            for j in range(z[k].shape[1]): df[f"{k}_{j}"] = z[k][:, j]
        parts.append(df)
    return pd.concat(parts, ignore_index=True).drop_duplicates(["signal_date", "code"])
def run_arm(X, x, z2, dec, anchors, aidx, F5, FEATS, arm, seed_innov=None):
    """replicates s5_readout_collect readout exactly; seed_innov: shuffled innov Series aligned to X.index (and x for fallback te)."""
    Xw = X if seed_innov is None else X.assign(innov=seed_innov)
    rows = []
    for T in dec:
        trm = [a for a in anchors if aidx[a] + 4 < aidx[T]]; tr = Xw[Xw["signal_date"].isin(trm) & Xw["innov"].notna()]
        zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]; top4 = list(zt.sort_values("ewma3", ascending=False)["l1_bucket"].head(4))
        te = Xw[(Xw["signal_date"] == T) & Xw["l1_bucket"].isin(top4)].copy()
        if len(te) < 30: te = x[(x["signal_date"] == T) & x["l1_bucket"].isin(top4)].copy()
        if len(tr) < 5000 or len(te) < 30 or not set(FEATS).issubset(te.columns):
            te["s"] = -te["x8_risk"].rank()
        else:
            pr = np.zeros(len(te))
            for sd_ in (0, 1, 2): pr += HGR(max_depth=3, max_iter=150, learning_rate=0.08, random_state=sd_).fit(tr[FEATS].fillna(0.5).to_numpy(np.float32), tr["innov"].to_numpy()).predict(te[FEATS].fillna(0.5).to_numpy(np.float32))
            te["s"] = te["cur"].to_numpy() + pr / 3
        for c in core_sat(te, "s"): rows.append({"arm": arm, "month": str(T.date()), "code": c})
    return pd.DataFrame(rows)
def main():
    pool, mode = sys.argv[1], sys.argv[2]; cell = sys.argv[4] if len(sys.argv) > 4 else "D1T0"
    meta = json.load(open(FB / f"meta_{pool}.json")); F5 = meta["F5"]; anchors = [pd.Timestamp(a) for a in meta["anchors"]]; dec = [pd.Timestamp(d) for d in meta["dec"]]; aidx = {a: i for i, a in enumerate(anchors)}
    x = pd.read_parquet(FB / f"feat_{pool}.parquet"); x["signal_date"] = pd.to_datetime(x["signal_date"])
    z2 = pd.read_parquet(FB / f"z2_{pool}.parquet"); z2["signal_date"] = pd.to_datetime(z2["signal_date"])
    L = load_cell(pool, cell); ZC = [c for c in L.columns if c[0] in "zp"]; X = x.merge(L, on=["signal_date", "code"], how="inner")
    if mode == "REAL":
        of = OUT / (f"real_{pool}.json" if cell == "D1T0" else f"real_{pool}_{cell}.json")
        if of.exists(): log("real exists"); return
        pkL = run_arm(X, x, z2, dec, anchors, aidx, F5, F5 + ZC, "REAL_LAT"); pkF = run_arm(X, x, z2, dec, anchors, aidx, F5, F5, "REAL_F5")
        src = "v18_picks" if cell == "D1T0" else "v18x_picks"; stored = pd.read_parquet(ROOT / f"data/v18_taskaware_jepa/{src}_{pool}.parquet"); sD = stored[stored["arm"] == ("C_D1T0" if cell == "D1T0" else f"C_{cell}")]
        ok = all(list(sD[sD["month"] == m]["code"]) == list(g["code"]) for m, g in pkL.groupby("month")) and set(sD["month"]) == set(pkL["month"])
        log(f"{pool} {cell} REAL twin == stored (ordered, per month): {ok}"); assert ok, "REAL twin mismatch - not isomorphic"
        allpk = pd.concat([pkL, pkF]); pf = OUT / f"real_picks_{pool}_{cell}.parquet"; allpk.to_parquet(pf, index=False)
        cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", f"v181real{pool}{cell}"], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-400:]
        arms = json.load(open(ER / f"engine_v181real{pool}{cell}_{pool}.json"))["arms"]; json.dump(arms, open(of, "w"), indent=1); log(f"{pool} REAL: " + json.dumps({a: (r['terminal'], r['calmar']) for a, r in arms.items()}))
        return
    k = int(sys.argv[3]); reps = [r for r in range(8 * k, min(8 * k + 8, 199))]
    of = OUT / (f"batch_{pool}_{k:03d}.json" if cell == "D1T0" else f"batch_{pool}_{cell}_{k:03d}.json")
    if of.exists(): log(f"batch {k} exists"); return
    pks = []
    for r in reps:
        rng = np.random.default_rng(600_000 + r)
        vX = X["innov"].to_numpy().copy()
        for _, ii in X.groupby(["signal_date", "l1_bucket"]).indices.items():
            if len(ii) > 1: vX[ii] = vX[rng.permutation(ii)]
        shuf = pd.Series(vX, index=X.index)
        pks.append(run_arm(X, x, z2, dec, anchors, aidx, F5, F5 + ZC, f"LATr{r:03d}", shuf))
        pks.append(run_arm(X, x, z2, dec, anchors, aidx, F5, F5, f"F5r{r:03d}", shuf))
        log(f"{pool} r{r} readouts done")
    allpk = pd.concat(pks); pf = OUT / f"batch_picks_{pool}_{cell}_{k:03d}.parquet"; allpk.to_parquet(pf, index=False)
    cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", f"v181b{pool}{cell}{k:03d}"], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-400:]
    arms = json.load(open(ER / f"engine_v181b{pool}{cell}{k:03d}_{pool}.json"))["arms"]; json.dump(arms, open(of, "w"), indent=1); pf.unlink()
    log(f"{pool} batch {k}: {len(reps)} reps engined")
if __name__ == "__main__": main()

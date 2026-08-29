#!/usr/bin/env python
"""V17 P1 — isomorphic null for the FWM readout (F5+latents HGB, innovation target).
Machinery (identical for REAL twin and nulls): quarterly refit, seed 0 only, aidx+4<i embargo,
core_sat interface, E5-approx monthly evaluation (EW of valid picks' e5_ret, compounded).
usage: s1_fwm_isonull.py POOL REP   (REP=-1 REAL twin F5+LAT; -2 REAL twin F5-only; k>=0 = null replicate k)"""
import glob, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"; L3 = ROOT / "data/v18_taskaware_jepa/latents"; OUT = ROOT / "data/v18_taskaware_jepa/iso"
H = dict(max_depth=3, max_iter=150, learning_rate=0.08, random_state=0)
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
def load_latents(pool):
    parts = []
    for f in sorted(glob.glob(str(L3 / f"latents4_D1T0_{pool}_*.npz"))):
        z = np.load(f, allow_pickle=True); days = pd.to_datetime(z["days"]); codes = np.asarray(z["codes"])
        df = pd.DataFrame({"signal_date": days[z["t"]], "code": codes[z["code"]]})
        for k in ("zw", "zs", "zsec", "zm", "ps_20"):
            for j in range(z[k].shape[1]): df[f"{k}_{j}"] = z[k][:, j]
        parts.append(df)
    return pd.concat(parts, ignore_index=True).groupby(["signal_date", "code"], as_index=False).mean()
def main():
    pool, rep = sys.argv[1], int(sys.argv[2]); tag = {-1: "REAL_LAT", -2: "REAL_F5"}.get(rep, f"N{rep:03d}")
    of = OUT / f"iso_{pool}_{tag}.json"
    if of.exists(): log(f"{pool} {tag}: exists"); return
    meta = json.load(open(FB / f"meta_{pool}.json")); F5 = meta["F5"]; anchors = [pd.Timestamp(a) for a in meta["anchors"]]; dec = [pd.Timestamp(d) for d in meta["dec"]]; aidx = {a: i for i, a in enumerate(anchors)}
    x = pd.read_parquet(FB / f"feat_{pool}.parquet"); x["signal_date"] = pd.to_datetime(x["signal_date"])
    z2 = pd.read_parquet(FB / f"z2_{pool}.parquet"); z2["signal_date"] = pd.to_datetime(z2["signal_date"])
    L = load_latents(pool); ZC = [c for c in L.columns if c[0] in "zp"]; X = x.merge(L, on=["signal_date", "code"], how="inner")
    featsets = {"LAT": F5 + ZC, "F5": F5}
    FEATS = featsets["F5"] if rep == -2 else featsets["LAT"]
    if rep >= 0:  # label shuffle within (signal_date, l1_bucket), full frame (train rows drawn from it)
        rng = np.random.default_rng(500_000 + rep); v = X["innov"].to_numpy().copy()
        for _, ii in X.groupby(["signal_date", "l1_bucket"]).indices.items():
            if len(ii) > 1: v[ii] = v[rng.permutation(ii)]
        X = X.copy(); X["innov"] = v
    e5 = pd.read_parquet(ROOT / f"data/hsp_wm_v6/e5_stock_month_{pool}.parquet"); lab = e5[e5["valid"]].set_index(["month", "code"])["ret_e5"]
    run_sets = {"LAT": featsets["LAT"]} if rep == -1 else ({"F5": featsets["F5"]} if rep == -2 else featsets)  # nulls: BOTH sets on the same shuffled labels (paired Delta)
    res = {"pool": pool, "rep": rep}
    for name, FE in run_sets.items():
        mdl = None; rets = []
        for k, T in enumerate(dec):
            i = aidx[T]
            if k % 3 == 0:  # quarterly refit
                tr = X[X["signal_date"].isin([a for a in anchors if aidx[a] + 4 < i]) & X["innov"].notna()]
                mdl = HGR(**H).fit(tr[FE].fillna(0.5).to_numpy(np.float32), tr["innov"].to_numpy()) if len(tr) >= 5000 else None
            zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]; top4 = list(zt.sort_values("ewma3", ascending=False)["l1_bucket"].head(4))
            te = X[(X["signal_date"] == T) & X["l1_bucket"].isin(top4)].copy()
            if len(te) < 30: te = x[(x["signal_date"] == T) & x["l1_bucket"].isin(top4)].copy()
            if mdl is None or len(te) < 30 or not set(FE).issubset(te.columns):
                te["s"] = -te["x8_risk"].rank()
            else: te["s"] = te["cur"].to_numpy() + mdl.predict(te[FE].fillna(0.5).to_numpy(np.float32))
            picks = core_sat(te, "s"); m = str(T.date()); v = [lab.get((m, c), np.nan) for c in picks]; rets.append(float(np.nanmean(v)))
        nav = np.cumprod(1 + np.array(rets)); peak = np.maximum.accumulate(nav); mdd = float(np.min(nav / peak - 1))
        yrs = len(rets) / 12; cagr = float(nav[-1] ** (1 / yrs) - 1); calmar = cagr / abs(mdd) if mdd < 0 else np.inf
        res[name] = {"terminal": round(float(nav[-1]), 4), "mdd_m": round(mdd, 4), "calmar": round(calmar, 4), "monthly": [round(r, 6) for r in rets]}
    json.dump(res, open(of, "w")); log(f"{pool} {tag}: " + " ".join(f"{n} {r['terminal']:.4f}/{r['calmar']:.3f}" for n, r in res.items() if isinstance(r, dict)))
if __name__ == "__main__": main()

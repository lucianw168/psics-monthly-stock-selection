#!/usr/bin/env python
"""V18.1 extra control arms through the formal machinery: C_D0R0 (random encoder, raw inputs, both pools)
and C_D1T0s (905 time-shifted D1T0 pretraining). Readout identical to s5. Appends 'extra' into P18_ARMS.json."""
import glob, json, subprocess, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"; LAT = ROOT / "data/v18_taskaware_jepa/latents"; D18 = ROOT / "data/v18_taskaware_jepa"; R = ROOT / "reports/v18_taskaware_jepa"
PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"; ER = ROOT / "reports/v11_causal_audit/engine"; LED = ROOT / "data/v11_causal_audit/ledger"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def cblock(a, b=6, n=4000, seed=0):
    a = np.asarray(a, float); L = len(a); rng = np.random.default_rng(seed)
    if L < b + 2: return None
    st = rng.integers(0, L, size=(n, int(np.ceil(L / b)))); idx = (st[:, :, None] + np.arange(b)[None, None, :]).reshape(n, -1)[:, :L] % L; m = a[idx].mean(1)
    return [round(float(np.quantile(m, .025)) * 100, 3), round(float(np.quantile(m, .975)) * 100, 3)]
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
def load_cell(pool, pat):
    parts = []
    for f in sorted(glob.glob(str(LAT / pat))):
        z = np.load(f, allow_pickle=True); days = pd.to_datetime(z["days"]); codes = np.asarray(z["codes"])
        df = pd.DataFrame({"signal_date": days[z["t"]], "code": codes[z["code"]]})
        for k in ("zw", "zs", "zsec", "zm", "ps_20"):
            for j in range(z[k].shape[1]): df[f"{k}_{j}"] = z[k][:, j]
        parts.append(df)
    return pd.concat(parts, ignore_index=True).drop_duplicates(["signal_date", "code"]) if parts else None
def main():
    P = json.load(open(R / "P18_ARMS.json")); P.setdefault("extra", {})
    for pool, arms in (("1000", {"C_D0R0": f"latents4_D0R0_1000_*.npz"}), ("905", {"C_D0R0": f"latents4_D0R0_905_*.npz", "C_D1T0s": f"latents4_D1T0_905_*_shift250.npz"})):
        meta = json.load(open(FB / f"meta_{pool}.json")); F5 = meta["F5"]; anchors = [pd.Timestamp(a) for a in meta["anchors"]]; dec = [pd.Timestamp(d) for d in meta["dec"]]; aidx = {a: i for i, a in enumerate(anchors)}
        x = pd.read_parquet(FB / f"feat_{pool}.parquet"); x["signal_date"] = pd.to_datetime(x["signal_date"])
        z2 = pd.read_parquet(FB / f"z2_{pool}.parquet"); z2["signal_date"] = pd.to_datetime(z2["signal_date"])
        pks = [pd.read_parquet(ROOT / f"data/hierarchical_latent_jepa_wm_v8/a3_clean_picks_{pool}.parquet").assign(arm="A0_A3")]
        for arm, pat in arms.items():
            L = load_cell(pool, pat)
            if L is None: log(f"{pool} {arm}: no latents"); continue
            ZC = [c for c in L.columns if c[0] in "zp"]; X = x.merge(L, on=["signal_date", "code"], how="inner"); rows = []
            for T in dec:
                trm = [a for a in anchors if aidx[a] + 4 < aidx[T]]; tr = X[X["signal_date"].isin(trm) & X["innov"].notna()]
                zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]; top4 = list(zt.sort_values("ewma3", ascending=False)["l1_bucket"].head(4))
                te = X[(X["signal_date"] == T) & X["l1_bucket"].isin(top4)].copy()
                if len(te) < 30: te = x[(x["signal_date"] == T) & x["l1_bucket"].isin(top4)].copy()
                if len(tr) < 5000 or len(te) < 30 or not set(F5 + ZC).issubset(te.columns): te["s"] = -te["x8_risk"].rank()
                else:
                    pr = np.zeros(len(te))
                    for sd_ in (0, 1, 2): pr += HGR(max_depth=3, max_iter=150, learning_rate=0.08, random_state=sd_).fit(tr[F5 + ZC].fillna(0.5).to_numpy(np.float32), tr["innov"].to_numpy()).predict(te[F5 + ZC].fillna(0.5).to_numpy(np.float32))
                    te["s"] = te["cur"].to_numpy() + pr / 3
                for c in core_sat(te, "s"): rows.append({"arm": arm, "month": str(T.date()), "code": c})
            pks.append(pd.DataFrame(rows)); log(f"{pool} {arm}: readout done")
        allpk = pd.concat(pks, ignore_index=True); pf = D18 / f"v18x_picks_{pool}.parquet"; allpk.to_parquet(pf, index=False)
        cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", "v18x"], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-400:]
        eng = json.load(open(ER / f"engine_v18x_{pool}.json"))["arms"]
        def mret(tag, arm):
            n = pd.read_parquet(LED / f"nav_{tag}_{arm}_{pool}.parquet"); n["d"] = pd.to_datetime(n["d"]); return n.set_index("d")["nav"].resample("ME").last().dropna().pct_change().dropna()
        base = mret("v18x", "A0_A3"); d1t0 = mret("v18", "C_D1T0")
        for arm in arms:
            if arm not in eng: continue
            act = (mret("v18x", arm) - base).dropna(); vs_d1t0 = (d1t0 - mret("v18x", arm)).dropna()
            P["extra"][f"{pool}_{arm}"] = {"terminal": eng[arm]["terminal"], "calmar": eng[arm]["calmar"], "active_vs_A3_pct_mo": round(float(act.mean()) * 100, 3), "active_ci": cblock(act.to_numpy()), "D1T0_minus_this_pct_mo": round(float(vs_d1t0.mean()) * 100, 3), "D1T0_minus_this_ci": cblock(vs_d1t0.to_numpy())}
            log(f"{pool} {arm}: " + json.dumps(P["extra"][f"{pool}_{arm}"]))
    json.dump(P, open(R / "P18_ARMS.json", "w"), indent=1); log("P18_ARMS extra appended")
if __name__ == "__main__": main()

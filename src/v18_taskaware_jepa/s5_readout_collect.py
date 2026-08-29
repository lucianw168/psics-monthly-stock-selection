#!/usr/bin/env python
"""V18 P4 readout+engine per cell. Cells from latents4_{CELL}_{pool}_{year}.npz (+shift250, +D1R0 random control).
Readout = V16 N4 recipe: monthly walk-forward HGB(F5 + 120-dim cell latents) x3 seeds, innov target, core_sat,
formal engine 12.5/25bp. Refs: A0_A3, Direct-F5 (V15 hgb repro = A3). Output P18_ARMS.json with gates."""
import glob, json, subprocess, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"; LAT = ROOT / "data/v18_taskaware_jepa/latents"; D18 = ROOT / "data/v18_taskaware_jepa"; R = ROOT / "reports/v18_taskaware_jepa"
PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"; ER = ROOT / "reports/v11_causal_audit/engine"; LED = ROOT / "data/v11_causal_audit/ledger"
CELLS = ["D0T0", "D0T1", "D1T0", "D1T1", "D1T1s", "D1R0"]
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def cblock(a, b=6, n=4000, seed=0):
    a = np.asarray(a, float); L = len(a); rng = np.random.default_rng(seed)
    if L < b + 2: return None
    st = rng.integers(0, L, size=(n, int(np.ceil(L / b)))); idx = (st[:, :, None] + np.arange(b)[None, None, :]).reshape(n, -1)[:, :L] % L; m = a[idx].mean(1)
    return [round(float(np.quantile(m, .025)) * 100, 3), round(float(np.quantile(m, .975)) * 100, 3)]
def lower95(a, b=6, n=4000, seed=0):
    a = np.asarray(a, float); L = len(a); rng = np.random.default_rng(seed)
    st = rng.integers(0, L, size=(n, int(np.ceil(L / b)))); idx = (st[:, :, None] + np.arange(b)[None, None, :]).reshape(n, -1)[:, :L] % L
    return round(float(np.quantile(a[idx].mean(1), 0.05)) * 100, 3)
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
def load_cell(pool, cell):
    pat = f"latents4_D1T1_{pool}_*_shift250.npz" if cell == "D1T1s" else f"latents4_{cell}_{pool}_*.npz"
    parts = []
    for f in sorted(glob.glob(str(LAT / pat))):
        if cell != "D1T1s" and "shift" in f: continue
        z = np.load(f, allow_pickle=True); days = pd.to_datetime(z["days"]); codes = np.asarray(z["codes"])
        df = pd.DataFrame({"signal_date": days[z["t"]], "code": codes[z["code"]]})
        for k in ("zw", "zs", "zsec", "zm", "ps_20"):
            for j in range(z[k].shape[1]): df[f"{k}_{j}"] = z[k][:, j]
        parts.append(df)
    if not parts: return None
    return pd.concat(parts, ignore_index=True).drop_duplicates(["signal_date", "code"])
def main():
    out = {}
    for pool in ("1000", "905"):
        meta = json.load(open(FB / f"meta_{pool}.json")); F5 = meta["F5"]; anchors = [pd.Timestamp(a) for a in meta["anchors"]]; dec = [pd.Timestamp(d) for d in meta["dec"]]; aidx = {a: i for i, a in enumerate(anchors)}
        x = pd.read_parquet(FB / f"feat_{pool}.parquet"); x["signal_date"] = pd.to_datetime(x["signal_date"])
        z2 = pd.read_parquet(FB / f"z2_{pool}.parquet"); z2["signal_date"] = pd.to_datetime(z2["signal_date"])
        pks = [pd.read_parquet(ROOT / f"data/hierarchical_latent_jepa_wm_v8/a3_clean_picks_{pool}.parquet").assign(arm="A0_A3")]
        for cell in CELLS:
            L = load_cell(pool, cell)
            if L is None: log(f"{pool} {cell}: no latents, skip"); continue
            ZC = [c for c in L.columns if c[0] in "zp"]; X = x.merge(L, on=["signal_date", "code"], how="inner")
            rows = []
            for T in dec:
                trm = [a for a in anchors if aidx[a] + 4 < aidx[T]]; tr = X[X["signal_date"].isin(trm) & X["innov"].notna()]
                zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]; top4 = list(zt.sort_values("ewma3", ascending=False)["l1_bucket"].head(4))
                te = X[(X["signal_date"] == T) & X["l1_bucket"].isin(top4)].copy()
                if len(te) < 30: te = x[(x["signal_date"] == T) & x["l1_bucket"].isin(top4)].copy()
                if len(tr) < 5000 or len(te) < 30 or not set(F5 + ZC).issubset(te.columns):
                    te["s"] = -te["x8_risk"].rank()
                else:
                    pr = np.zeros(len(te))
                    for sd_ in (0, 1, 2): pr += HGR(max_depth=3, max_iter=150, learning_rate=0.08, random_state=sd_).fit(tr[F5 + ZC].fillna(0.5).to_numpy(np.float32), tr["innov"].to_numpy()).predict(te[F5 + ZC].fillna(0.5).to_numpy(np.float32))
                    te["s"] = te["cur"].to_numpy() + pr / 3
                for c in core_sat(te, "s"): rows.append({"arm": f"C_{cell}", "month": str(T.date()), "code": c})
            pks.append(pd.DataFrame(rows)); log(f"{pool} {cell}: readout done")
        allpk = pd.concat(pks, ignore_index=True); pf = D18 / f"v18_picks_{pool}.parquet"; allpk.to_parquet(pf, index=False)
        eng = {}
        for cost, suf in (("0.00125", ""), ("0.0025", "_c250")):
            cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", "v18", "--cost", cost], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-500:]
            eng[cost] = json.load(open(ER / f"engine_v18_{pool}{suf}.json"))["arms"]
        def mret(arm):
            n = pd.read_parquet(LED / f"nav_v18_{arm}_{pool}.parquet"); n["d"] = pd.to_datetime(n["d"]); return n.set_index("d")["nav"].resample("ME").last().dropna().pct_change().dropna()
        base = mret("A0_A3"); a0 = eng["0.00125"]["A0_A3"]; res = {"A0_A3": {k: a0[k] for k in ("terminal", "mdd_daily", "calmar")}}
        for arm in eng["0.00125"]:
            if arm == "A0_A3": continue
            r12, r25 = eng["0.00125"][arm], eng["0.0025"][arm]; act = (mret(arm) - base).dropna()
            gates = {"active_lower95_gt": lower95(act.to_numpy()) > -0.10, "terminal_ok": r12["terminal"] >= 0.95 * a0["terminal"], "calmar_ok": r12["calmar"] >= 0.95 * a0["calmar"], "mdd_ok": r12["mdd_daily"] >= a0["mdd_daily"] - 0.01}
            res[arm] = {"terminal": r12["terminal"], "calmar": r12["calmar"], "terminal_25": r25["terminal"], "active_pct_mo": round(float(act.mean()) * 100, 3), "active_ci": cblock(act.to_numpy()), "lower95": lower95(act.to_numpy()), "NONINFERIOR_pool": all(gates.values())}
        out[pool] = res; log(f"{pool}: " + json.dumps({a: (r.get("terminal"), r.get("active_pct_mo"), r.get("NONINFERIOR_pool")) for a, r in res.items()}))
    out["VERDICT_2x2"] = {c: {"NONINFERIOR_both": all(out[p].get(f"C_{c}", {}).get("NONINFERIOR_pool", False) for p in ("1000", "905")), "act": {p: out[p].get(f"C_{c}", {}).get("active_pct_mo") for p in ("1000", "905")}} for c in CELLS}
    json.dump(out, open(R / "P18_ARMS.json", "w"), indent=1); log("VERDICT " + json.dumps(out["VERDICT_2x2"]))
if __name__ == "__main__": main()

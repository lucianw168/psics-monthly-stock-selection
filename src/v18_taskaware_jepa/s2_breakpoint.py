#!/usr/bin/env python
"""V18 P1 — information breakpoint probes. Probe features: Z_PLUS=rs_20 (realized target-encoder latent,
diagnostic/future info), Z_HAT=ps_20 (predicted), RESID=rs_20-ps_20 (all seed 0). Tasks: E5 (IC), TP-vs-RISK (AUC),
MFE20/MAE20 (IC). Baseline GBDT(F5); increments = paired per-date metric diff vs baseline, yearly walk-forward
(train years < y minus last-month purge), block bootstrap CI over dates. Secondary: industry-demeaned labels."""
import glob, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as HGR, HistGradientBoostingClassifier as HGC
from sklearn.metrics import roc_auc_score
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"; L3 = ROOT / "data/v16_nn_replace"; V18 = ROOT / "data/v18_taskaware_jepa"; R = ROOT / "reports/v18_taskaware_jepa"
H = dict(max_depth=3, max_iter=150, learning_rate=0.08, random_state=0)
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def cblock(a, b=6, n=4000, seed=0):
    a = np.asarray(a, float); a = a[np.isfinite(a)]; L = len(a); rng = np.random.default_rng(seed)
    if L < b + 2: return None
    st = rng.integers(0, L, size=(n, int(np.ceil(L / b)))); idx = (st[:, :, None] + np.arange(b)[None, None, :]).reshape(n, -1)[:, :L] % L; m = a[idx].mean(1)
    return [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]
def np_load_frame(pat, key, pref):
    parts = []
    for f in sorted(glob.glob(pat)):
        z = np.load(f, allow_pickle=True); days = pd.to_datetime(z["days"]); codes = np.asarray(z["codes"])
        df = pd.DataFrame({"signal_date": days[z["t"]], "code": codes[z["code"]]})
        for j in range(z[key].shape[1]): df[f"{pref}{j}"] = z[key][:, j]
        parts.append(df)
    return pd.concat(parts, ignore_index=True).drop_duplicates(["signal_date", "code"])
def main():
    out = {}
    for pool in ("1000", "905"):
        meta = json.load(open(FB / f"meta_{pool}.json")); F5 = meta["F5"]
        x = pd.read_parquet(FB / f"feat_{pool}.parquet"); x["signal_date"] = pd.to_datetime(x["signal_date"])
        lab = pd.read_parquet(ROOT / f"data/v13_safe_challenger/universe_labels_{pool}.parquet"); lab["signal_date"] = pd.to_datetime(lab["signal_date"])
        PS = np_load_frame(str(L3 / f"latents3_{pool}_*_s0.npz"), "ps_20", "ph"); RS = np_load_frame(str(V18 / f"rs20_{pool}_*_s0.npz"), "rs20", "rp")
    # merge
        X = x.merge(lab[["signal_date", "code", "e5_ret", "event", "mfe20", "mae20", "avail_days"]], on=["signal_date", "code"], how="inner").merge(PS, on=["signal_date", "code"], how="inner").merge(RS, on=["signal_date", "code"], how="inner")
        X = X[X["avail_days"] >= 20].copy(); X["year"] = X["signal_date"].dt.year
        PH = [c for c in X.columns if c.startswith("ph")]; RP = [c for c in X.columns if c.startswith("rp")]
        for j in range(32): X[f"rd{j}"] = X[f"rp{j}"] - X[f"ph{j}"]
        RD = [f"rd{j}" for j in range(32)]
        SETS = {"BASE_F5": F5, "F5+Z_PLUS": F5 + RP, "F5+Z_HAT": F5 + PH, "F5+RESID": F5 + RD, "Z_PLUS_only": RP, "Z_HAT_only": PH, "RESID_only": RD}
        log(f"{pool}: merged rows {len(X):,} anchors {X['signal_date'].nunique()}")
        res = {}
        preds = {}  # (setname, task) -> Series indexed like X
        for name, FE in SETS.items():
            for task in ("e5", "dir", "mfe", "mae"):
                pr = pd.Series(np.nan, index=X.index)
                for y in sorted(X["year"].unique()):
                    tr = X[(X["year"] < y)]; tr = tr[tr["signal_date"] < tr["signal_date"].max() - pd.Timedelta(days=28)]  # purge last month
                    te = X[X["year"] == y]
                    if len(tr) < 8000 or len(te) == 0: continue
                    if task == "dir":
                        trd = tr[tr["event"].isin(["TP_FIRST", "RISK_FIRST"])]
                        m = HGC(**H).fit(trd[FE].fillna(0.5).to_numpy(np.float32), (trd["event"] == "TP_FIRST").astype(int))
                        pr.loc[te.index] = m.predict_proba(te[FE].fillna(0.5).to_numpy(np.float32))[:, 1]
                    else:
                        ycol = {"e5": "e5_ret", "mfe": "mfe20", "mae": "mae20"}[task]; trd = tr[tr[ycol].notna()]
                        m = HGR(**H).fit(trd[FE].fillna(0.5).to_numpy(np.float32), trd[ycol].to_numpy())
                        pr.loc[te.index] = m.predict(te[FE].fillna(0.5).to_numpy(np.float32))
                preds[(name, task)] = pr
        dates = None
        for name in SETS:
            r = {}
            for task, ycol in (("e5", "e5_ret"), ("mfe", "mfe20"), ("mae", "mae20")):
                d = X.assign(p=preds[(name, task)]); d = d[d["p"].notna() & d[ycol].notna()]
                ic = d.groupby("signal_date").apply(lambda g: spearmanr(g["p"], g[ycol])[0] if len(g) > 30 else np.nan, include_groups=False).dropna()
                gm = d.groupby(["signal_date", "l1_bucket"])[ycol].transform("mean"); d2 = d.assign(yd=d[ycol] - gm)
                ic2 = d2.groupby("signal_date").apply(lambda g: spearmanr(g["p"], g["yd"])[0] if len(g) > 30 else np.nan, include_groups=False).dropna()
                r[task] = {"ic": round(float(ic.mean()), 4), "ic_ind_demeaned": round(float(ic2.mean()), 4), "n_dates": int(len(ic))}
                if name != "BASE_F5":
                    b = X.assign(p=preds[("BASE_F5", task)]); b = b[b["p"].notna() & b[ycol].notna()]
                    icb = b.groupby("signal_date").apply(lambda g: spearmanr(g["p"], g[ycol])[0] if len(g) > 30 else np.nan, include_groups=False)
                    dd = (ic - icb).dropna(); r[task]["delta_ic_vs_F5"] = round(float(dd.mean()), 4); r[task]["delta_ci"] = cblock(dd.to_numpy())
            d = X.assign(p=preds[(name, "dir")]); d = d[d["p"].notna() & d["event"].isin(["TP_FIRST", "RISK_FIRST"])]
            auc = d.groupby("signal_date").apply(lambda g: roc_auc_score((g["event"] == "TP_FIRST").astype(int), g["p"]) if g["event"].nunique() > 1 and len(g) > 30 else np.nan, include_groups=False).dropna()
            r["dir"] = {"auc": round(float(auc.mean()), 4), "n_dates": int(len(auc))}
            if name != "BASE_F5":
                b = X.assign(p=preds[("BASE_F5", "dir")]); b = b[b["p"].notna() & b["event"].isin(["TP_FIRST", "RISK_FIRST"])]
                aucb = b.groupby("signal_date").apply(lambda g: roc_auc_score((g["event"] == "TP_FIRST").astype(int), g["p"]) if g["event"].nunique() > 1 and len(g) > 30 else np.nan, include_groups=False)
                dd = (auc - aucb).dropna(); r["dir"]["delta_auc_vs_F5"] = round(float(dd.mean()), 4); r["dir"]["delta_ci"] = cblock(dd.to_numpy())
            res[name] = r; log(f"{pool} {name}: " + json.dumps(r))
        out[pool] = res
    json.dump(out, open(R / "P18_BREAKPOINT.json", "w"), indent=1); log("wrote P18_BREAKPOINT.json")
if __name__ == "__main__": main()

#!/usr/bin/env python
"""P3 — conditional information map. Low-capacity nested walk-forward probes
(Ridge / Logistic, strong L2) comparing feature sets F5 | Z(latent) | F5+Z |
F5+r_hat on targets {innov, tpf, tp_days, ret_e5, mfe, mae, codrop_core, dU}
at sample tiers {all, top4, noncore, top12, rank4-9}. Month-block CIs.
Control: Z permuted within (month x sector x A3-score tercile)."""
import glob, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); V11 = ROOT / "data/v11_causal_audit"; V8D = ROOT / "data/hierarchical_latent_jepa_wm_v8"; FB = V8D / "featbank"; V9 = ROOT / "data/v9_a3_anchored"; R = ROOT / "reports/v11_causal_audit"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def block_ci(arr, b=3, n=3000, seed=0):
    arr = np.asarray(arr, float); arr = arr[np.isfinite(arr)]
    if len(arr) < 6: return [np.nan, np.nan]
    rng = np.random.default_rng(seed); nb = max(1, len(arr) // b)
    ms = [np.mean(np.concatenate([arr[i:i + b] for i in rng.integers(0, max(1, len(arr) - b), nb)])) for _ in range(n)]
    return [round(float(np.quantile(ms, q)), 4) for q in (.025, .975)]
def build(pool, arm):
    fs = sorted(glob.glob(str(V11 / "preds" / f"pred_{arm}_{pool}_*_s*.parquet")))
    P = pd.concat([pd.read_parquet(f) for f in fs]); P["month"] = pd.to_datetime(P["signal_date"]).dt.date.astype(str); g = P.groupby(["month", "code"])
    Z = g[[f"z{j}" for j in range(32)]].mean(); Z["r_hat"] = g["r_hat"].mean(); Z["innov_real"] = g["innov_real"].first(); Z["a3oof"] = g["a3oof"].first(); Z["cur"] = g["cur"].first(); Z = Z.reset_index()
    feat = pd.read_parquet(FB / f"feat_{pool}.parquet"); feat["month"] = pd.to_datetime(feat["signal_date"]).dt.date.astype(str); F5 = json.load(open(FB / f"meta_{pool}.json"))["F5"]
    df = Z.merge(feat[["month", "code", "l1_bucket"] + [c for c in F5 if c not in Z.columns]], on=["month", "code"], how="inner")
    cand = pd.read_parquet(V8D / f"a3_clean_candidates_{pool}.parquet"); cand["is_core"] = cand["is_core"].astype(bool)
    cand["a3rank"] = cand[~cand["is_core"]].groupby("month")["sA3"].rank(ascending=False)
    df = df.merge(cand[["month", "code", "sA3", "is_core", "a3rank"]], on=["month", "code"], how="left")
    e5 = pd.read_parquet(ROOT / f"data/hsp_wm_v6/e5_stock_month_{pool}.parquet"); e5 = e5[e5["valid"]]
    df = df.merge(e5[["month", "code", "ret_e5", "tp", "tp_days", "mfe", "mae"]], on=["month", "code"], how="left")
    df["tpf"] = (df["tp"].fillna(False) & (df["mae"] > -0.07)).astype(float); df.loc[df["ret_e5"].isna(), "tpf"] = np.nan
    picks0 = pd.read_parquet(V8D / f"a3_clean_picks_{pool}.parquet"); core = picks0.groupby("month").head(14)
    core_ret = core.merge(e5[["month", "code", "ret_e5"]], on=["month", "code"]).groupby("month")["ret_e5"].mean()
    df["core_ret"] = df["month"].map(core_ret); df["codrop_core"] = ((df["ret_e5"] < -0.07) & (df["core_ret"] < 0)).astype(float); df.loc[df["ret_e5"].isna(), "codrop_core"] = np.nan
    # partial innovation: residual of innov on rank(cur) + rank(cur)^2 within month (removes mechanical mean-reversion); and residual beyond A3
    def part(g):
        rc = g["cur"].rank(pct=True); X = np.c_[np.ones(len(g)), rc, rc ** 2]; y = g["innov_real"].to_numpy(); ok = np.isfinite(y)
        out = np.full(len(g), np.nan)
        if ok.sum() > 10: b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]; out[ok] = y[ok] - X[ok] @ b
        return pd.Series(out, index=g.index)
    df["innov_partial"] = df.groupby("month", group_keys=False).apply(part); df["resid_a3"] = df["innov_real"] - df["a3oof"]
    dU = V11 / f"p4_action_value_{pool}.parquet"
    if dU.exists():
        du = pd.read_parquet(dU).groupby(["month", "cand_in"])["dU"].mean().rename("dU").reset_index().rename(columns={"cand_in": "code"}); df = df.merge(du, on=["month", "code"], how="left")
    else: df["dU"] = np.nan
    return df, F5
def probe(df, feats, target, binary, months, small=False):
    ics = []; mtr, mte = (120, 8) if small else (300, 25)
    for mi, m in enumerate(months):
        tr = df[df["month"].isin(months[:max(0, mi - 2)]) & df[target].notna()]; te = df[(df["month"] == m) & df[target].notna()]
        if len(tr) < mtr or len(te) < mte: continue
        Xtr = tr[feats].fillna(0).to_numpy(float); Xte = te[feats].fillna(0).to_numpy(float); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
        if binary:
            y = tr[target].to_numpy(); 
            if y.min() == y.max() or te[target].nunique() < 2: continue
            p = LogisticRegression(C=0.05, max_iter=300).fit(Xtr, y).predict_proba(Xte)[:, 1]; ics.append(roc_auc_score(te[target], p))
        else:
            p = Ridge(alpha=30.0).fit(Xtr, tr[target]).predict(Xte); ics.append(pd.Series(p).rank().corr(pd.Series(te[target].to_numpy()).rank()))
    return ics
def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else "R3"; out = {}
    for pool in ("1000", "905"):
        df, F5 = build(pool, arm); Zc = [f"z{j}" for j in range(32)]; months = sorted(df["month"].unique())
        rng = np.random.default_rng(0); df["bin"] = df.groupby("month")["sA3"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if s.notna().sum() > 6 else 0)
        Zp = df[Zc].to_numpy().copy()
        for _, idx in df.groupby(["month", "l1_bucket", "bin"]).indices.items():
            idx = np.array(idx); Zp[idx] = Zp[idx][rng.permutation(len(idx))]
        for j, c in enumerate(Zc): df[f"zp{j}"] = Zp[:, j]
        Zpc = [f"zp{j}" for j in range(32)]
        tiers = {"all": df, "top4": df[df["sA3"].notna()], "noncore": df[df["sA3"].notna() & (~df["is_core"].fillna(True))], "top12": df[df["a3rank"] <= 12], "rank4_9": df[(df["a3rank"] >= 4) & (df["a3rank"] <= 9)]}
        sets = {"F5": F5, "Z": Zc, "F5+Z": F5 + Zc, "F5+rhat": F5 + ["r_hat"], "F5+Zperm": F5 + Zpc}
        targets = {"innov_partial": False, "resid_a3": False, "tpf": True, "tp_days": False, "ret_e5": False, "mfe": False, "mae": False, "codrop_core": True, "dU": False}
        res = {}
        for tn, d in tiers.items():
            res[tn] = {"n_rows": int(len(d))}
            for tg, binary in targets.items():
                if d[tg].notna().sum() < 200: continue
                res[tn][tg] = {}
                for sn, feats in sets.items():
                    ics = probe(d, feats, tg, binary, months, small=tn in ("top12", "rank4_9"))
                    res[tn][tg][sn] = {"mean": round(float(np.nanmean(ics)), 4) if ics else None, "ci": block_ci(ics), "n_months": len(ics)}
            log(f"{pool} {arm} tier {tn} done")
        out[pool] = res
    json.dump(out, open(R / f"P3_INFO_MAP_{arm}.json", "w"), indent=1); log("P3 done")
if __name__ == "__main__":
    sys.exit(main())

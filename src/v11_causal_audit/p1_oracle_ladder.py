#!/usr/bin/env python
"""P1 — Oracle target/strategy compatibility ladder within A3 Top-12 (diagnostic, uses TRUE future info).
O0 A3 top-6 | O1 true future state innovation | O2 true path (TP-first, MFE, MAE) | O3 true E5 return (max EW utility)."""
import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"
V8D = ROOT / "data/hierarchical_latent_jepa_wm_v8"; V9 = ROOT / "data/v9_a3_anchored"; V11 = ROOT / "data/v11_causal_audit"; R = ROOT / "reports/v11_causal_audit"
def top12(c):
    out, cnt = [], {}
    for _, r in c.sort_values("sA3", ascending=False).iterrows():
        if len(out) >= 12: break
        if cnt.get(r["l1_bucket"], 0) >= 4: continue
        out.append(r.name); cnt[r["l1_bucket"]] = cnt.get(r["l1_bucket"], 0) + 1
    return c.loc[out]
def pick6(c, col):
    sel, cnt = [], {}
    for _, r in c.sort_values(col, ascending=False).iterrows():
        if len(sel) >= 6: break
        if cnt.get(r["l1_bucket"], 0) >= 2: continue
        sel.append(r["code"]); cnt[r["l1_bucket"]] = cnt.get(r["l1_bucket"], 0) + 1
    return sel
def main():
    out = {}
    for pool in ("1000", "905"):
        cand = pd.read_parquet(V8D / f"a3_clean_candidates_{pool}.parquet"); picks0 = pd.read_parquet(V8D / f"a3_clean_picks_{pool}.parquet")
        a3 = pd.read_parquet(V9 / f"a3oof_{pool}.parquet", columns=["signal_date", "code", "innov_real"]); a3["month"] = pd.to_datetime(a3["signal_date"]).dt.date.astype(str); inn = a3.set_index(["month", "code"])["innov_real"]
        e5 = pd.read_parquet(ROOT / f"data/hsp_wm_v6/e5_stock_month_{pool}.parquet"); e5 = e5[e5["valid"]].set_index(["month", "code"])
        core = {m: list(g["code"])[:14] for m, g in picks0.groupby("month")}; fb_all = {m: list(g["code"]) for m, g in picks0.groupby("month")}; rows = []; satret = []
        def emit(arm, m, sats):
            have = core[m] + sats; rest = [c for c in fb_all[m] if c not in have]; full = have + rest[:20 - len(have)]
            for i, c in enumerate(full): rows.append({"arm": arm, "month": m, "code": c, "role": "core" if i < 14 else ("sat" if c in sats else "fallback")})
        for m in sorted(picks0["month"].unique()):
            c = cand[(cand["month"] == m) & (~cand["is_core"].astype(bool))].copy()
            if len(c) < 6:
                for a in ("O0_A3", "O1_TRUE_INNOV", "O2_TRUE_PATH", "O3_TRUE_E5"): emit(a, m, [])
                continue
            t = top12(c).copy()
            t["innov"] = [inn.get((m, x), np.nan) for x in t["code"]]
            t["ret"] = [e5["ret_e5"].get((m, x), np.nan) for x in t["code"]]; t["mfe"] = [e5["mfe"].get((m, x), np.nan) for x in t["code"]]; t["mae"] = [e5["mae"].get((m, x), np.nan) for x in t["code"]]
            t["tpf"] = [float(e5["tp"].get((m, x), False) and e5["mae"].get((m, x), -1) > -0.07) for x in t["code"]]
            t["path"] = t["tpf"] + t["mfe"].fillna(0) - t["mae"].fillna(0).abs()
            sels = {"O0_A3": pick6(t, "sA3"), "O1_TRUE_INNOV": pick6(t.assign(innov=t["innov"].fillna(-9)), "innov"), "O2_TRUE_PATH": pick6(t, "path"), "O3_TRUE_E5": pick6(t.assign(ret=t["ret"].fillna(-9)), "ret")}
            for a, s in sels.items():
                emit(a, m, s); satret.append({"arm": a, "month": m, "sat_ret": float(t[t["code"].isin(s)]["ret"].mean()), "sat_innov": float(t[t["code"].isin(s)]["innov"].mean())})
        pk = pd.DataFrame(rows); pf = V11 / f"p1_oracle_{pool}.parquet"; pk.to_parquet(pf, index=False)
        cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pf), "--tag", "p1oracle"], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-400:]
        A = json.load(open(R / "engine" / f"engine_p1oracle_{pool}.json"))["arms"]; S = pd.DataFrame(satret).groupby("arm")[["sat_ret", "sat_innov"]].mean().round(4)
        out[pool] = {a: {"terminal": A[a]["terminal"], "mdd": A[a]["mdd_daily"], "calmar": A[a]["calmar"], "sat_ret_monthly": float(S.loc[a, "sat_ret"]), "sat_innov": float(S.loc[a, "sat_innov"])} for a in A}
        print(pool, json.dumps(out[pool], indent=1))
    json.dump(out, open(R / "P1_ORACLE_LADDER.json", "w"), indent=1)
if __name__ == "__main__":
    sys.exit(main())

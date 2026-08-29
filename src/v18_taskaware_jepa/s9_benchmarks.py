#!/usr/bin/env python
"""V18.1 three-tier benchmarks: official index (local price series, dividends not included - disclosed),
exposure-matched index+cash twin (daily equity share from strategy ledger), transparent base
(top-4 sector + 20 low-vol + TP, no learning), A3, D1T0. Metrics over the engine window. -> P18_BENCHMARKS.json"""
import json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"; LED = ROOT / "data/v11_causal_audit/ledger"; R = ROOT / "reports/v18_taskaware_jepa"
PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"; ER = ROOT / "reports/v11_causal_audit/engine"; D18 = ROOT / "data/v18_taskaware_jepa"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def perf(nav):
    nav = nav.dropna(); ret = nav.pct_change().dropna(); yrs = len(ret) / 252
    mdd = float((nav / nav.cummax() - 1).min()); cagr = float((nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1)
    m = nav.resample("ME").last().pct_change().dropna()
    return {"terminal": round(float(nav.iloc[-1] / nav.iloc[0]), 4), "cagr": round(cagr, 4), "mdd": round(mdd, 4), "calmar": round(cagr / abs(mdd), 4) if mdd < 0 else None, "sharpe_m": round(float(m.mean() / m.std() * np.sqrt(12)), 3)}
def active_stats(nav, idx):
    m = nav.resample("ME").last().pct_change().dropna(); mi = idx.resample("ME").last().pct_change().dropna()
    a = (m - mi).dropna(); te = float(a.std() * np.sqrt(12))
    return {"excess_ann_pct": round(float(a.mean() * 12) * 100, 2), "tracking_error_ann_pct": round(te * 100, 2), "information_ratio": round(float(a.mean() * 12 / te), 2) if te > 0 else None}
def core_sat_lv(te):
    te = te.copy(); te["lv_rank"] = te["x8_risk"].rank(); pick, cnt = [], {}
    for cap in (4, 6, 999):
        for _, r0 in te.sort_values("lv_rank").iterrows():
            if len(pick) >= 20: break
            if r0["code"] in pick or cnt.get(r0["l1_bucket"], 0) >= cap: continue
            pick.append(r0["code"]); cnt[r0["l1_bucket"]] = cnt.get(r0["l1_bucket"], 0) + 1
        if len(pick) >= 20: break
    return pick
def main():
    out = {}
    for pool, icode in (("1000", "000852"), ("905", "000905")):
        nav_a3 = pd.read_parquet(LED / f"nav_v18_A0_A3_{pool}.parquet"); nav_a3["d"] = pd.to_datetime(nav_a3["d"]); A3 = nav_a3.set_index("d")["nav"]
        nav_d1 = pd.read_parquet(LED / f"nav_v18_C_D1T0_{pool}.parquet"); nav_d1["d"] = pd.to_datetime(nav_d1["d"]); D1 = nav_d1.set_index("d")["nav"]
        idx = pd.read_parquet(ROOT / f"data/wm_execution_v14/index_state_{icode}.parquet")[["date", "close"]]; idx["date"] = pd.to_datetime(idx["date"]); I = idx.set_index("date")["close"].reindex(A3.index).ffill(); I = I / I.iloc[0]
        # exposure-matched twin: daily equity weight from A3 ledger (1 - cash/nav), applied to index returns
        w = (1 - nav_a3.set_index("d")["cash"] / A3).clip(0, 1); ri = I.pct_change().fillna(0)
        twin = (1 + (w.shift(1).fillna(w.iloc[0]) * ri)).cumprod()
        # transparent base: top-4 sector gate + 20 low-vol + TP, no learning
        pkf = D18 / f"bench_picks_{pool}.parquet"
        if not (ER / f"engine_v181bench_{pool}.json").exists():
            meta = json.load(open(FB / f"meta_{pool}.json")); dec = [pd.Timestamp(d) for d in meta["dec"]]
            x = pd.read_parquet(FB / f"feat_{pool}.parquet"); x["signal_date"] = pd.to_datetime(x["signal_date"])
            z2 = pd.read_parquet(FB / f"z2_{pool}.parquet"); z2["signal_date"] = pd.to_datetime(z2["signal_date"])
            rows = []
            for T in dec:
                zt = z2[(z2["signal_date"] == T) & (z2["l1_bucket"] != "UNKNOWN")]; top4 = list(zt.sort_values("ewma3", ascending=False)["l1_bucket"].head(4))
                te = x[(x["signal_date"] == T) & x["l1_bucket"].isin(top4)]
                for c in core_sat_lv(te): rows.append({"arm": "TRANSPARENT_LV20", "month": str(T.date()), "code": c})
            pd.DataFrame(rows).to_parquet(pkf, index=False)
            cp = subprocess.run([PY, str(E), "--pool", pool, "--picksfile", str(pkf), "--tag", "v181bench"], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-300:]
        tb = pd.read_parquet(LED / f"nav_v181bench_TRANSPARENT_LV20_{pool}.parquet"); tb["d"] = pd.to_datetime(tb["d"]); TB = tb.set_index("d")["nav"]
        res = {"INDEX_price": perf(I), "INDEX_note": "official index price series (local); total-return series unavailable locally - dividend yield omitted, disclosed",
               "EXPOSURE_MATCHED_TWIN": perf(twin), "avg_equity_share_A3": round(float(w.mean()), 3),
               "TRANSPARENT_LV20": perf(TB), "A3": perf(A3), "D1T0_FUSION": perf(D1),
               "A3_vs_index": active_stats(A3, I), "D1T0_vs_index": active_stats(D1, I), "TRANSPARENT_vs_index": active_stats(TB, I)}
        out[pool] = res; log(f"{pool}: " + json.dumps({k: v.get("terminal") for k, v in res.items() if isinstance(v, dict) and "terminal" in v}) + f" | A3 vs idx {res['A3_vs_index']}")
    json.dump(out, open(R / "P18_BENCHMARKS.json", "w"), indent=1); log("wrote P18_BENCHMARKS.json")
if __name__ == "__main__": main()

#!/usr/bin/env python
"""True NO_INDUSTRY fixed-specification sensitivity.

This is intentionally stronger than the older NO_SECTOR_GATE arm.  It removes
the sector gate, all industry caps, every Z/F5Z/sector-aggregate model input,
and all industry-relative inputs.  The learner is fit and ranked pool-wide;
the interface remains 14 low-risk core plus 6 predicted-state satellites and
the audited daily engine.  Market-level M features and individual-stock event
features remain allowed.
"""
from __future__ import annotations

import os

import importlib.util
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _release_paths import resolve_source
from sklearn.ensemble import HistGradientBoostingRegressor as HGR

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
P21 = ROOT / "data/v19_dissertation/p21_pit"
FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"
RPT = ROOT / "reports/v19_dissertation"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def select20(te: pd.DataFrame) -> list[str]:
    core = te.sort_values(["x8_risk", "code"]).head(14)["code"].tolist()
    sat = te[~te["code"].isin(core)].sort_values(
        ["score", "code"], ascending=[False, True]).head(6)["code"].tolist()
    return core + sat


def run_pool(pool: str, lag) -> dict:
    feat_path = P21 / f"feat_current_lag0_{pool}.parquet"
    if not feat_path.exists():
        raise FileNotFoundError("run corrected T0 first: " + str(feat_path))
    x = pd.read_parquet(feat_path)
    x["signal_date"] = pd.to_datetime(x["signal_date"])
    meta = json.load(open(FB / f"meta_{pool}.json"))
    all_feats = list(meta["F5"])
    forbidden_prefix = ("z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8",
                        "sec_")
    feats = [f for f in all_feats if not f.startswith(forbidden_prefix)]
    forbidden = sorted(set(all_feats)-set(feats))
    if not forbidden or any(f.startswith(forbidden_prefix) for f in feats):
        raise AssertionError("industry feature exclusion failed")
    anchors = [pd.Timestamp(a) for a in meta["anchors"]]
    dec = [pd.Timestamp(a) for a in meta["dec"]]
    aidx = {a: i for i, a in enumerate(anchors)}
    rows, counts = [], {}
    for n, T in enumerate(dec):
        trmonths = [a for a in anchors if aidx[a] + 4 < aidx[T]]
        tr = x[x["signal_date"].isin(trmonths) & x["innov"].notna()]
        te = x[x["signal_date"].eq(T)].copy()
        if len(tr) < 5000:
            te["score"] = -te["x8_risk"].rank()
        else:
            pred = np.zeros(len(te))
            for seed in (0, 1, 2):
                model = HGR(max_depth=3, max_iter=150,
                            learning_rate=.08, random_state=seed)
                model.fit(tr[feats].fillna(.5).to_numpy(float), tr["innov"])
                pred += model.predict(te[feats].fillna(.5).to_numpy(float))
            te["score"] = te["cur"].to_numpy() + pred/3
        picks = select20(te)
        if len(picks) != 20 or len(set(picks)) != 20:
            raise AssertionError(f"{pool} {T.date()} did not select 20")
        counts[str(T.date())] = len(picks)
        rows += [{"arm": "TRUE_NO_INDUSTRY", "month": str(T.date()),
                  "code": c} for c in picks]
        if (n+1) % 10 == 0:
            log(f"{pool} fit {n+1}/{len(dec)}")
    picks_path = P21 / f"picks_true_no_industry_{pool}.parquet"
    pd.DataFrame(rows).to_parquet(picks_path, index=False)
    tag = "p21true_no_industry"
    cmd = [str(lag.PY), str(lag.ENGINE), "--pool", pool,
           "--picksfile", str(picks_path), "--tag", tag,
           "--ledger_arms", "TRUE_NO_INDUSTRY"]
    cp = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if cp.returncode:
        raise RuntimeError(cp.stdout[-3000:] + "\n" + cp.stderr[-3000:])
    report = ROOT / f"reports/v11_causal_audit/engine/engine_{tag}_{pool}.json"
    perf = json.load(open(report))["arms"]["TRUE_NO_INDUSTRY"]
    return {"pool": pool, "n_months": len(counts),
            "min_names": min(counts.values()),
            "max_names": max(counts.values()),
            "allowed_model_features": feats,
            "excluded_industry_features": forbidden,
            "sector_gate": False, "industry_caps": False,
            "industry_aggregate_features": False,
            "industry_relative_features": False,
            "selection": "pool-wide 14 lowest-risk core + 6 highest predicted-state satellites",
            "picks_file": str(picks_path),
            "engine_12p5bp": perf}


def main():
    lag = load_module("p21_no_industry_engine",
        resolve_source(ROOT, "v19_dissertation/s15_p21_lagged_a3.py"))
    result = {"scope": __doc__, "pools": {}}
    for pool in ("1000", "905"):
        result["pools"][pool] = run_pool(pool, lag)
    out = RPT / "P21_TRUE_NO_INDUSTRY.json"
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()

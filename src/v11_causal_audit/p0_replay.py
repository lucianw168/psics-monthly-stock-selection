#!/usr/bin/env python
"""P0 replay with corrected engine: A3 (V6.1.1 picks), V9 arms, V10 arms; PRE_CORRECTION numbers retained."""
import json, subprocess, sys
from pathlib import Path
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); PY = os.environ.get("PSICS_PYTHON", "python"); E = ROOT / "src/v11_causal_audit/daily_engine_v11.py"; R = ROOT / "reports/v11_causal_audit"
sets = {"A3_V611": "data/hsp_wm_v6/v61_picks_{p}.parquet", "V9": "data/v9_a3_anchored/v9_picks_{p}.parquet", "V10": "data/v10_monetization/v10_picks_{p}.parquet"}
pre = {"1000": {"A3_V611": json.load(open(ROOT / "reports/hierarchical_latent_jepa_wm_v8/V611_BASELINE_1000.json"))["REAL_A3_FIX20_12.5bp"]}, "905": {"A3_V611": json.load(open(ROOT / "reports/hierarchical_latent_jepa_wm_v8/V611_BASELINE_500.json"))["REAL_A3_FIX20_12.5bp"]}}
out = {}
for p in ("1000", "905"):
    out[p] = {}
    for tag, pf in sets.items():
        for cost, suf in (("0.00125", ""), ("0.0025", "_c250")):
            cp = subprocess.run([PY, str(E), "--pool", p, "--picksfile", pf.format(p=p), "--tag", f"p0_{tag}", "--cost", cost], cwd=ROOT, capture_output=True, text=True); assert cp.returncode == 0, cp.stderr[-500:]
            A = json.load(open(R / "engine" / f"engine_p0_{tag}_{p}{suf}.json"))["arms"]
            out[p][f"{tag}@{cost}"] = {a: {k: v[k] for k in ("terminal", "mdd_daily", "calmar")} for a, v in A.items()}
    out[p]["PRE_CORRECTION_A3_V611"] = pre[p]["A3_V611"]
json.dump(out, open(R / "P0_REPLAY_CORRECTED_ENGINE.json", "w"), indent=1)
for p in out:
    a3 = out[p]["A3_V611@0.00125"]["A3_FIX20"]; print(p, "A3 corrected", a3, "| PRE", {k: pre[p]["A3_V611"][k] for k in ("terminal", "mdd_daily", "calmar")})
    print("   V9:", {a: v["terminal"] for a, v in out[p]["V9@0.00125"].items()}); print("   V10:", {a: (v["terminal"], v["calmar"]) for a, v in out[p]["V10@0.00125"].items()})

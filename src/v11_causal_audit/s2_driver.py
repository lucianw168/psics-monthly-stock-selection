#!/usr/bin/env python
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); PY = os.environ.get("PSICS_PYTHON", "python"); S = str(ROOT / "src/v11_causal_audit/s2_rep_ablation.py"); MOD = ROOT / "data/v11_causal_audit/models"; LOG = ROOT / "logs/v11_causal_audit"
jobs = [(arm, p, y, s) for arm in ("R3", "R0", "R1", "R2", "R4") for p in ("1000", "905") for y in (2021, 2022, 2023, 2024, 2025) for s in (0, 1, 2)]
def run(j):
    arm, p, y, s = j; tag = f"{arm}_{p}_{y}_s{s}"
    if (MOD / f"resid_{tag}.json").exists(): return tag, "skip"
    with open(LOG / f"rep_{tag}.log", "w") as lf:
        cp = subprocess.run([PY, S, "--arm", arm, "--pool", p, "--year", str(y), "--seed", str(s)], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env={"OMP_NUM_THREADS": "4", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"})
    return tag, "ok" if cp.returncode == 0 else f"fail{cp.returncode}"
t0 = time.time(); res = {}
with ThreadPoolExecutor(max_workers=3) as ex:
    for tag, st in ex.map(run, jobs): res[tag] = st; print(f"[{time.strftime('%H:%M:%S')}] {tag}: {st}", flush=True)
json.dump({"results": res, "minutes": (time.time() - t0) / 60}, open(ROOT / "reports/v11_causal_audit/s2_driver_summary.json", "w"), indent=1); print("driver done")

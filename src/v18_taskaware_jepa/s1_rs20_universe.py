#!/usr/bin/env python
"""V18 P1 — universe realized-future target-encoder latents rs_20 (+ keep ps_20 alignment).
For each (pool, year, seed 0): TARGET encoder at t+20 for all test-window members. Diagnostic only (future info)."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT / "src/shared_jepa"))
from jepa_model import HierEncoder
from s2_jepa_train import Data
V8D = ROOT / "data/hierarchical_latent_jepa_wm_v8"; MOD = V8D / "models"; OUT = ROOT / "data/v18_taskaware_jepa"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def main():
    pool = sys.argv[1]; dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    for year in (2021, 2022, 2023, 2024, 2025):
        tag = f"{pool}_{year}_s0"
        of = OUT / f"rs20_{tag}.npz"
        if of.exists() or not (MOD / f"jepa_{tag}.pt").exists(): continue
        D = Data(pool, year); ck = torch.load(MOD / f"jepa_{tag}.pt", map_location=dev)
        tgt = HierEncoder(2 * D.F, 2 * D.Fs, 2 * D.Fm).to(dev); tgt.load_state_dict(ck["tgt"]); tgt.eval()
        T, C = D.teT, D.teC; ok = (T + 20) < len(D.days); T, C = T[ok], C[ok]
        outs = {"t": [], "code": [], "rs20": []}
        with torch.no_grad():
            for i in range(0, len(T), 2048):
                Tb, Cb = T[i:i + 2048], C[i:i + 2048]
                xs, _, _, sid, _ = D.batch(Tb, Cb, offset=20)
                z = tgt.encode_stock(torch.tensor(xs, device=dev)).cpu().numpy()
                outs["t"].append(Tb); outs["code"].append(Cb); outs["rs20"].append(z)
        np.savez_compressed(of, **{k: np.concatenate(v) for k, v in outs.items()}, days=np.array([str(d.date()) for d in D.days]), codes=np.array(D.codes))
        log(f"{tag}: {len(T):,} rows rs20")
if __name__ == "__main__": main()

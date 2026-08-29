#!/usr/bin/env python
"""Dissertation figures (English, Arial-family). Writes data/v19_dissertation/figures/*.png at 200dpi."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); LED = ROOT / "data/v11_causal_audit/ledger"; F = ROOT / "data/v19_dissertation/figures"
def nav(tag, arm, pool):
    n = pd.read_parquet(LED / f"nav_{tag}_{arm}_{pool}.parquet"); n["d"] = pd.to_datetime(n["d"]); return n.set_index("d")["nav"]
# Fig NAV: A3 vs fused (N4) both pools
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for ax, pool, nm in ((axes[0], "1000", "CSI 1000"), (axes[1], "905", "CSI 500")):
    a3 = nav("v16", "A0_A3", pool); n4 = nav("v16", "N4_HGB_F5LAT", pool)
    ax.plot(a3.index, a3.values, label="A3 baseline (handcrafted states)", lw=1.2, color="#1f4e79")
    ax.plot(n4.index, n4.values, label="Fused readout (states + JEPA latents)", lw=1.2, color="#c05316")
    ax.set_title(f"{nm}: net asset value, 12.5 bp costs", fontsize=10); ax.legend(fontsize=8, frameon=False); ax.set_ylabel("NAV (initial = 1)")
fig.tight_layout(); fig.savefig(F / "fig_nav_fusion.png", bbox_inches="tight"); plt.close(fig)
# Fig isonull: V17 paired-Delta null + label-info null (1000)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
dts, lat_t = [], []
for f in sorted(glob.glob(str(ROOT / "data/v17_fwm_fusion/iso_1000_N*.json"))):
    d = json.load(open(f)); dts.append(d["LAT"]["terminal"] - d["F5"]["terminal"]); lat_t.append(d["LAT"]["terminal"])
axes[0].hist(lat_t, bins=30, color="#9db8d2", edgecolor="white"); axes[0].axvline(3.9336, color="#c00000", lw=1.6)
axes[0].set_title("Label information: fused readout vs 199 label-shuffled retrains", fontsize=9); axes[0].set_xlabel("terminal wealth (twin machinery)"); axes[0].annotate("real labels\np = 0.005", xy=(3.9336, 12), color="#c00000", fontsize=8, ha="right")
axes[1].hist(dts, bins=30, color="#9db8d2", edgecolor="white"); axes[1].axvline(0.0284, color="#c00000", lw=1.6)
axes[1].set_title("Latent increment: paired Δ(terminal), same shuffled labels", fontsize=9); axes[1].set_xlabel("Δ terminal (latents − states-only)"); axes[1].annotate("real Δ = +0.028\np = 0.170", xy=(0.0284, 10), color="#c00000", fontsize=8, ha="left")
fig.tight_layout(); fig.savefig(F / "fig_isonull.png", bbox_inches="tight"); plt.close(fig)
# Fig breakpoint probes
P = json.load(open(ROOT / "reports/v18_taskaware_jepa/P18_BREAKPOINT.json"))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
probes = [("F5+Z_PLUS", "+ realised future latent $z^+$"), ("F5+Z_HAT", "+ predicted latent $\\hat z$"), ("F5+RESID", "+ residual $z^+ - \\hat z$")]
for ax, task, ttl, key in ((axes[0], "e5", "20-day trade return: Δ rank-IC over states-only baseline", "delta_ic_vs_F5"), (axes[1], "dir", "TP-first vs stop-first direction: Δ AUC", "delta_auc_vs_F5")):
    w = 0.35
    for i, (pool, col) in enumerate((("1000", "#1f4e79"), ("905", "#c05316"))):
        vals = [P[pool][p][task][key] for p, _ in probes]
        ax.bar(np.arange(3) + (i - 0.5) * w, vals, w, color=col, label=f"CSI {'1000' if pool=='1000' else '500'}")
    ax.set_xticks(range(3)); ax.set_xticklabels([lbl for _, lbl in probes], fontsize=8); ax.axhline(0, color="black", lw=0.6); ax.set_title(ttl, fontsize=9); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(F / "fig_breakpoint.png", bbox_inches="tight"); plt.close(fig)
print("figures written:", sorted(p.name for p in F.glob("fig_*.png")))

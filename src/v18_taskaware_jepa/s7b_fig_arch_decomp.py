#!/usr/bin/env python
"""Architecture diagram + persistence/innovation decomposition figure."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "figure.dpi": 200})
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); F = ROOT / "data/v19_dissertation/figures"
# Architecture
fig, ax = plt.subplots(figsize=(9.5, 5.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
def box(x, y, w, h, txt, fc, fs=8.5, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="#666666", lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color="#444444", lw=1.0))
box(0.3, 8.4, 4.4, 1.2, "Handcrafted state features $F_5$ (71 dims)\nfund flow · chip distribution · limit-up ecology\nsector $Z_9$ · market $M_7$ (point-in-time ranks)", "#dbe6f1")
box(5.3, 8.4, 4.4, 1.2, "Self-supervised JEPA latents (216 dims)\nTCN encoders (stock / sector / market, 60-day)\n$z_w,z_s,z_{sec},z_m$ + predicted futures $\\hat z_{t+5..20}$", "#f5e1d2")
box(5.3, 6.7, 4.4, 1.1, "Dynamics layer: latent predictor $P(z_t,h)$\nEMA target encoder · VICReg anti-collapse", "#f5e1d2")
box(0.3, 4.9, 9.4, 1.2, "Read-out layer: gradient-boosted trees on $[F_5 \\oplus z]$\ntarget = state innovation  $y_t = \\bar{s}_{t+5..t+20} - s_t$  $\\Rightarrow$  score $= s_t + \\hat{y}_t$", "#dce9d5")
box(0.3, 3.1, 9.4, 1.2, "Action / monetisation layer: top-4 sector gate $\\rightarrow$ 14 low-volatility core (risk budget)\n+ 6 score-ranked satellites (sector cap 2) $\\rightarrow$ +10% close-confirmed profit-taking $\\rightarrow$ monthly rebalance", "#efe6c8")
box(0.3, 1.3, 9.4, 1.2, "Safety layer: product defaults to the A3 baseline · pre-frozen non-inferiority gates\nisomorphic permutation nulls before any superiority claim · no single-trade interventions", "#e8d5e0")
arrow(2.5, 8.4, 3.6, 6.1); arrow(7.5, 8.4, 7.5, 7.8); arrow(7.5, 6.7, 6.4, 6.1); arrow(5.0, 4.9, 5.0, 4.3); arrow(5.0, 3.1, 5.0, 2.5)
ax.set_title("Value-aware predictive-state world model: five-layer architecture", fontsize=11)
fig.savefig(F / "fig_architecture.png", bbox_inches="tight"); plt.close(fig)
# Decomposition (sector level, V14): IC vs sector return of persistence / realized future state / predicted / innovation part
d1 = pd.read_parquet(ROOT / "data/v14_sector_wm/sector_dataset_1000.parquet") if (ROOT / "data/v14_sector_wm/sector_dataset_1000.parquet").exists() else None
labels = ["current state\n(persistence)", "realised future\nstate", "predictable part\n(WM prediction)", "innovation part\n(future − current)"]
vals_1000 = [-0.014, 0.508, -0.029, 0.341]; vals_905 = [-0.009, 0.537, -0.001, 0.339]
fig, ax = plt.subplots(figsize=(7.2, 3.4)); w = 0.35
ax.bar(np.arange(4) - w / 2, vals_1000, w, color="#1f4e79", label="CSI 1000"); ax.bar(np.arange(4) + w / 2, vals_905, w, color="#c05316", label="CSI 500")
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.5); ax.axhline(0, color="black", lw=0.6)
ax.set_ylabel("within-month IC vs next-month sector return"); ax.legend(frameon=False, fontsize=8.5)
ax.set_title("Sector level: return information lives in the unpredictable innovation component", fontsize=9.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(F / "fig_decomposition.png", bbox_inches="tight"); plt.close(fig)
print("arch+decomp written")

#!/usr/bin/env python3
"""Submission-revision figures.

The architecture diagram deliberately separates the primary SICS strategy
from the exploratory JEPA augmentation and makes the 14-core/6-satellite
attribution boundary visually explicit.
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch


import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "data/v19_dissertation/figures/fig_architecture.png"


def box(ax, xy, wh, title, text, face, edge="#334155", dashed=False):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.6,
        linestyle="--" if dashed else "-",
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color="#111827")
    ax.text(x + w / 2, y + h * 0.35, text, ha="center", va="center",
            fontsize=9.8, color="#111827", linespacing=1.22)
    return patch


def arrow(ax, start, end, dashed=False):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", lw=1.8,
                                linestyle="--" if dashed else "-",
                                color="#475569", mutation_scale=14))


def main():
    fig, ax = plt.subplots(figsize=(12, 7), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.04, 0.955, "Panel A — Predictive State-Innovation Core–Satellite Strategy (primary)",
            fontsize=16, fontweight="bold", color="#0f172a", va="top")
    box(ax, (0.04, 0.69), (0.19, 0.17), "Perception",
        "71 historically aligned states\n(stock, sector, market)", "#dbeafe")
    box(ax, (0.29, 0.69), (0.19, 0.17), "Forecast",
        "Gradient boosting predicts\none-month state\ninnovation", "#dbeafe")
    box(ax, (0.54, 0.69), (0.17, 0.17), "Sector gate",
        "Four sectors selected by\na transparent smoothed\nstate", "#e0f2fe")
    box(ax, (0.77, 0.69), (0.19, 0.17), "Portfolio",
        "14 low-volatility core\n+ 6 forecast-ranked\nsatellites", "#dcfce7")
    arrow(ax, (0.23, 0.775), (0.29, 0.775))
    arrow(ax, (0.48, 0.775), (0.54, 0.775))
    arrow(ax, (0.71, 0.775), (0.77, 0.775))

    box(ax, (0.24, 0.49), (0.52, 0.12), "Execution and risk interface",
        "Next-open entry; trading costs and price-limit constraints;\n"
        "+10% close-confirmed profit-taking at the next fillable open; monthly reselection",
        "#f0fdf4")
    arrow(ax, (0.865, 0.69), (0.72, 0.61))
    ax.text(0.785, 0.64, "only 6/20 names\nuse the learned score",
            fontsize=9.5, color="#9a3412", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=.25", fc="#fff7ed", ec="#fb923c"))

    ax.plot([0.04, 0.96], [0.42, 0.42], color="#cbd5e1", lw=1.2)
    ax.text(0.04, 0.385, "Panel B — optional self-supervised augmentation (exploratory)",
            fontsize=15, fontweight="bold", color="#7c5c00", va="top")
    box(ax, (0.08, 0.11), (0.25, 0.18), "Sequence inputs",
        "60-day stock, sector and\nmarket histories", "#fff7d6", dashed=True)
    box(ax, (0.39, 0.11), (0.25, 0.18), "Joint-embedding encoders",
        "Predict future latent states\nwithout return labels", "#fff7d6", dashed=True)
    box(ax, (0.70, 0.11), (0.25, 0.18), "Feature augmentation",
        "120 out-of-sample latents\nare added to the same\nforecast read-out", "#fff7d6", dashed=True)
    arrow(ax, (0.33, 0.20), (0.39, 0.20), dashed=True)
    arrow(ax, (0.64, 0.20), (0.70, 0.20), dashed=True)
    ax.text(0.52, 0.035,
            "Headline PSICS performance corresponds to Panel A; Panel B is evaluated separately for incremental attribution.",
            ha="center", va="bottom", fontsize=10.5, color="#475569")

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT)

    # Full-retrain PSICS label-permutation distributions.  Each JSON shard
    # contains non-overlapping replicas from the frozen 199-run experiment.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=220)
    for ax, pool, label in zip(axes, ("1000", "905"), ("CSI 1000", "CSI 500")):
        vals = []
        for path in sorted((ROOT / "data/v5_submission").glob(f"sics_batch_{pool}_*.json")):
            payload = json.loads(path.read_text())
            vals.extend(float(v["calmar"]) for v in payload.values())
        vals = vals[:199]
        real_payload = json.loads(
            (ROOT / f"data/v5_submission/sics_real_{pool}.json").read_text())
        real = float(real_payload["SICS_REAL"]["calmar"])
        median = float(pd.Series(vals).median())
        ax.hist(vals, bins=18, color="#9bb7cf", edgecolor="white", alpha=.95)
        ax.axvline(real, color="#b62524", lw=2.6, label=f"PSICS = {real:.2f}")
        ax.axvline(median, color="#173f6d", lw=2.1, ls="--",
                   label=f"null median = {median:.2f}")
        ax.set_title(label)
        ax.set_xlabel("Calmar ratio")
        ax.set_ylabel("Replicates")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    null_path = OUT.parent / "fig_psics_label_nulls.png"
    fig.tight_layout()
    fig.savefig(null_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(null_path)

    bench = pd.read_parquet(
        ROOT / "data/benchmark_world_model_daily_v1/benchmark_total_return_day.parquet")
    bench["date"] = pd.to_datetime(bench["date"])
    for pool, code, label in (("1000", "000852", "CSI 1000"),
                              ("905", "000905", "CSI 500")):
        nav = pd.read_parquet(
            ROOT / f"data/v11_causal_audit/ledger/nav_v18_A0_A3_{pool}.parquet")
        nav["d"] = pd.to_datetime(nav["d"])
        s = nav.set_index("d")["nav"].sort_index()
        b = bench[bench["bench"] == code].set_index("date")["tr_close"]
        px = pd.read_parquet(
            ROOT / f"data/wm_execution_v14/index_state_{code}.parquet")
        px["date"] = pd.to_datetime(px["date"])
        px = px.set_index("date")
        first = s.index[0]
        tr_open0 = float(b.loc[first] * px.loc[first, "open"] / px.loc[first, "close"])
        idx = b.reindex(s.index).ffill() / tr_open0
        sdd = s / s.cummax() - 1
        idd = idx / idx.cummax() - 1

        fig, (a0, a1) = plt.subplots(2, 1, figsize=(11.5, 6.3), dpi=220,
                                     sharex=True,
                                     gridspec_kw={"height_ratios": [2.2, 1], "hspace": .08})
        a0.plot(s.index, s, color="#c43b2b", lw=2.1, label="PSICS")
        a0.plot(idx.index, idx, color="#2c3e50", lw=1.8,
                label=f"{label} total-return proxy (buy-and-hold)")
        a0.set_ylabel("NAV (initial = 1)")
        a0.set_title(f"{label}: PSICS versus next-open-aligned buy-and-hold, 12.5 bp costs")
        a0.legend(frameon=False, loc="upper left")
        a0.grid(alpha=.18)
        a1.fill_between(sdd.index, sdd * 100, 0, color="#c43b2b", alpha=.35,
                        label="PSICS drawdown")
        a1.plot(idd.index, idd * 100, color="#2c3e50", lw=1.5,
                label="Index drawdown")
        a1.axhline(0, color="#475569", lw=.8)
        a1.set_ylabel("Drawdown (%)")
        a1.grid(alpha=.18)
        a1.legend(frameon=False, loc="lower left", ncol=2)
        for a in (a0, a1):
            a.spines[["top", "right"]].set_visible(False)
        path = OUT.parent / f"fig_sics_aligned_{pool}.png"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()

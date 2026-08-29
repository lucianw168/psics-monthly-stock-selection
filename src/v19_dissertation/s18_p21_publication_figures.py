#!/usr/bin/env python
"""Publication figures for PSICS against official close TR benchmarks.

The official close total-return index is the primary public benchmark.  The
next-open series used elsewhere is an engineered timing sensitivity, not an
official intraday total-return index.  An exposure-matched official-index/cash
accounting twin is shown separately to make the effect of idle cash visible.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from s15_p21_nonlag_robustness import (
    ROOT, exposure_matched_twin, nav_of, official_close_total_return,
)


OUT = ROOT / "data/v19_dissertation/figures_v7"
OUT.mkdir(parents=True, exist_ok=True)


def draw(pool: str) -> None:
    name = {"1000": "CSI 1000", "905": "CSI 500"}[pool]
    strategy, ledger = nav_of(pool)
    official = official_close_total_return(pool, strategy.index)
    twin, _ = exposure_matched_twin(pool, ledger)

    # Put every series on the first strategy-ledger date.  The official line is
    # close-only; the strategy enters at the open, so their first-session timing
    # difference remains disclosed in the caption rather than hidden by a
    # synthetic intraday total-return observation.
    s = strategy / strategy.iloc[0]
    o = official / official.iloc[0]
    t = twin / twin.iloc[0]
    dd = lambda x: x / x.cummax() - 1

    fig, axes = plt.subplots(
        2, 1, figsize=(9.2, 6.2), dpi=220, sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.08},
    )
    ax, dx = axes
    colors = {"psics": "#b42318", "index": "#17365d", "twin": "#6b7280"}
    ax.plot(s.index, s, color=colors["psics"], lw=2.1, label="PSICS")
    ax.plot(o.index, o, color=colors["index"], lw=1.7,
            label=f"{name} official close total-return index")
    ax.plot(t.index, t, color=colors["twin"], lw=1.4, ls="--",
            label="Exposure-matched official-index/cash twin")
    ax.set_ylabel("Net asset value (initial = 1)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)
    ax.grid(alpha=0.22)
    ax.set_title(f"PSICS and official {name} total-return comparators", pad=9)

    for series, label, colour, style in [
        (s, "PSICS", colors["psics"], "-"),
        (o, "Official index", colors["index"], "-"),
        (t, "Exposure twin", colors["twin"], "--"),
    ]:
        dx.plot(series.index, 100 * dd(series), color=colour, lw=1.35,
                ls=style, label=label)
    dx.axhline(0, color="#111827", lw=0.65)
    dx.set_ylabel("Drawdown (%)")
    dx.set_xlabel("Date")
    dx.grid(alpha=0.22)
    dx.legend(frameon=False, loc="lower left", fontsize=8.3, ncol=3)

    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_psics_official_{pool}.png", dpi=360,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"fig_psics_official_{pool}.svg",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def calendar_metrics_from_nav(path: Path) -> tuple[float, float]:
    """Return terminal wealth and calendar-span Calmar from a daily NAV."""
    d = pd.read_parquet(path)
    d["d"] = pd.to_datetime(d["d"])
    s = d.set_index("d")["nav"].sort_index().dropna()
    start = s.index[0] - pd.Timedelta(days=1)
    s = pd.concat([pd.Series([1.0], index=[start]), s])
    terminal = float(s.iloc[-1] / s.iloc[0])
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = terminal ** (1.0 / years) - 1.0
    mdd = float((s / s.cummax() - 1.0).min())
    return terminal, cagr / abs(mdd)


def draw_calendar_nulls() -> None:
    """Draw the paper-facing 199-replicate calendar-Calmar distributions."""
    ledger = ROOT / "data/v11_causal_audit/ledger"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=220)
    for ax, pool, label in zip(
        axes, ("1000", "905"), ("CSI 1000", "CSI 500")
    ):
        paths = sorted(ledger.glob(f"nav_v5b{pool}*_N*_{pool}.parquet"))
        if len(paths) != 199:
            raise AssertionError(f"{pool}: expected 199 null NAVs, found {len(paths)}")
        values = np.asarray([calendar_metrics_from_nav(p)[1] for p in paths])
        real = calendar_metrics_from_nav(
            ledger / f"nav_v18_A0_A3_{pool}.parquet"
        )[1]
        median = float(np.median(values))
        ax.hist(values, bins=18, color="#9bb7cf", edgecolor="white", alpha=.95)
        ax.axvline(real, color="#b62524", lw=2.6,
                   label=f"PSICS = {real:.2f}")
        ax.axvline(median, color="#173f6d", lw=2.1, ls="--",
                   label=f"null median = {median:.2f}")
        ax.set_title(label)
        ax.set_xlabel("Calendar-span Calmar ratio")
        ax.set_ylabel("Replicates")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    fig.tight_layout()
    fig.savefig(OUT / "fig_psics_calendar_label_nulls.png", dpi=360,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig_psics_calendar_label_nulls.svg",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    for p in ("1000", "905"):
        draw(p)
    draw_calendar_nulls()

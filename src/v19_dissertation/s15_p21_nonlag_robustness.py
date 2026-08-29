#!/usr/bin/env python
"""P21 non-training robustness evidence pack.

This helper deliberately does not fit a model, change a portfolio, or touch the
dissertation.  It freezes three diagnostics that can be computed from existing
artifacts:

1. conditional monthly-return diagnostics after excluding (a) every decision
   date that coincides with a constituent snapshot and (b) only coincidences
   where the constituent *set* actually changed;
2. the official close total-return benchmark and an exposure-matched official
   total-return-index/cash twin; and
3. a concise audit summary of the current-vintage hfq factor pipeline.

The snapshot exclusions are not continuous tradable counterfactual NAVs.  They
are explicitly labelled conditional return diagnostics: removing a month and
then multiplying the surviving months would splice non-contiguous paths.
"""
from __future__ import annotations

import os

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from _release_paths import resolve_source


ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
REPORT = ROOT / "reports/v19_dissertation/P21_NONLAG_ROBUSTNESS.json"
P20_AUDIT = ROOT / "reports/v19_dissertation/P20_REVISION_AUDIT.json"
LEDGER = ROOT / "data/v11_causal_audit/ledger"
WEIGHTS = ROOT / "data/monthly_sector_wm_v1/raw_tushare"
BENCHMARK = ROOT / "data/benchmark_world_model_daily_v1/benchmark_total_return_day.parquet"
FACTOR_DIR = ROOT / "data/ashare_p0/adj_factor_true"
CANONICAL_AUDIT = ROOT / "data/audit/ashare_v9_1/S1b_canonical_v2.json"
CANONICAL_SCRIPT = resolve_source(
    ROOT, "v91_s1b_canonical_v2.py", env_var="PSICS_CANONICAL_SCRIPT")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def nav_of(pool: str) -> tuple[pd.Series, pd.DataFrame]:
    path = LEDGER / f"nav_v18_A0_A3_{pool}.parquet"
    frame = pd.read_parquet(path)
    frame["d"] = pd.to_datetime(frame["d"])
    frame = frame.sort_values("d").set_index("d")
    nav = frame["nav"].copy()
    initial_date = nav.index[0] - pd.Timedelta(days=1)
    nav = pd.concat([pd.Series([1.0], index=[initial_date]), nav])
    return nav, frame


def monthly(nav: pd.Series) -> pd.Series:
    return nav.resample("ME").last().pct_change().dropna()


def cblock(values: pd.Series | np.ndarray, block: int,
           n: int = 10_000, seed: int = 20260829) -> dict:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        raise ValueError("circular block bootstrap received no finite values")
    rng = np.random.default_rng(seed + block)
    starts = rng.integers(0, len(a),
                          size=(n, int(np.ceil(len(a) / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :])
    idx = idx.reshape(n, -1)[:, :len(a)] % len(a)
    draws = a[idx].mean(axis=1)
    return {
        "n_draws": n,
        "block_months": block,
        "mean_pct_per_month": round(float(a.mean()) * 100, 4),
        "ci95_pct_per_month": [
            round(float(x) * 100, 4)
            for x in np.quantile(draws, [0.025, 0.975])
        ],
    }


def path_metrics(nav: pd.Series) -> dict:
    nav = nav.dropna().sort_index()
    nav = nav / nav.iloc[0]
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    mr = monthly(nav)
    terminal = float(nav.iloc[-1])
    cagr = terminal ** (1 / years) - 1
    mdd = float((nav / nav.cummax() - 1).min())
    vol = float(mr.std(ddof=1) * np.sqrt(12))
    return {
        "window": [str(nav.index[0].date()), str(nav.index[-1].date())],
        "terminal": round(terminal, 4),
        "cagr_pct": round(cagr * 100, 2),
        "vol_ann_pct": round(vol * 100, 2),
        "mdd_pct": round(mdd * 100, 2),
        "calmar": round(cagr / abs(mdd), 3) if mdd < 0 else None,
        "monthly_win_rate": round(float((mr > 0).mean()), 4),
    }


def official_close_total_return(pool: str, index: pd.DatetimeIndex) -> pd.Series:
    code = {"1000": "000852", "905": "000905"}[pool]
    bench = pd.read_parquet(BENCHMARK)
    bench["date"] = pd.to_datetime(bench["date"])
    tr = (bench[bench["bench"] == code]
          .set_index("date")["tr_close"].sort_index())
    out = tr.reindex(index).ffill().bfill()
    if out.isna().any():
        raise AssertionError(f"official TR series incomplete for {pool}")
    return out / out.iloc[0]


def exposure_matched_twin(pool: str, ledger: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Official-TR/cash twin following the established V18 construction.

    The official close-to-close total-return index return is multiplied by the
    strategy's lagged end-of-day equity share.  The first ledger row is the
    normalized start and therefore carries zero return.  Cash earns zero.
    """
    code = {"1000": "000852", "905": "000905"}[pool]
    bench = pd.read_parquet(BENCHMARK)
    bench["date"] = pd.to_datetime(bench["date"])
    tr = (bench[bench["bench"] == code]
          .set_index("date")["tr_close"].sort_index()
          .reindex(ledger.index).ffill().bfill())
    idx = tr / tr.iloc[0]
    equity_share = (1 - ledger["cash"] / ledger["nav"]).clip(0, 1)
    index_ret = idx.pct_change().fillna(0)
    applied_share = equity_share.shift(1).fillna(equity_share.iloc[0])
    twin = (1 + applied_share * index_ret).cumprod()
    return twin, equity_share


def parse_snapshot_changes(pool: str, same_day_dates: list[str]) -> list[dict]:
    code = {"1000": "000852", "905": "000905"}[pool]
    path = WEIGHTS / f"index_weight_{code}.csv"
    w = pd.read_csv(path, dtype={"con_code": str, "trade_date": str})
    w["trade_date"] = pd.to_datetime(w["trade_date"], format="%Y%m%d")
    dates = pd.DatetimeIndex(sorted(w["trade_date"].unique()))
    by_date = {
        d: set(w.loc[w["trade_date"] == d, "con_code"].dropna())
        for d in dates
    }
    rows = []
    for value in same_day_dates:
        current = pd.Timestamp(value)
        earlier = dates[dates < current]
        prior = earlier[-1] if len(earlier) else pd.NaT
        if current not in by_date:
            rows.append({
                "decision_and_snapshot_date": value,
                "snapshot_present": False,
                "prior_snapshot_date": None,
                "membership_set_changed": None,
            })
            continue
        cur_set = by_date[current]
        old_set = by_date[prior] if pd.notna(prior) else set()
        added = sorted(cur_set - old_set)
        dropped = sorted(old_set - cur_set)
        rows.append({
            "decision_and_snapshot_date": value,
            "snapshot_present": True,
            "prior_snapshot_date": str(prior.date()) if pd.notna(prior) else None,
            "n_constituents": len(cur_set),
            "n_added": len(added),
            "n_dropped": len(dropped),
            "membership_set_changed": bool(added or dropped),
            "added_codes": added,
            "dropped_codes": dropped,
        })
    return rows


def next_return_month(signal_date: str) -> pd.Timestamp:
    return (pd.Timestamp(signal_date).to_period("M") + 1).to_timestamp("M")


def conditional_exclusion(strategy_nav: pd.Series, index_nav: pd.Series,
                          signal_dates: list[str], label: str) -> dict:
    strategy, benchmark = monthly(strategy_nav).align(monthly(index_nav), join="inner")
    original = pd.concat([strategy.rename("strategy"),
                          benchmark.rename("benchmark")], axis=1).dropna()
    excluded_targets = pd.DatetimeIndex([next_return_month(d) for d in signal_dates])
    excluded = original.index.intersection(excluded_targets)
    kept = original.loc[~original.index.isin(excluded)].copy()
    active = kept["strategy"] - kept["benchmark"]
    return {
        "label": label,
        "interpretation": (
            "Conditional monthly-return diagnostic only; it is not a continuous "
            "tradable counterfactual NAV and no terminal wealth is reported."
        ),
        "signal_dates_excluded": signal_dates,
        "ensuing_return_month_ends_excluded": [str(d.date()) for d in excluded],
        "n_months_original": int(len(original)),
        "n_months_excluded": int(len(excluded)),
        "n_months_remaining": int(len(kept)),
        "strategy_mean_pct_per_month": round(float(kept["strategy"].mean()) * 100, 4),
        "benchmark_mean_pct_per_month": round(float(kept["benchmark"].mean()) * 100, 4),
        "active_mean_pct_per_month": round(float(active.mean()) * 100, 4),
        "active_arithmetic_annualized_pct": round(float(active.mean()) * 1200, 4),
        "active_block_bootstrap": {
            str(block): cblock(active, block) for block in (3, 6, 12)
        },
    }


def monthly_active_comparison(strategy_nav: pd.Series,
                              comparator_nav: pd.Series) -> dict:
    strategy, comparator = monthly(strategy_nav).align(
        monthly(comparator_nav), join="inner")
    active = (strategy - comparator).dropna()
    return {
        "n_months": int(len(active)),
        "active_mean_pct_per_month": round(float(active.mean()) * 100, 4),
        "active_arithmetic_annualized_pct": round(float(active.mean()) * 1200, 4),
        "active_block_bootstrap": {
            str(block): cblock(active, block) for block in (3, 6, 12)
        },
    }


def factor_audit_summary() -> dict:
    audit_path = FACTOR_DIR / "AUDIT/A_factor_audit.json"
    pull_path = FACTOR_DIR / "pull_audit.json"
    audit = json.load(audit_path.open())
    pull = json.load(pull_path.open())
    canonical = json.load(CANONICAL_AUDIT.open())
    factor_path = FACTOR_DIR / "hfq_factors.parquet"
    applied_path = FACTOR_DIR / "factor_applied_with_segments.parquet"
    return {
        "assessment": "PIT_COMPATIBLE_CURRENT_VINTAGE_NOT_VINTAGE_PROVEN",
        "source_and_vintage": audit["A1_provenance"],
        "download_summary": pull,
        "local_asof_application": audit["A6_factor_timing"],
        "lifecycle_segmentation": audit["A7_lifecycle"],
        "independent_vendor_return_check": audit["A2_two_source"],
        "corporate_action_day_check": audit["A3_action_days"],
        "canonical_panel_coverage": canonical["S1b_field_coverage"],
        "canonical_rows_without_factor": canonical["S1b_no_factor"],
        "what_is_established": (
            "Within the downloaded current-vintage hfq table, factors are joined "
            "backward by effective date, no future-dated factor is applied or "
            "backfilled, and adjusted returns closely agree with a second current-"
            "vintage vendor, including sampled corporate-action dates."
        ),
        "what_is_not_established": (
            "Neither vendor source is a historical vintage archive.  These checks "
            "therefore do not prove that the factor values available on each past "
            "decision date were identical to the values retrieved in 2026."
        ),
        "minimum_stronger_test": (
            "Construct a causal running factor from raw closes and contemporaneous "
            "official preclose_off on each action date, then rebuild price-derived "
            "features and rerun the frozen walk-forward strategy."
        ),
        "hashes": {
            "hfq_factors_parquet": sha256(factor_path),
            "factor_applied_with_segments_parquet": sha256(applied_path),
            "factor_audit_json": sha256(audit_path),
            "canonical_v2_builder": sha256(CANONICAL_SCRIPT),
            "canonical_v2_audit_json": sha256(CANONICAL_AUDIT),
        },
    }


def main() -> None:
    p20 = json.load(P20_AUDIT.open())
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Read-only recombination of frozen artifacts; no model fit, parameter "
            "selection, portfolio rerun, or dissertation edit."
        ),
        "method_limits": {
            "snapshot_exclusion": (
                "The exclusion tables condition the observed monthly return sample; "
                "a future engine stage is required to simulate carrying the prior "
                "portfolio through a skipped rebalance."
            ),
            "exposure_twin": (
                "The twin is an accounting comparator using the strategy's observed "
                "end-of-day equity share, the official close-to-close total-return "
                "index return, and zero cash yield; it is not an independently "
                "implementable timing strategy."
            ),
        },
        "pools": {},
        "hfq_factor_audit": factor_audit_summary(),
        "input_hashes": {
            "P20_REVISION_AUDIT": sha256(P20_AUDIT),
            "official_total_return_benchmark": sha256(BENCHMARK),
        },
    }

    for pool in ("1000", "905"):
        timing = p20["constituent_snapshot_timing"][pool]
        same_dates = timing["same_day_dates"]
        changes = parse_snapshot_changes(pool, same_dates)
        changed_dates = [
            row["decision_and_snapshot_date"] for row in changes
            if row.get("membership_set_changed") is True
        ]
        strategy_nav, ledger = nav_of(pool)
        close_index = official_close_total_return(pool, strategy_nav.index)
        twin, exposure = exposure_matched_twin(pool, ledger)
        code = {"1000": "000852", "905": "000905"}[pool]
        weights_path = WEIGHTS / f"index_weight_{code}.csv"

        out["pools"][pool] = {
            "constituent_snapshot_provenance": {
                **timing,
                "weight_file": str(weights_path.relative_to(ROOT)),
                "weight_file_sha256": sha256(weights_path),
                "same_day_set_comparisons": changes,
                "n_same_day_snapshots_with_membership_set_change": len(changed_dates),
                "same_day_dates_with_membership_set_change": changed_dates,
            },
            "snapshot_collision_diagnostics": {
                "exclude_all_same_day_snapshot_decisions": conditional_exclusion(
                    strategy_nav, close_index, same_dates,
                    "Exclude the ensuing return month after every decision/snapshot collision",
                ),
                "exclude_only_actual_membership_set_changes": conditional_exclusion(
                    strategy_nav, close_index, changed_dates,
                    "Exclude only ensuing months after collisions where constituents changed",
                ),
            },
            "official_close_total_return_benchmark": {
                "construction": (
                    "Official close-only total-return index, normalized at the same "
                    "synthetic pre-investment date as the strategy ledger."
                ),
                **path_metrics(close_index),
            },
            "official_total_return_exposure_matched_twin": {
                "construction": (
                    "Daily official close-to-close total-return-index return times "
                    "the strategy's lagged end-of-day equity share; cash return = 0; "
                    "normalized on the first engine ledger date."
                ),
                "average_equity_share": round(float(exposure.mean()), 4),
                **path_metrics(twin),
                "strategy_minus_twin": monthly_active_comparison(
                    strategy_nav, twin),
            },
        }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()

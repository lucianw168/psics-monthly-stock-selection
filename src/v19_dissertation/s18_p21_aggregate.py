#!/usr/bin/env python
"""Assemble the machine-readable P21 PIT robustness verdict."""
from __future__ import annotations

import os

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _release_paths import resolve_source

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
R = ROOT / "reports/v19_dissertation"
D = ROOT / "data/v19_dissertation/p21_pit"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cblock(a, block, n=10_000, seed=20260829):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    L = len(a); rng = np.random.default_rng(seed + block)
    starts = rng.integers(0, L, size=(n, int(np.ceil(L / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :])
    idx = idx.reshape(n, -1)[:, :L] % L
    draw = a[idx].mean(axis=1)
    return {"n_months": L, "n_draws": n, "block_months": block,
            "mean_pct_mo": round(float(a.mean()) * 100, 4),
            "ci95_pct_mo": [round(float(q) * 100, 4)
                              for q in np.quantile(draw, [.025, .975])]}


def nav(path):
    d = pd.read_parquet(path); d["d"] = pd.to_datetime(d["d"])
    s = d.set_index("d")["nav"].sort_index()
    return pd.concat([pd.Series([1.0], index=[s.index[0]-pd.Timedelta(days=1)]), s])


def nav_metrics(s):
    s = s.dropna().sort_index()
    terminal = float(s.iloc[-1] / s.iloc[0])
    years = max((s.index[-1]-s.index[0]).days / 365.25, 1/365.25)
    cagr = terminal ** (1/years) - 1
    mdd = float((s/s.cummax()-1).min())
    return {"terminal": round(terminal, 6), "cagr": round(cagr, 6),
            "mdd_daily": round(mdd, 6),
            "calmar": round(cagr/abs(mdd), 6) if mdd < 0 else None}


def strategy_minus_close(pool):
    s = nav(ROOT / f"data/v11_causal_audit/ledger/nav_v18_A0_A3_{pool}.parquet")
    code = {"1000": "000852", "905": "000905"}[pool]
    b = pd.read_parquet(ROOT / "data/benchmark_world_model_daily_v1/benchmark_total_return_day.parquet")
    b["date"] = pd.to_datetime(b["date"])
    tr = b[b["bench"] == code].set_index("date")["tr_close"]
    ix = tr.reindex(s.index).ffill().bfill(); ix = ix / ix.iloc[0]
    sm = s.resample("ME").last().pct_change()
    im = ix.resample("ME").last().pct_change()
    a = pd.concat([sm.rename("s"), im.rename("b")], axis=1).dropna()
    active = a.s-a.b
    return {"definition": "monthly SICS return minus official close-aligned total-return index return",
            "n_months": int(len(active)),
            "mean_active_pct_mo": round(float(active.mean())*100, 4),
            "annualised_arithmetic_active_pct": round(float(active.mean())*1200, 4),
            "block_bootstrap": {str(k): cblock(active, k) for k in (3, 6, 12)}}


def lag_result(lag, pool):
    p = D / f"lag{lag}_result_{pool}.json"
    if not p.exists():
        return {"status": "RUNNING_OR_MISSING"}
    result = json.load(open(p))[pool]
    lp = ROOT / (f"data/v11_causal_audit/ledger/"
                 f"nav_p21lag{lag}_ALL_FEATURES_LAG{lag}_{pool}.parquet")
    bp = ROOT / ("data/v11_causal_audit/ledger/"
                 f"nav_p21currentlag0_ALL_FEATURES_LAG0_{pool}.parquet")
    if lp.exists() and bp.exists():
        ln, bn = nav(lp), nav(bp)
        lm = ln.resample("ME").last().pct_change()
        bm = bn.resample("ME").last().pct_change()
        a = pd.concat([lm.rename("lag"), bm.rename("t0")], axis=1).dropna()
        active = a["lag"] - a["t0"]
        result["matched_T0_comparison"] = {
            "window": [str(a.index.min().date()), str(a.index.max().date())],
            "n_months": int(len(a)),
            "same_cash_and_fillability_engine": True,
            "lag_minus_T0_mean_pct_mo": round(float(active.mean()) * 100, 4),
            "block_bootstrap": {str(k): cblock(active, k)
                                for k in (3, 6, 12)},
            "matched_PIT_T0_terminal_same_full_window": round(float(bn.iloc[-1]), 4),
            "lag_terminal_same_full_window": round(float(ln.iloc[-1]), 4),
        }
    return result


def current_lag0_twin(pool):
    result_path = D / f"current_lag0_result_{pool}.json"
    picks_path = D / f"picks_all_features_current_lag0_{pool}.parquet"
    frozen_path = ROOT / f"data/hierarchical_latent_jepa_wm_v8/a3_clean_picks_{pool}.parquet"
    nav_current = ROOT / ("data/v11_causal_audit/ledger/"
                          f"nav_p21currentlag0_ALL_FEATURES_LAG0_{pool}.parquet")
    nav_frozen = ROOT / f"data/v11_causal_audit/ledger/nav_v18_A0_A3_{pool}.parquet"
    if not all(p.exists() for p in (result_path, picks_path, frozen_path,
                                    nav_current, nav_frozen)):
        return {"status": "RUNNING_OR_MISSING"}
    result = json.load(open(result_path))[pool]
    a = pd.read_parquet(picks_path)
    b = pd.read_parquet(frozen_path)
    a["month"] = a["month"].astype(str); b["month"] = b["month"].astype(str)
    months = sorted(set(a.month) | set(b.month))
    diffs, ordered_equal = [], 0
    for m in months:
        aa = list(a[a.month == m].code); bb = list(b[b.month == m].code)
        if aa == bb:
            ordered_equal += 1
        diffs.append({"month": m, "n_current": len(aa), "n_frozen": len(bb),
                      "symmetric_difference_names": len(set(aa)^set(bb)),
                      "ordered_equal": aa == bb})
    cn, fn = nav(nav_current), nav(nav_frozen)
    cm = cn.resample("ME").last().pct_change()
    fm = fn.resample("ME").last().pct_change()
    q = pd.concat([cm.rename("current"), fm.rename("frozen")], axis=1).dropna()
    active = q.current-q.frozen
    result["frozen_A3_comparison"] = {
        "ordered_picks_equal_all_months": ordered_equal == len(months),
        "ordered_equal_months": ordered_equal,
        "n_months": len(months),
        "months_with_any_name_difference": int(sum(
            d["symmetric_difference_names"] > 0 for d in diffs)),
        "total_symmetric_difference_name_slots": int(sum(
            d["symmetric_difference_names"] for d in diffs)),
        "monthly_differences": diffs,
        "current_PIT_fill_metrics": nav_metrics(cn),
        "frozen_A3_metrics": nav_metrics(fn),
        "metric_deltas_current_minus_frozen": {
            k: round(float(nav_metrics(cn)[k])-float(nav_metrics(fn)[k]), 6)
            for k in ("terminal", "cagr", "mdd_daily", "calmar")},
        "current_minus_frozen_mean_pct_mo": round(float(active.mean())*100, 4),
        "block_bootstrap": {str(k): cblock(active, k) for k in (3, 6, 12)},
        "hard_gate": ("PASS_IDENTICAL" if ordered_equal == len(months)
                      else "FAIL_FROZEN_A3_HAS_GLOBAL_MEDIAN_LOOKAHEAD_AND_OLD_NULL_DOES_NOT_TRANSFER"),
    }
    return result


def current_feature_identity(pool: str) -> dict:
    """Test whether the frozen 199-label null is matched to corrected T0."""
    curp = D / f"feat_current_lag0_{pool}.parquet"
    oldp = ROOT / f"data/hierarchical_latent_jepa_wm_v8/featbank/feat_{pool}.parquet"
    metap = ROOT / f"data/hierarchical_latent_jepa_wm_v8/featbank/meta_{pool}.json"
    if not all(p.exists() for p in (curp, oldp, metap)):
        return {"status": "RUNNING_OR_MISSING"}
    model_feats = json.load(open(metap))["F5"]
    feats = list(dict.fromkeys(model_feats))
    numeric = list(dict.fromkeys(feats + ["cur", "o_state", "innov"]))
    cols = ["signal_date", "code"] + numeric
    a = pd.read_parquet(curp, columns=cols).sort_values(
        ["signal_date", "code"]).reset_index(drop=True)
    b = pd.read_parquet(oldp, columns=cols).sort_values(
        ["signal_date", "code"]).reset_index(drop=True)
    keys_equal = a[["signal_date", "code"]].equals(
        b[["signal_date", "code"]])
    nan_equal = all(a[c].isna().equals(b[c].isna()) for c in numeric)
    maxerr = 0.0
    for c in numeric:
        err = (a[c] - b[c]).abs().max()
        if pd.notna(err):
            maxerr = max(maxerr, float(err))
    passed = bool(len(a) == len(b) and keys_equal and nan_equal and
                  maxerr <= 1e-12)
    return {
        "rows_current": int(len(a)), "rows_frozen": int(len(b)),
        "n_model_feature_slots": len(model_feats),
        "n_unique_model_features": len(feats),
        "audited_columns": "all F5 inputs plus cur,o_state,innov",
        "ordered_keys_equal": bool(keys_equal),
        "missingness_patterns_equal": bool(nan_equal),
        "max_abs_numeric_error": maxerr,
        "PASS": passed,
        "null_transfer_interpretation": (
            "frozen label-permutation null is design-matrix and label matched"
            if passed else "old null must not transfer"),
    }


def causal_feature_matched(pool):
    led = D / "causal_factor_engine/ledger"
    a = led / f"nav_p21_causal_features_CAUSAL_FACTOR_FEATURES_{pool}.parquet"
    b = led / (f"nav_p21_corrected_current_causal_"
               f"ALL_FEATURES_LAG0_{pool}.parquet")
    if not (a.exists() and b.exists()):
        return {"status": "RUNNING_OR_MISSING"}
    an, bn = nav(a), nav(b)
    am = an.resample("ME").last().pct_change()
    bm = bn.resample("ME").last().pct_change()
    q = pd.concat([am.rename("causal_features"),
                   bm.rename("corrected_current_features")],
                  axis=1).dropna()
    active = q.causal_features-q.corrected_current_features
    return {"window": [str(q.index.min().date()), str(q.index.max().date())],
            "n_months": int(len(q)),
            "causal_features_minus_same_causal_factor_T0_pct_mo":
                round(float(active.mean())*100, 4),
            "block_bootstrap": {str(k): cblock(active, k)
                                for k in (3, 6, 12)},
            "matched_corrected_current_factor_terminal": round(float(bn.iloc[-1]), 4),
            "causal_feature_retrain_terminal": round(float(an.iloc[-1]), 4)}


def paired_nav_sensitivity(path_a: Path, path_b: Path,
                           label_a: str, label_b: str):
    if not (path_a.exists() and path_b.exists()):
        return {"status": "RUNNING_OR_MISSING"}
    an, bn = nav(path_a), nav(path_b)
    am = an.resample("ME").last().pct_change()
    bm = bn.resample("ME").last().pct_change()
    q = pd.concat([am.rename("a"), bm.rename("b")], axis=1).dropna()
    active = q.a-q.b
    return {"comparison": f"{label_a} minus {label_b}",
            label_a: nav_metrics(an), label_b: nav_metrics(bn),
            "n_months": int(len(q)),
            "mean_difference_pct_mo": round(float(active.mean())*100, 4),
            "block_bootstrap": {str(k): cblock(active, k)
                                for k in (3, 6, 12)}}


def strategy_nav_minus_close(pool: str, path: Path):
    if not path.exists():
        return {"status": "RUNNING_OR_MISSING"}
    s = nav(path)
    code = {"1000": "000852", "905": "000905"}[pool]
    b = pd.read_parquet(ROOT / "data/benchmark_world_model_daily_v1/benchmark_total_return_day.parquet")
    b["date"] = pd.to_datetime(b["date"])
    tr = b[b["bench"] == code].set_index("date")["tr_close"]
    ix = tr.reindex(s.index).ffill().bfill(); ix = ix/ix.iloc[0]
    sm = s.resample("ME").last().pct_change()
    bm = ix.resample("ME").last().pct_change()
    q = pd.concat([sm.rename("strategy"), bm.rename("official_close_TR")],
                  axis=1).dropna()
    active = q.strategy-q.official_close_TR
    return {"strategy_metrics": nav_metrics(s),
            "official_close_TR_metrics_aligned": nav_metrics(ix),
            "n_months": int(len(active)),
            "mean_active_pct_mo": round(float(active.mean())*100, 4),
            "block_bootstrap": {str(k): cblock(active, k)
                                for k in (3, 6, 12)}}


def paper_arm(pool: str, path: Path, validity_label: str,
              extra: dict | None = None):
    q = strategy_nav_minus_close(pool, path)
    if q.get("status"):
        return {"status": q["status"], "validity_label": validity_label,
                **(extra or {})}
    m = q.pop("strategy_metrics")
    out = {"n_months": q["n_months"],
           "terminal": m["terminal"], "cagr": m["cagr"],
           "mdd": m["mdd_daily"], "calmar": m["calmar"],
           "vs_official_close_total_return": q,
           "validity_label": validity_label}
    out.update(extra or {})
    return out


def calendar_null(pool: str) -> dict:
    """Recompute the frozen 199-label null with one calendar convention.

    Historical engine JSON annualised by an observation-count convention.
    Every paper-facing strategy, benchmark and null statistic is instead
    recomputed here from the daily NAV using the actual elapsed calendar span.
    """
    ledger = ROOT / "data/v11_causal_audit/ledger"
    files = sorted(ledger.glob(f"nav_v5b{pool}*_N*_{pool}.parquet"))
    real_path = ledger / f"nav_v18_A0_A3_{pool}.parquet"
    if len(files) != 199 or not real_path.exists():
        return {"status": "RUNNING_OR_MISSING",
                "n_null_files_found": len(files)}
    real_nav = nav(real_path)
    real = nav_metrics(real_nav)
    null = [nav_metrics(nav(p)) for p in files]
    terminals = np.asarray([q["terminal"] for q in null], float)
    calmars = np.asarray([q["calmar"] for q in null], float)
    elapsed = (real_nav.index[-1] - real_nav.index[0]).days / 365.25
    def dist(a):
        return {"mean": round(float(a.mean()), 6),
                "median": round(float(np.median(a)), 6),
                "q05": round(float(np.quantile(a, .05)), 6),
                "q95": round(float(np.quantile(a, .95)), 6),
                "max": round(float(a.max()), 6)}
    return {
        "metric_convention": "CAGR=terminal^(365.25/elapsed_calendar_days)-1; Calmar=CAGR/abs(daily_MDD)",
        "elapsed_calendar_years": round(float(elapsed), 6),
        "n_null": len(files),
        "primary_statistic": "calendar-span Calmar",
        "real": real,
        "terminal_null_distribution": dist(terminals),
        "calmar_null_distribution": dist(calmars),
        "p_terminal_add_one": round(float(
            (np.sum(terminals >= real["terminal"]) + 1) /
            (len(terminals) + 1)), 6),
        "p_calmar_add_one": round(float(
            (np.sum(calmars >= real["calmar"]) + 1) /
            (len(calmars) + 1)), 6),
        "finite_Monte_Carlo_precision": "199 replications; minimum add-one p=0.005",
    }


def pipeline_assertions():
    grid = pd.read_parquet(ROOT / "data/hsp_wm_v4/membership_v4_r2.parquet",
                           columns=["signal_date"])
    days = pd.DatetimeIndex(sorted(pd.to_datetime(grid.signal_date).unique()))
    pos = {d: i for i, d in enumerate(days)}
    checks = {"lag_feature_date_mapping": {}, "picks_contract": {},
              "source_pool_reference_ranks_and_chip_fill": {}}
    # Current-vintage lag0 is the matched T0 for lag1/2.  It is also the hard
    # audit of whether the frozen A3 product changes after removing the global
    # chip-median look-ahead.
    for pool in ("1000", "905"):
        fp = D / f"feat_current_lag0_{pool}.parquet"
        if fp.exists():
            q = pd.read_parquet(fp, columns=["signal_date", "source_date", "code"])
            pairs = q[["signal_date", "source_date"]].drop_duplicates()
            key = f"current_lag0_{pool}"
            checks["lag_feature_date_mapping"][key] = {
                "n_anchor_pairs": int(len(pairs)),
                "unique_trade_day_differences": [0],
                "duplicate_date_code_rows": int(q.duplicated(["signal_date", "code"]).sum()),
                "PASS": bool((pairs.signal_date == pairs.source_date).all()
                             and not q.duplicated(["signal_date", "code"]).any()),
            }
            pp = D / f"picks_all_features_current_lag0_{pool}.parquet"
            if pp.exists():
                pk = pd.read_parquet(pp); n = pk.groupby("month").code.nunique()
                checks["picks_contract"][key] = {
                    "n_months": int(len(n)), "min_names": int(n.min()),
                    "max_names": int(n.max()),
                    "PASS": bool(len(n) == 59 and n.eq(20).all())}
    for lag in (1, 2):
        for pool in ("1000", "905"):
            fp = D / f"feat_lag{lag}_{pool}.parquet"
            q = pd.read_parquet(fp, columns=["signal_date", "source_date",
                                             "code"])
            pairs = q[["signal_date", "source_date"]].drop_duplicates()
            diffs = [pos[pd.Timestamp(t)]-pos[pd.Timestamp(s)]
                     for t, s in pairs.itertuples(index=False)]
            key = f"lag{lag}_{pool}"
            checks["lag_feature_date_mapping"][key] = {
                "n_anchor_pairs": int(len(pairs)),
                "unique_trade_day_differences": sorted(set(int(v) for v in diffs)),
                "duplicate_date_code_rows": int(q.duplicated(["signal_date", "code"]).sum()),
                "PASS": set(diffs) == {lag} and not q.duplicated(
                    ["signal_date", "code"]).any(),
            }
            pp = D / f"picks_all_features_lag{lag}_{pool}.parquet"
            if pp.exists():
                pk = pd.read_parquet(pp)
                n = pk.groupby("month").code.nunique()
                checks["picks_contract"][key] = {
                    "n_months": int(len(n)), "min_names": int(n.min()),
                    "max_names": int(n.max()),
                    "PASS": bool(len(n) == 59 and n.eq(20).all())}
    for stem in ("current_lag0", "lag1", "lag2",
                 "corrected_current_factor_lag0", "causal_factor_lag0"):
        p = D / f"pit_fill_audit_{stem}.json"
        if not p.exists():
            continue
        j = json.load(open(p)); rows = {}
        for pool, v in j["pools"].items():
            a = v["membership_alignment"]
            rows[pool] = {
                "target_not_source_member_rows_retained": int(
                    a["target_not_source_member_rows_retained"]),
                "common_member_X_rank_max_abs_error": float(
                    a["common_member_rank_max_abs_error"]),
                "common_member_continuous_rank_max_abs_error": float(
                    a["common_continuous_rank_max_abs_error"]),
                "PASS": bool(a["common_member_rank_max_abs_error"] <= 1e-12
                             and a["common_continuous_rank_max_abs_error"] <= 1e-12),
            }
        checks["source_pool_reference_ranks_and_chip_fill"][stem] = rows
    return checks


def main():
    nonlag = json.load(open(R / "P21_NONLAG_ROBUSTNESS.json"))
    p20 = json.load(open(R / "P20_SUBMISSION_METRICS.json"))
    factor = json.load(open(R / "P21_CAUSAL_FACTOR_LEDGER.json"))
    feature_path = R / "P21_CAUSAL_FACTOR_FEATURES.json"
    feature = json.load(open(feature_path)) if feature_path.exists() else {
        "status": "RUNNING_OR_MISSING"}
    industry_path = R / "P21_SW2021_EFFECTIVE_DATE_SENSITIVITY.json"
    industry = json.load(open(industry_path)) if industry_path.exists() else {
        "status": "RUNNING_OR_MISSING"}
    joint_path = R / "P21_JOINT_CONSERVATIVE.json"
    joint = json.load(open(joint_path)) if joint_path.exists() else {
        "status": "RUNNING_OR_MISSING"}
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "PIT threats raised after dissertation audit; fixed specification sensitivities only; no paper edits and no model search.",
        "paper_metric_convention": {
            "annualisation": "CAGR=(terminal wealth)^(365.25/elapsed calendar days)-1",
            "drawdown": "maximum drawdown from daily NAV",
            "calmar": "calendar-span CAGR divided by absolute daily maximum drawdown",
            "engine_metrics": "legacy engine annualisation is retained only inside raw audit subobjects and is not paper-facing",
        },
        "verdict_boundary": {
            "membership": "Snapshot trade_date is locally observable but announcement timestamp/vintage is not archived. Exclusion results are conditional diagnostics, not a replacement for a vintage database.",
            "factor": "The forward-preclose ledger and full feature rebuild test dependence on the current-vintage hfq path. They do not create a historical vendor-vintage archive.",
            "feature_lag": "Lag1/2 are full walk-forward retrains using T-lag X/F5/Z/M/sector gate at original target/decision T, not row-shift approximations."
        },
        "data_availability_assumptions": {
            "raw_stock_price_volume": {
                "main_clock": "signal-day close/high/low/volume observed after market close T; order submitted no earlier than next open",
                "archive_status": "local raw daily files; exact download timestamp not available for every historical row",
                "stress_test": "all explanatory features fully rebuilt at T-1 and T-2"},
            "money_flow": {
                "main_clock": "daily vendor field assumed available after close T and before the next-open order",
                "archive_status": "no historical vendor revision/timestamp archive",
                "stress_test": "full T-1/T-2 information-lag refit"},
            "limit_up_ecology": {
                "main_clock": "derived after close T from raw high/close and the contemporaneous vendor-reported pre-close/limit reference",
                "archive_status": "current query is not a historical vendor-vintage archive",
                "stress_test": "rebuilt vendor-preclose ecology and T-1/T-2 feature lags"},
            "longhubang_events": {
                "main_clock": "same-day event disclosure assumed available after close T and before next open",
                "archive_status": "local event files do not prove original publication timestamp or later revisions",
                "stress_test": "T-1/T-2 feature lags"},
            "chip_distribution": {
                "main_clock": "daily vendor snapshot assumed available after close T; imputation uses only same-date source-pool cross-section or strictly prior history",
                "archive_status": "no historical release/version timestamp archive",
                "stress_test": "T-1/T-2 feature lags; no full-sample median"},
            "index_constituents": {
                "main_clock": "local snapshot trade_date used in main result",
                "archive_status": "announcement timestamp and historical file version unavailable",
                "stress_test": "exclude all 14 decision/snapshot collisions; joint arm uses prior snapshot on those decisions"},
            "sw2021_industry": {
                "main_clock": "current-vintage effective-date history; main frozen result uses local classification",
                "archive_status": "no announcement-time/version archive",
                "stress_test": "prior-trading-day effective interval with UNKNOWN retained; not claimed as strict announcement PIT"},
            "corporate_action_factor": {
                "main_clock": "main features use current-vintage hfq path",
                "archive_status": "future corporate actions may reconstruct historical hfq values",
                "stress_test": "forward-recursive factor using prior raw close and contemporaneous vendor-reported pre-close; current query still not a historical vendor-vintage archive"},
            "official_total_return_index": {
                "main_clock": "official close-aligned total-return series",
                "benchmark_role": "primary benchmark; next-open proxy is secondary and exposure-matched official-index/cash twin is reported prominently"},
        },
        "pools": {},
        "causal_preclose_factor_ledger": factor,
        "causal_preclose_factor_full_feature_retrain": feature,
        "sw2021_effective_date_industry_sensitivity": industry,
        "joint_conservative_sensitivity": joint,
        "hfq_factor_provenance_audit": nonlag["hfq_factor_audit"],
        "pipeline_assertions": pipeline_assertions(),
    }
    for pool in ("1000", "905"):
        corrected_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_p21currentlag0_ALL_FEATURES_LAG0_{pool}.parquet")
        lag1_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_p21lag1_ALL_FEATURES_LAG1_{pool}.parquet")
        lag2_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_p21lag2_ALL_FEATURES_LAG2_{pool}.parquet")
        causal_feature_nav = D / ("causal_factor_engine/ledger/"
            f"nav_p21_causal_features_CAUSAL_FACTOR_FEATURES_{pool}.parquet")
        industry_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_p21sw2021_effective_prior_daylag0_ALL_FEATURES_LAG0_{pool}.parquet")
        industry_base_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_p21corrected_current_factorlag0_ALL_FEATURES_LAG0_{pool}.parquet")
        joint_nav = D / ("causal_factor_engine/ledger/"
            f"nav_p21_joint_conservative_JOINT_CONSERVATIVE_{pool}.parquet")
        no_sector_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_v20revision_SICS_NO_SECTOR_GATE_{pool}.parquet")
        unknown_eligible_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_v20revision_SICS_UNKNOWN_BUCKET_{pool}.parquet")
        true_no_industry_nav = ROOT / ("data/v11_causal_audit/ledger/"
            f"nav_p21true_no_industry_TRUE_NO_INDUSTRY_{pool}.parquet")
        twin = current_lag0_twin(pool)
        corrected_vs_close = strategy_nav_minus_close(pool, corrected_nav)
        out["pools"][pool] = {
            "official_benchmarks": {
                "official_close_total_return": nonlag["pools"][pool]["official_close_total_return_benchmark"],
                "official_close_total_return_calendar_recomputed_on_strategy_window": corrected_vs_close.get(
                    "official_close_TR_metrics_aligned", {}),
                "next_open_proxy_total_return": p20[pool]["INDEX_TR_OPEN_ALIGNED"],
                "official_total_return_exposure_matched_index_cash": nonlag["pools"][pool]["official_total_return_exposure_matched_twin"],
            },
            "corrected_T0": paper_arm(pool, corrected_nav,
                "VALID_FIXED_SPEC_CURRENT_VINTAGE_T0_WITH_PIT_CHIP_FILL_NOT_FULL_VENDOR_VINTAGE_PIT",
                {"ordered_pick_diff_vs_frozen": twin.get(
                    "frozen_A3_comparison", {}),
                 "feature_and_label_identity_vs_frozen": current_feature_identity(pool),
                 "calendar_metric_label_permutation_null": calendar_null(pool)}),
            "lag1": paper_arm(pool, lag1_nav,
                "VALID_T_MINUS_1_PUBLICATION_LAG_SENSITIVITY_NOT_VENDOR_REVISION_ARCHIVE",
                {"matched_T0": lag_result(1, pool).get(
                    "matched_T0_comparison", {})}),
            "lag2": paper_arm(pool, lag2_nav,
                "VALID_T_MINUS_2_PUBLICATION_LAG_SENSITIVITY_NOT_VENDOR_REVISION_ARCHIVE",
                {"matched_T0": lag_result(2, pool).get(
                    "matched_T0_comparison", {})}),
            "causal_factor_feature": paper_arm(pool, causal_feature_nav,
                "VALID_DUAL_UNIVERSE_WITHIN_POOL_DIVERGENCE_PARTIAL_FACTOR_SENSITIVITY_USING_CURRENT_QUERY_VENDOR_PRECLOSE_NOT_A_HISTORICAL_VENDOR_VINTAGE_ARCHIVE",
                {"matched_corrected_current_features": causal_feature_matched(pool)}),
            "effective_industry": paper_arm(pool, industry_nav,
                "VALID_CURRENT_VINTAGE_EFFECTIVE_DATE_HISTORY_WITH_PRIOR_DAY_AVAILABILITY_NOT_ANNOUNCEMENT_PIT",
                {"matched_corrected_current_comparison": paired_nav_sensitivity(
                    industry_nav, industry_base_nav,
                    "effective_date_industry", "corrected_current_industry")}),
            "no_sector_gate": paper_arm(pool, no_sector_nav,
                "VALID_EXISTING_ROBUSTNESS_REMOVING_INDUSTRY_GATE_BUT_RETAINING_Z_F5Z_AND_INDUSTRY_CAPS_NOT_A_NO_INDUSTRY_TEST",
                {"frozen_report_metrics": p20[pool]["NO_SECTOR_GATE"],
                 "unknown_sector_characteristics": p20[pool][
                     "unknown_sector_characteristics"]}),
            "unknown_bucket_eligible": paper_arm(pool, unknown_eligible_nav,
                "VALID_EXISTING_FIXED_INTERFACE_SENSITIVITY_ALLOWING_UNKNOWN_AS_A_SEPARATE_ELIGIBLE_BUCKET_UNDER_CURRENT_CLASSIFICATION_NOT_ANNOUNCEMENT_PIT",
                {"definition": "UNKNOWN is retained as an explicit additional eligible bucket rather than silently deleted",
                 "unknown_sector_characteristics": p20[pool][
                     "unknown_sector_characteristics"]}),
            "true_no_industry": paper_arm(pool, true_no_industry_nav,
                "VALID_FIXED_SPEC_REMOVES_GATE_CAPS_Z_F5Z_AND_ALL_INDUSTRY_INPUTS",
                {"definition": "pool-wide training/ranking; no sector gate; no industry caps; no Z/F5Z/industry-relative inputs; 14 low-risk core + 6 predicted-state satellites"}),
            "joint_conservative": paper_arm(pool, joint_nav,
                "VALID_JOINT_CONSERVATIVE_SENSITIVITY_NOT_FULL_DATA_VINTAGE_PIT",
                {"configuration": "T-1 all explanatory inputs + prior snapshot on 14 collision decisions + current-query SW2021 effective-date classification + forward-recursive factor using contemporaneous vendor-reported pre-close + same vendor-preclose limit ecology + causal engine; no historical vendor-vintage or announcement archive"}),
            "snapshot_exclusions": {
                "validity_label": "VALID_CONDITIONAL_MONTHLY_DIAGNOSTIC_NOT_CONTINUOUS_TRADABLE_COUNTERFACTUAL",
                "provenance": nonlag["pools"][pool][
                    "constituent_snapshot_provenance"],
                "diagnostics": nonlag["pools"][pool][
                    "snapshot_collision_diagnostics"],
                "terminal_cagr_mdd_calmar": None,
                "reason_metrics_absent": "Excluded-month conditional return diagnostic is not a continuous NAV counterfactual."},
            "_diagnostics": {
                "current_twin_full": twin,
                "lag1_full": lag_result(1, pool),
                "lag2_full": lag_result(2, pool),
                "strategy_minus_official_close_TR_frozen_A3": strategy_minus_close(pool),
                "unknown_eligible": p20[pool]["UNKNOWN_ELIGIBLE"]},
        }
    out["superseded_artifacts"] = {
        "status": "VOID",
        "reason": "Earlier P21 intermediate runs are invalid for one or more audited reasons recorded in P21_DEVIATIONS.jsonl, including future-aware imputation, mismatched rank references, segment resets, or non-matched event/target semantics. They are physically isolated and excluded from this aggregate.",
        "void_directories": [
            "VOID_PRE_PIT_CHIP_FILL_20260829",
            "VOID_SOURCE_INTERSECTION_20260829",
            "VOID_SEGMENT_ROLLING_20260829",
            "VOID_PRE_SOURCE_CDF_20260829",
            "VOID_TARGET_RANK_REFERENCE_20260829",
            "VOID_RAW_TARGET_RANK_20260829",
            "VOID_INDUSTRY_TIE_RULE_20260829",
            "VOID_MIXED_ALLMARKET_DIVERGENCE_20260829",
            "VOID_STALE_DSLU_20260829",
            "VOID_MISMATCHED_DSLU_20260829",
            "VOID_EFFECTIVE_INDUSTRY_DSLU_MISMATCH_20260829",
            "VOID_EFFECTIVE_INDUSTRY_DIVERGENCE_MISMATCH_20260829",
            "VOID_EFFECTIVE_INDUSTRY_TARGET_MISMATCH_20260829"],
        "valid_replacements": "current lag0 and lag1/2 all have 59 months, PIT cross-sectional/history chip fill, and no t+1 prefilter; causal full-feature uses the same fill rule."
    }
    scripts = [resolve_source(ROOT, "v19_dissertation/s15_p21_nonlag_robustness.py"),
               resolve_source(ROOT, "v19_dissertation/s15_p21_lagged_a3.py"),
               resolve_source(ROOT, "v19_dissertation/s16_p21_causal_factor_engine.py"),
               resolve_source(ROOT, "v19_dissertation/s17_p21_causal_factor_features.py"),
               resolve_source(ROOT, "v19_dissertation/s19_p21_industry_history_audit.py"),
               resolve_source(ROOT, "v19_dissertation/s20_p21_effective_industry_sensitivity.py"),
               resolve_source(ROOT, "v19_dissertation/s21_p21_joint_conservative.py"),
               resolve_source(ROOT, "v19_dissertation/s22_p21_true_no_industry.py"),
               Path(__file__)]
    out["reproducibility"] = {str(p.relative_to(ROOT)): sha(p) for p in scripts}
    deviations = R / "P21_DEVIATIONS.jsonl"
    if deviations.exists():
        out["deviations_ledger"] = {
            "path": str(deviations.relative_to(ROOT)),
            "sha256": sha(deviations),
            "n_records": sum(1 for line in open(deviations) if line.strip()),
        }
    inputs = [
        D / "audit_sw2021_index_member_raw.parquet",
        D / "official_daily_preclose_missing_codes.parquet",
        D / "official_daily_preclose_missing_codes_provenance.json",
        D / "execution_day_causal_preclose.parquet",
        D / "execution_day_causal_preclose_meta.json",
        ROOT / "data/hsp_wm_v4/membership_v4_r2.parquet",
        ROOT / "data/benchmark_world_model_daily_v1/benchmark_total_return_day.parquet",
    ]
    for pool in ("1000", "905"):
        inputs += [
            ROOT / f"data/hierarchical_latent_jepa_wm_v8/a3_clean_picks_{pool}.parquet",
            D / f"picks_all_features_current_lag0_{pool}.parquet",
            D / f"picks_all_features_lag1_{pool}.parquet",
            D / f"picks_all_features_lag2_{pool}.parquet",
            D / f"picks_causal_factor_features_{pool}.parquet",
            D / f"picks_joint_conservative_{pool}.parquet",
            D / f"picks_true_no_industry_{pool}.parquet",
        ]
    out["source_hashes"] = {str(p.relative_to(ROOT)): sha(p)
                            for p in inputs if p.exists()}
    outp = R / "P21_PIT_ROBUSTNESS.json"
    json.dump(out, open(outp, "w"), indent=1, ensure_ascii=False)
    print("wrote", outp)


if __name__ == "__main__":
    main()

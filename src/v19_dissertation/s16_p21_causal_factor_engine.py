#!/usr/bin/env python
"""P21 causal corporate-action-factor ledger sensitivity.

Build a forward-only factor from a contemporaneous vendor-reported pre-close:

    F[t] = F[t-1] * raw_close[t-1] / preclose_off[t]

continuously within each code (canonical segment labels never reset it).  Raw
exchange opens and the original limit/suspension flags still decide whether a
trade fills; raw_open*F and raw_close*F provide continuous accounting units.
The frozen SICS picks are then replayed through the unmodified audited engine
module by redirecting only its execution-panel read.  Outputs are additive and
cannot overwrite the frozen ledgers.
"""
from __future__ import annotations

import os

import argparse
import datetime
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _release_paths import resolve_source

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
BASE = ROOT / "data/hsp_wm_v4/execution_day_v4.parquet"
CAN = ROOT / "data/ashare_p0/canonical_v2"
P21D = ROOT / "data/v19_dissertation/p21_pit"
P21R = ROOT / "reports/v19_dissertation/p21_factor_engine"
ENGINE = resolve_source(ROOT, "v11_causal_audit/daily_engine_v11.py")
PY = ROOT / ".venv_v2/bin/python"
P21D.mkdir(parents=True, exist_ok=True)
P21R.mkdir(parents=True, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to_ts(code: str) -> str:
    return code[2:] + (".SH" if code.startswith("sh") else ".SZ")


def supplemental_preclose(missing_pairs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One-time cache of vendor-reported daily pre-close for local gaps.

    The cache is never refreshed by later experiment runs.  It is fetched only
    for the small set of codes whose local Baostock-derived canonical table has
    no local pre-close field, and is accompanied by a timestamp and SHA256.
    This current query is not a historical vendor-vintage archive.
    """
    cache = P21D / "official_daily_preclose_missing_codes.parquet"
    prov = P21D / "official_daily_preclose_missing_codes_provenance.json"
    missing_pairs = missing_pairs[["code", "signal_date"]].drop_duplicates().copy()
    missing_pairs["signal_date"] = pd.to_datetime(missing_pairs["signal_date"])
    missing_codes = sorted(missing_pairs.code.unique())
    if cache.exists() and prov.exists():
        cached = pd.read_parquet(cache)
        chk = missing_pairs.merge(cached, on=["code", "signal_date"], how="left")
        if chk["pre_close"].notna().all():
            return cached, json.load(open(prov))
    # Baostock unadjusted daily preclose is the primary source; Tushare daily
    # pre_close is only a fallback for a failed/empty Baostock code.
    import baostock as bs
    frames, failures = [], []
    login = bs.login()
    baostock_login_ok = login.error_code == "0"
    for code in missing_codes if baostock_login_ok else []:
        try:
            bcode = code[:2] + "." + code[2:]
            rs = bs.query_history_k_data_plus(
                bcode, "date,code,preclose", start_date="2019-01-01",
                end_date="2025-12-31", frequency="d", adjustflag="3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code != "0" or not rows:
                failures.append({"code": code, "source": "baostock",
                                 "error": rs.error_msg or "empty"})
                continue
            q = pd.DataFrame(rows, columns=["date", "bs_code", "pre_close"])
            q["code"] = code
            q["signal_date"] = pd.to_datetime(q["date"])
            q["pre_close"] = pd.to_numeric(q["pre_close"], errors="coerce")
            frames.append(q[["code", "signal_date", "pre_close"]])
        except Exception as e:
            failures.append({"code": code, "source": "baostock",
                             "error": str(e)[:160]})
    try:
        bs.logout()
    except Exception:
        pass
    # Fallback is decided at the original missing (code,date) pair level, not
    # at the code level.  A code can have 1,699 valid rows yet still miss the
    # exact ex-right date that matters.
    preliminary = (pd.concat(frames, ignore_index=True).drop_duplicates(
        ["code", "signal_date"], keep="last") if frames else
        pd.DataFrame(columns=["code", "signal_date", "pre_close"]))
    check = missing_pairs.merge(preliminary, on=["code", "signal_date"], how="left")
    unresolved_pairs = check[check["pre_close"].isna()][
        ["code", "signal_date"]]
    fallback_codes = sorted(unresolved_pairs.code.unique())
    if fallback_codes:
        import tushare as ts
        # Use Tushare's configured token (environment / user config).  No
        # personal path or secret is embedded in the reproducibility script.
        pro = ts.pro_api()
        for code in sorted(set(fallback_codes)):
            try:
                q = pro.daily(ts_code=to_ts(code), start_date="20190101",
                              end_date="20251231",
                              fields="ts_code,trade_date,pre_close")
                if q is None or q.empty:
                    failures.append({"code": code, "source": "tushare_fallback",
                                     "error": "empty"})
                    continue
                q["code"] = code
                q["signal_date"] = pd.to_datetime(q["trade_date"], format="%Y%m%d")
                frames.append(q[["code", "signal_date", "pre_close"]])
                time.sleep(.11)
            except Exception as e:
                failures.append({"code": code, "source": "tushare_fallback",
                                 "error": str(e)[:160]})
    if not frames:
        raise RuntimeError("Official pre-close supplement returned no rows")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["code", "signal_date"], keep="last")
    final_check = missing_pairs.merge(out, on=["code", "signal_date"], how="left")
    unresolved_final = final_check[final_check["pre_close"].isna()][
        ["code", "signal_date"]]
    if len(unresolved_final):
        raise AssertionError(
            f"official pre_close unresolved for {len(unresolved_final)} original pairs")
    out.to_parquet(cache, index=False)
    meta = {
        "fetched_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "api": "Baostock query_history_k_data_plus(adjustflag=3).preclose; Tushare Pro daily.pre_close only as fallback",
        "scope": "Only codes missing local canonical preclose_off; 2019-01-01 to 2025-12-31; one-time frozen cache; no pct_chg or adjusted-close inference",
        "requested_codes": len(missing_codes),
        "requested_code_date_pairs": int(len(missing_pairs)),
        "returned_codes": int(out.code.nunique()),
        "all_original_missing_pairs_filled": True,
        "baostock_primary": True,
        "tushare_fallback_codes": sorted(set(fallback_codes)),
        "rows": int(len(out)), "failures": failures,
        "sha256": sha(cache),
    }
    json.dump(meta, open(prov, "w"), indent=1, ensure_ascii=False)
    return out, meta


def build_panel(force=False) -> tuple[Path, dict]:
    out = P21D / "execution_day_causal_preclose.parquet"
    meta_path = P21D / "execution_day_causal_preclose_meta.json"
    if out.exists() and meta_path.exists() and not force:
        return out, json.load(open(meta_path))
    log("reading frozen execution panel")
    dep = pd.read_parquet(BASE)
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    codes = set(dep["code"].unique())
    parts = []
    for y in range(2019, 2026):
        p = CAN / f"year={y}/part.parquet"
        q = pd.read_parquet(p, columns=["code", "signal_date", "segment_id",
                                        "seg_first", "raw_close", "preclose_off",
                                        "limit_ref", "limit_ref_source",
                                        "hfq_factor"])
        q = q[q["code"].isin(codes)]
        parts.append(q)
        log(f"canonical {y}: {len(q):,} relevant rows")
    c = pd.concat(parts, ignore_index=True)
    c["signal_date"] = pd.to_datetime(c["signal_date"])
    c = c.sort_values(["code", "segment_id", "signal_date"])
    vendor_prev = c.groupby(["code", "segment_id"], sort=False)[
        "hfq_factor"].shift()
    vendor_jump = c["hfq_factor"] / vendor_prev
    missing_action_mask = (c["preclose_off"].isna() & vendor_prev.notna()
                           & vendor_jump.sub(1).abs().gt(.0001))
    missing_large_action_mask = (c["preclose_off"].isna() & vendor_prev.notna()
                                 & vendor_jump.sub(1).abs().gt(.01))
    n_missing_action = int(missing_action_mask.sum())
    n_missing_large_action = int(missing_large_action_mask.sum())
    missing_action_pairs = c.loc[missing_action_mask,
                                 ["code", "signal_date"]].drop_duplicates()
    original_preclose_coverage = float(c["preclose_off"].notna().mean())
    missing_codes = sorted(c.loc[c["preclose_off"].isna(), "code"].unique())
    supplement_meta = None
    supplement_rows_used = 0
    if missing_codes:
        missing_pairs = c.loc[c["preclose_off"].isna(),
                              ["code", "signal_date"]]
        sup, supplement_meta = supplemental_preclose(missing_pairs)
        c = c.merge(sup.rename(columns={"pre_close": "preclose_supplement"}),
                    on=["code", "signal_date"], how="left", validate="one_to_one")
        use = c["preclose_off"].isna() & c["preclose_supplement"].notna()
        supplement_rows_used = int(use.sum())
        c.loc[use, "preclose_off"] = c.loc[use, "preclose_supplement"]
        use_ref = ((c["limit_ref_source"] != "official")
                   & c["preclose_supplement"].notna())
        c.loc[use_ref, "limit_ref"] = c.loc[use_ref, "preclose_supplement"]
        c.loc[use_ref, "limit_ref_source"] = "official_daily_preclose_p21_fill"
        c = c.drop(columns="preclose_supplement")
    if c["preclose_off"].isna().any():
        raise AssertionError("preclose_off remains incomplete after supplement")
    action_check = missing_action_pairs.merge(
        c[["code", "signal_date", "preclose_off"]],
        on=["code", "signal_date"], how="left")
    if not action_check["preclose_off"].notna().all():
        raise AssertionError("vendor-jump action gaps were not fully supplemented")
    c = c.sort_values(["code", "signal_date"])
    # With official pre-close complete, keep one continuous causal unit per
    # security across canonical source segments.  This prevents a held position
    # from jumping merely because a data segment reset its arbitrary factor
    # origin.
    g = c.groupby("code", sort=False)
    prev = g["raw_close"].shift(1)
    ratio = prev / c["preclose_off"]
    valid = (ratio > 0) & np.isfinite(ratio) & prev.notna()
    ratio = ratio.where(valid, 1.0)
    # Summing log ratios is numerically stable and exactly forward-only.
    c["causal_factor"] = np.exp(np.log(ratio).groupby(c["code"]).cumsum())
    c.loc[g.cumcount().eq(0), "causal_factor"] = 1.0
    c["action_ratio"] = ratio
    keep = c[["code", "signal_date", "segment_id", "seg_first",
              "preclose_off", "limit_ref", "limit_ref_source",
              "causal_factor", "action_ratio"]]
    d = dep.merge(keep, on=["code", "signal_date"], how="left",
                  validate="one_to_one")
    d = d.sort_values(["code", "signal_date"]).reset_index(drop=True)
    d["causal_factor"] = d["causal_factor"].fillna(1.0)
    d["adj_close"] = d["raw_close"] * d["causal_factor"]
    d["hfq_factor_vendor_current_vintage"] = d["hfq_factor"]
    d["hfq_factor"] = d["causal_factor"]
    d.to_parquet(out, index=False)
    ratio_dev = (d["action_ratio"] - 1).abs()
    # Factor origins are arbitrary at every canonical continuity segment.
    # Compare shape only after normalising within (code, segment_id); a code-
    # only normalisation incorrectly treats a documented segment reset as a
    # factor-path disagreement.
    cmp = d[["code", "segment_id", "signal_date", "causal_factor",
             "hfq_factor_vendor_current_vintage"]].dropna().sort_values(
                 ["code", "segment_id", "signal_date"])
    cgroup = cmp.groupby(["code", "segment_id"], sort=False)
    cmp["causal_norm"] = cmp["causal_factor"] / cgroup[
        "causal_factor"].transform("first")
    cmp["vendor_norm"] = cmp["hfq_factor_vendor_current_vintage"] / cgroup[
        "hfq_factor_vendor_current_vintage"].transform("first")
    path_ratio = cmp["causal_norm"] / cmp["vendor_norm"]
    prev_close = d.groupby("code", sort=False)["raw_close"].shift()
    prev_factor = d.groupby("code", sort=False)["causal_factor"].shift()
    continuity = (prev_close * prev_factor -
                  d["preclose_off"] * d["causal_factor"]).abs()
    continuity = continuity[prev_close.notna() & d["preclose_off"].gt(0)]
    meta = {
        "formula": "F_t=F_{t-1}*raw_close_{t-1}/preclose_off_t continuously within code; reset F=1 only at the first observation of a code; vendor-reported pre-close is complete after pair-level supplement",
        "information_set": "Only same-day vendor-reported pre-close and prior raw close enter the recursion; the fields are retrieved in the current query and do not constitute a historical vendor-vintage archive.",
        "factor_path_comparison_normalisation": "within each (code, segment_id), never code-only",
        "rows": int(len(d)),
        "vendor_preclose_original_local_coverage": original_preclose_coverage,
        "preclose_supplement_rows_used": supplement_rows_used,
        "original_missing_preclose_vendor_jump_gt_1bp_rows": n_missing_action,
        "original_missing_preclose_vendor_jump_gt_1pct_rows": n_missing_large_action,
        "all_vendor_jump_action_gaps_filled": True,
        "preclose_supplement_provenance": supplement_meta,
        "causal_factor_coverage": float(d["causal_factor"].notna().mean()),
        "vendor_preclose_reference_coverage": float(d["preclose_off"].notna().mean()),
        "n_transition_ratio_dev_gt_1bp": int(ratio_dev.gt(0.0001).sum()),
        "n_transition_ratio_dev_gt_10bp": int(ratio_dev.gt(0.001).sum()),
        "n_transition_ratio_dev_gt_1pct": int(ratio_dev.gt(0.01).sum()),
        "n_segments": int(d[["code", "segment_id"]].drop_duplicates().shape[0]),
        "factor_continuous_across_canonical_segment_boundaries": True,
        "vendor_vs_causal_normalised_log_path_corr": float(np.corrcoef(
            np.log(cmp["causal_norm"].clip(lower=1e-12)),
            np.log(cmp["vendor_norm"].clip(lower=1e-12)))[0, 1]),
        "causal_over_vendor_normalised_path_ratio_quantiles": {
            str(q): float(path_ratio.quantile(q))
            for q in (0.001, 0.01, 0.5, 0.99, 0.999)},
        "corporate_action_continuity_max_abs_error": float(continuity.max()),
        "source_execution_sha256": sha(BASE),
        "output_sha256": sha(out),
    }
    json.dump(meta, open(meta_path, "w"), indent=1)
    log(f"causal panel written: {out}")
    return out, meta


def run_current(pool: str, picks: Path) -> dict:
    tag = "p21_current_hfq"
    cmd = [str(PY), str(ENGINE), "--pool", pool, "--picksfile", str(picks),
           "--tag", tag, "--ledger_arms", "SICS_REAL"]
    cp = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if cp.returncode:
        raise RuntimeError(cp.stdout[-3000:] + "\n" + cp.stderr[-3000:])
    p = ROOT / f"reports/v11_causal_audit/engine/engine_{tag}_{pool}.json"
    return json.load(open(p))["arms"]["SICS_REAL"]


def run_causal(pool: str, picks: Path, causal_panel: Path,
               tag: str = "p21_causal_preclose") -> dict:
    spec = importlib.util.spec_from_file_location("p21_engine_base", ENGINE)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    mod.V8D = P21D / "causal_factor_engine"
    mod.V8R = P21R
    mod.V8D.mkdir(parents=True, exist_ok=True)
    mod.V8R.mkdir(parents=True, exist_ok=True)

    original = mod.pd.read_parquet
    target = str((mod.OUT / "execution_day_v4.parquet").resolve())
    causal = str(causal_panel.resolve())

    def redirected(path, *args, **kwargs):
        try:
            resolved = str(Path(path).resolve())
        except TypeError:
            resolved = str(path)
        if resolved == target:
            return original(causal, *args, **kwargs)
        return original(path, *args, **kwargs)

    mod.pd.read_parquet = redirected
    old_argv = sys.argv[:]
    try:
        arm = pd.read_parquet(picks, columns=["arm"])["arm"].iloc[0]
        sys.argv = [str(ENGINE), "--pool", pool, "--picksfile", str(picks),
                    "--tag", tag, "--ledger_arms", str(arm)]
        rc = mod.main()
        if rc:
            raise RuntimeError(f"causal engine returned {rc}")
    finally:
        sys.argv = old_argv
        mod.pd.read_parquet = original
    p = P21R / f"engine_{tag}_{pool}.json"
    return json.load(open(p))["arms"][arm]


def cross_segment_holdings(pool: str, tag: str, arm: str,
                           causal_panel: Path) -> dict:
    """Audit whether a live position crosses a canonical segment boundary."""
    trades_path = (P21D / "causal_factor_engine/ledger" /
                   f"trades_{tag}_{arm}_{pool}.parquet")
    if not trades_path.exists():
        return {"status": "MISSING_TRADES", "PASS": False}
    tr = pd.read_parquet(trades_path)
    tr["fill_date"] = pd.to_datetime(tr["fill_date"])
    dep = pd.read_parquet(causal_panel, columns=["code", "signal_date",
                                                 "segment_id", "seg_first"])
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    first_date = dep.groupby("code")["signal_date"].transform("min")
    boundaries = dep[dep["seg_first"].fillna(False)
                     & dep["signal_date"].gt(first_date)]
    live = []
    for r in boundaries.itertuples(index=False):
        q = tr[(tr.code == r.code) & (tr.fill_date < r.signal_date)]
        signed = np.where(q.side.eq("BUY"), q.shares,
                          np.where(q.side.eq("SELL"), -q.shares, 0.0))
        shares = float(np.sum(signed))
        if abs(shares) > 1e-10:
            live.append({"code": r.code,
                         "boundary_date": str(r.signal_date.date()),
                         "new_segment_id": int(r.segment_id),
                         "shares_immediately_before": shares})
    return {
        "n_noninitial_segment_boundaries": int(len(boundaries)),
        "n_boundaries_crossed_with_live_position": int(len(live)),
        "live_crossings": live,
        "accounting_treatment": "causal factor is continuous within code across canonical segment boundaries; a live holding therefore has no arbitrary factor-origin reset",
        "PASS": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-panel", action="store_true")
    args = ap.parse_args()
    panel, panel_meta = build_panel(args.force_panel)
    result = {"factor_panel": panel_meta, "pools": {},
              "interpretation": "Same frozen 59x20 picks and identical audited execution semantics; only the accounting adjustment factor changes from the 2026-retrieved vendor hfq snapshot to a forward recursion based on contemporaneous pre-close fields returned by the current vendor query. This is not a historical-vintage archive."}
    for pool in ("1000", "905"):
        picks = ROOT / f"data/v5_submission/sics_real_picks_{pool}.parquet"
        current = run_current(pool, picks)
        causal = run_causal(pool, picks, panel)
        result["pools"][pool] = {
            "frozen_picks_sha256": sha(picks),
            "current_vendor_hfq": current,
            "causal_preclose_factor": causal,
            "cross_segment_holdings": cross_segment_holdings(
                pool, "p21_causal_preclose", "SICS_REAL", panel),
            "delta": {k: round(float(causal[k]) - float(current[k]), 6)
                      for k in ("terminal", "cagr", "mdd_daily", "calmar")},
        }
        log(f"{pool}: current={current['terminal']} causal={causal['terminal']}")
    out = ROOT / "reports/v19_dissertation/P21_CAUSAL_FACTOR_LEDGER.json"
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()

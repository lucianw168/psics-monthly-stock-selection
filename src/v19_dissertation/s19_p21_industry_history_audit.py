#!/usr/bin/env python
"""Independent audit of the available SW2021 industry-history source.

This script does *not* call the result an announcement-time PIT archive.  It
freezes the current Tushare response for SW2021 L1 membership intervals,
documents interval conflicts, and measures coverage against the two frozen
index-member panels.  The output is an audit input for a later sensitivity,
not a replacement for a versioned historical announcement database.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
import tushare as ts


ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
DATA = ROOT / "data/v19_dissertation/p21_pit"
REPORT = ROOT / "reports/v19_dissertation"
RAW = DATA / "audit_sw2021_index_member_raw.parquet"
VERDICT = REPORT / "P21_SW2021_EFFECTIVE_DATE_HISTORY_AUDIT.json"
MEMBER = ROOT / "data/hsp_wm_v4/membership_v4_r2.parquet"
META = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_of(ts_code: str) -> str:
    return ("sh" if str(ts_code).endswith(".SH") else "sz") + str(ts_code)[:6]


def retrieve() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    class_cache = DATA / "audit_sw2021_l1_classify_raw.parquet"
    if RAW.exists() and class_cache.exists() and not os.environ.get(
            "P21_REFRESH_SW2021"):
        stamp = dt.datetime.fromtimestamp(
            RAW.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return pd.read_parquet(RAW), pd.read_parquet(class_cache), (
            f"FROZEN_CACHE_MTIME_{stamp}")
    pro = ts.pro_api()
    queried = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    classes = pro.index_classify(level="L1", src="SW2021")
    if classes is None or len(classes) != 31:
        raise AssertionError(f"expected 31 SW2021 L1 classes, got {0 if classes is None else len(classes)}")
    rows = []
    for r in classes.itertuples(index=False):
        q = pro.index_member(
            index_code=r.index_code,
            fields="index_code,con_code,in_date,out_date,is_new")
        if q is None or q.empty:
            raise AssertionError(f"empty index_member response: {r.index_code}")
        q["l1_code"] = r.index_code
        q["l1_name"] = r.industry_name
        rows.append(q)
        time.sleep(0.04)
    raw = pd.concat(rows, ignore_index=True)
    raw.to_parquet(RAW, index=False)
    classes.to_parquet(class_cache, index=False)
    return raw, classes, queried


def resolve(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = raw.copy()
    d["in_date"] = pd.to_datetime(d["in_date"], format="%Y%m%d", errors="coerce")
    d["out_date"] = pd.to_datetime(d["out_date"], format="%Y%m%d", errors="coerce")
    d["code"] = d["con_code"].map(code_of)
    if d["in_date"].isna().any():
        raise AssertionError("membership row without in_date")

    grid = pd.read_parquet(
        MEMBER,
        columns=["code", "signal_date", "member_905_official",
                 "member_1000_official", "l1_bucket"])
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    grid = grid[grid["member_905_official"] | grid["member_1000_official"]]
    grid = grid.drop_duplicates(["code", "signal_date"])

    joined = grid.merge(
        d[["code", "l1_code", "l1_name", "in_date", "out_date", "is_new"]],
        on="code", how="left")
    active = ((joined["in_date"] <= joined["signal_date"])
              & (joined["out_date"].isna()
                 | (joined["signal_date"] <= joined["out_date"])))
    candidates = joined[active].copy()
    conflict_n = candidates.groupby(["code", "signal_date"]).size()

    # Current-vintage open rows can be retroactively stamped with an old start
    # date and overlap the explicitly bounded historical row.  While a finite
    # historical interval is active it must win; only after it expires may an
    # overlapping open/current row take over.  Within the same row type the
    # latest in_date wins.
    candidates["finite_history_order"] = candidates["out_date"].notna().astype(int)
    candidates["is_new_order"] = candidates["is_new"].eq("Y").astype(int)
    resolved = (candidates.sort_values(
        ["code", "signal_date", "finite_history_order", "in_date",
         "is_new_order"])
        .drop_duplicates(["code", "signal_date"], keep="last"))
    out = grid.merge(
        resolved[["code", "signal_date", "l1_code", "l1_name", "in_date",
                  "out_date"]],
        on=["code", "signal_date"], how="left")

    stats: dict = {
        "interval_resolution": {
            "active_rule": "in_date <= trading_date <= out_date; null out_date is open-ended",
            "overlap_rule": "an active finite-out historical interval overrides an overlapping open/current row; open row takes over only after finite expiry; within same type latest in_date wins",
            "member_code_dates_with_multiple_active_L1_records": int((conflict_n > 1).sum()),
            "share_of_mapped_member_code_dates_with_multiple_active_records": float((conflict_n > 1).mean()),
            "max_active_records_for_one_member_code_date": int(conflict_n.max()),
        },
        "pools": {},
    }
    for pool in ("905", "1000"):
        q = out[out[f"member_{pool}_official"]]
        decision_dates = pd.to_datetime(json.load(
            (META / f"meta_{pool}.json").open())["dec"])
        qd = q[q["signal_date"].isin(decision_dates)]
        both = q["l1_code"].notna() & q["l1_bucket"].ne("UNKNOWN")
        disagree = both & (q["l1_code"].astype(str).str[:6]
                           != q["l1_bucket"].astype(str).str[:6])
        stats["pools"][pool] = {
            "member_code_dates": int(len(q)),
            "effective_interval_coverage": float(q["l1_code"].notna().mean()),
            "old_static_map_coverage": float(q["l1_bucket"].ne("UNKNOWN").mean()),
            "known_label_disagreement_share_of_all_member_dates": float(disagree.mean()),
            "decision_date_coverage": float(qd["l1_code"].notna().mean()),
            "median_UNKNOWN_names_per_decision_date": float(
                qd.groupby("signal_date")["l1_code"].apply(lambda s: s.isna().sum()).median()),
            "known_label_disagreements_on_decision_dates": int((
                qd["l1_code"].notna() & qd["l1_bucket"].ne("UNKNOWN")
                & (qd["l1_code"].astype(str).str[:6]
                   != qd["l1_bucket"].astype(str).str[:6])).sum()),
        }

    ordered = resolved.sort_values(["code", "signal_date"])
    changes = ordered.groupby("code")["l1_code"].apply(
        lambda s: max(0, int((s != s.shift()).sum() - 1)))
    stats["resolved_history"] = {
        "codes_with_at_least_one_L1_change": int((changes > 0).sum()),
        "total_L1_change_events": int(changes.sum()),
        "maximum_changes_for_one_code": int(changes.max()),
    }
    return out, stats


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    raw, classes, queried = retrieve()
    _, stats = resolve(raw)
    raw_dates = raw.copy()
    in_dt = pd.to_datetime(raw_dates["in_date"], format="%Y%m%d", errors="coerce")
    out_dt = pd.to_datetime(raw_dates["out_date"], format="%Y%m%d", errors="coerce")
    record = {
        "verdict": "CURRENT_VINTAGE_EFFECTIVE_DATE_HISTORY_SENSITIVITY_NOT_ANNOUNCEMENT_PIT",
        "queried_utc": queried,
        "provider": "Tushare Pro",
        "apis": [
            "index_classify(level=L1, src=SW2021)",
            "index_member(index_code=<each of 31 L1 codes>)",
        ],
        "raw_response": {
            "path": str(RAW.relative_to(ROOT)),
            "sha256": sha256(RAW),
            "rows": int(len(raw)),
            "distinct_L1": int(raw["l1_code"].nunique()),
            "distinct_codes": int(raw["con_code"].nunique()),
            "open_ended_current_rows": int(raw["out_date"].isna().sum()),
            "historical_exit_rows": int(raw["out_date"].notna().sum()),
            "minimum_in_date": str(in_dt.min().date()),
            "maximum_in_date": str(in_dt.max().date()),
            "maximum_out_date": str(out_dt.max().date()),
        },
        **stats,
        "availability_boundary": {
            "what_is_observed": "effective in_date/out_date history returned by the provider at query time",
            "what_is_not_observed": "historical announcement timestamps, historical API vintages, and whether a later provider correction altered an old interval",
            "required_paper_language": "current-vintage vendor effective-date reconstruction; not announcement-time PIT",
            "conservative_use_rule": "apply the classification known on the prior trading day in the information-lag sensitivity; never backward-fill a later class",
        },
        "why_previous_map_is_not_strict_PIT": {
            "local_snapshot_window": "2026-01-19 to 2026-07-06 only",
            "construction": "latest current-membership snapshot plus in_date masking",
            "counterexample": "several 2026 snapshot L1 changes retained an old 1990s in_date, so in_date is not guaranteed to reset at every reclassification",
        },
    }
    VERDICT.write_text(json.dumps(record, ensure_ascii=False, indent=1))
    md = REPORT / "P21_SW2021_EFFECTIVE_DATE_HISTORY_AUDIT.md"
    md.write_text(
        "# SW2021 effective-date history: independent audit\n\n"
        f"Query time (UTC): `{queried}`. Raw response: `{RAW.relative_to(ROOT)}` "
        f"(SHA256 `{sha256(RAW)}`).\n\n"
        "## Verdict\n\n"
        "This source is usable for a fixed current-vintage effective-date sensitivity, "
        "but it is **not** an archive of announcement-time information sets. The paper "
        "must not call it strict announcement PIT.\n\n"
        "## Frozen resolution rule\n\n"
        "A record is active when `in_date <= trading_date <= out_date`, with a null "
        "out date treated as open-ended. Where provider intervals overlap, an active "
        "finite-out historical record overrides an open/current row; the latter takes "
        "over only after the finite interval expires. Within one row type, latest "
        "`in_date` wins. "
        "This rule was frozen before examining strategy returns.\n\n"
        "## Coverage and changes\n\n"
        f"The response contains {len(raw):,} rows for {raw.con_code.nunique():,} stocks. "
        f"The resolved panel contains {stats['resolved_history']['codes_with_at_least_one_L1_change']} "
        f"stocks with {stats['resolved_history']['total_L1_change_events']} L1 changes. "
        f"CSI 500/CSI 1000 member-date coverage is "
        f"{stats['pools']['905']['effective_interval_coverage']:.2%}/"
        f"{stats['pools']['1000']['effective_interval_coverage']:.2%}.\n\n"
        "## Boundary\n\n"
        "Historical announcement timestamps and historical provider vintages are absent. "
        "Accordingly, a conservative sensitivity should use the prior trading day's "
        "resolved classification and keep uncovered names in UNKNOWN; no later class may "
        "be backward-filled.\n")
    print(VERDICT)
    print(md)


if __name__ == "__main__":
    main()

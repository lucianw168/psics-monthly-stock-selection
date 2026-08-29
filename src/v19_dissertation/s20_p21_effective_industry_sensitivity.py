#!/usr/bin/env python
"""P21 sensitivity to historical SW2021 effective-date classifications.

This is deliberately *not* described as announcement-time PIT.  The locally
retrieved vendor history contains constituent in/out effective dates but no
archive timestamp proving when a row first became public.  To avoid using a
same-day classification, a signal on T is assigned the interval that was
effective on the preceding trading day.  Missing classifications remain an
explicit UNKNOWN bucket; there is no forward/back fill.

The script changes only industry classification and every downstream
industry-dependent aggregate/gate.  Price, flow, chip, LHB, model, portfolio
and execution semantics are held equal to the corrected-current P21 arm.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _release_paths import resolve_source

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
BASE = ROOT / "data/hsp_wm_v4"
V5 = ROOT / "data/hsp_wm_v5"
P21 = ROOT / "data/v19_dissertation/p21_pit"
ALT = P21 / "effective_industry_inputs"
EVENT = P21 / "effective_industry_events"
RPT = ROOT / "reports/v19_dissertation"
RAW = P21 / "audit_sw2021_index_member_raw.parquet"
ALT.mkdir(parents=True, exist_ok=True)
EVENT.mkdir(parents=True, exist_ok=True)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def normalize_code(x: str) -> str:
    x = str(x)
    if "." not in x:
        return x
    number, ex = x.split(".", 1)
    return ("sh" if ex.upper() == "SH" else "sz") + number


def resolve_intervals(rows: pd.DataFrame, lookup: pd.Series) -> np.ndarray:
    """Resolve overlapping vendor intervals without retroactive Y-row backfill."""
    vals = np.full(len(lookup), None, dtype=object)
    ordered = pd.concat([
        rows[rows["out_date_dt"].isna()].sort_values("in_date_dt"),
        rows[rows["out_date_dt"].notna()].sort_values("in_date_dt")])
    for r in ordered.itertuples(index=False):
        active = lookup.ge(r.in_date_dt)
        if pd.notna(r.out_date_dt):
            active &= lookup.le(r.out_date_dt)
        vals[active.to_numpy()] = r.l1_code
    return vals


def build_membership(force: bool = False) -> tuple[Path, dict]:
    out = ALT / "membership_v4_r2.parquet"
    audit_file = ALT / "effective_industry_assignment_audit.json"
    if out.exists() and audit_file.exists() and not force:
        return out, json.load(open(audit_file))

    grid = pd.read_parquet(BASE / "membership_v4_r2.parquet")
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    grid = grid.sort_values(["code", "signal_date"]).reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    prior = {days[i]: (days[i - 1] if i else pd.NaT)
             for i in range(len(days))}
    grid["industry_lookup_date"] = grid["signal_date"].map(prior)

    hist = pd.read_parquet(RAW)
    hist["code"] = hist["con_code"].map(normalize_code)
    hist["in_date_dt"] = pd.to_datetime(hist["in_date"], format="%Y%m%d",
                                         errors="coerce")
    hist["out_date_dt"] = pd.to_datetime(hist["out_date"], format="%Y%m%d",
                                           errors="coerce")
    hist["is_new_rank"] = hist["is_new"].eq("Y").astype(int)
    hist = hist.dropna(subset=["code", "in_date_dt", "l1_code"]).sort_values(
        ["code", "in_date_dt", "is_new_rank"])

    assigned = pd.Series(index=grid.index, dtype=object)
    # An active finite historical interval wins over an overlapping open row;
    # within one row type, the latest in_date wins.
    for code, idx in grid.groupby("code", sort=False).groups.items():
        rows = hist[hist["code"] == code]
        if rows.empty:
            continue
        lookup = grid.loc[idx, "industry_lookup_date"]
        vals = np.full(len(idx), None, dtype=object)
        # Provider history contains exact-in_date ties where a current open
        # row (is_new=Y) was retroactively stamped with the old start date.
        # Lay down open rows first, then let any explicitly bounded historical
        # interval that is active on the lookup date override it.  After the
        # finite interval expires, the open row naturally takes over.
        vals = resolve_intervals(rows, lookup)
        assigned.loc[idx] = vals

    old = grid["l1_bucket"].astype(str)
    grid["l1_code"] = assigned
    grid["has_industry"] = grid["l1_code"].notna()
    grid["l1_bucket"] = grid["l1_code"].fillna("UNKNOWN")
    new = grid["l1_bucket"].astype(str)
    grid = grid.drop(columns="industry_lookup_date")

    known_both = old.ne("UNKNOWN") & new.ne("UNKNOWN")
    # Deterministic examples for exact-in_date finite/open conflicts that
    # invalidated the first reconstruction.  Security identifiers are selected
    # from the authorised input at run time and are not embedded in the public
    # source snapshot.
    pair = hist.groupby(["code", "in_date_dt"]).filter(
        lambda q: q["l1_code"].nunique() > 1 and q["out_date_dt"].notna().any()
        and q["out_date_dt"].isna().any())
    candidates = sorted(pair["code"].unique().tolist())
    examples = []
    for code in candidates:
        q = pair[pair["code"] == code]
        if q.empty:
            continue
        finite = q[q["out_date_dt"].notna()].sort_values(
            ["out_date_dt", "in_date_dt"]).iloc[0]
        openq = q[q["out_date_dt"].isna()].sort_values("in_date_dt")
        if openq.empty:
            continue
        during = pd.Series([finite["out_date_dt"]])
        got = resolve_intervals(hist[hist["code"] == code], during)[0]
        if got != finite["l1_code"]:
            raise AssertionError(f"finite interval did not win for {code}")
        max_out = hist[(hist["code"] == code) &
                       hist["out_date_dt"].notna()]["out_date_dt"].max()
        after = pd.Series([max_out + pd.Timedelta(days=1)])
        got_after = resolve_intervals(hist[hist["code"] == code], after)[0]
        examples.append({
            "code": code, "tie_in_date": str(finite["in_date_dt"].date()),
            "finite_test_date": str(during.iloc[0].date()),
            "expected_finite_l1": str(finite["l1_code"]),
            "resolved_finite_l1": str(got),
            "post_all_finite_date": str(after.iloc[0].date()),
            "resolved_post_finite_l1": None if got_after is None else str(got_after),
            "PASS": True})
        if len(examples) >= 5:
            break
    if len(examples) < 5:
        raise AssertionError("fewer than five finite/open tie examples available")

    audit = {
        "classification_source": str(RAW),
        "source_semantics": "current-vintage vendor history with effective in/out dates; no announcement/version archive",
        "signal_availability_rule": "classification effective on the preceding trading day; no same-day use; no forward/back fill; unmatched rows=UNKNOWN",
        "interval_rule": "in_date <= prior_trading_day(T) <= out_date (inclusive; null out=open); any active finite-out historical interval overrides an overlapping open/current row; within the same type latest in_date wins; after finite expiry the open row takes over",
        "rows": int(len(grid)),
        "unknown_old_rows": int(old.eq("UNKNOWN").sum()),
        "unknown_effective_history_rows": int(new.eq("UNKNOWN").sum()),
        "known_both_rows": int(known_both.sum()),
        "known_both_classification_changed_rows": int(
            (known_both & old.ne(new)).sum()),
        "known_both_changed_fraction": float(
            (known_both & old.ne(new)).sum() / max(known_both.sum(), 1)),
        "first_signal_date_has_no_prior_classification": str(days[0].date()),
        "announcement_time_PIT_claim": False,
        "finite_open_exact_in_date_conflict_codes": int(
            pair["code"].nunique()),
        "manual_interval_resolution_assertions": examples,
        "warning": "This is a conservative effective-date sensitivity, not proof of announcement-time PIT availability.",
        "pool_coverage": {},
    }
    for pool in ("905", "1000"):
        m = grid[f"member_{pool}_official"]
        audit["pool_coverage"][pool] = {
            "member_rows": int(m.sum()),
            "classified_rows": int((m & new.ne("UNKNOWN")).sum()),
            "classified_fraction": float((m & new.ne("UNKNOWN")).sum() /
                                          max(m.sum(), 1)),
            "changed_known_rows": int((m & known_both & old.ne(new)).sum()),
        }
    grid.to_parquet(out, index=False)
    json.dump(audit, open(audit_file, "w"), indent=1, ensure_ascii=False)
    log(f"effective-date membership written: {len(grid):,}")
    return out, audit


def build_industry_tables(force: bool = False) -> dict:
    pind_out = ALT / "pool_industry_day_r2.parquet"
    sec_out = EVENT / "ignition_sector_day.parquet"
    audit_file = ALT / "effective_industry_table_audit.json"
    if pind_out.exists() and sec_out.exists() and audit_file.exists() and not force:
        return json.load(open(audit_file))
    grid = pd.read_parquet(ALT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "l1_bucket",
                                    "member_905_official",
                                    "member_1000_official"])
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    dep = pd.read_parquet(BASE / "execution_day_v4.parquet",
                          columns=["code", "signal_date", "adj_close",
                                   "ret_1d_adj", "amount",
                                   "locked_up_STRICT"])
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    dep = dep.sort_values(["code", "signal_date"])
    dep["above_ma20"] = (dep["adj_close"] > dep.groupby(
        "code", sort=False)["adj_close"].transform(
            lambda s: s.rolling(20).mean())).astype(float)
    flow = pd.read_parquet(BASE / "stock_day_v4.parquet",
                           columns=["code", "signal_date",
                                    "large_net_ratio_pos10"])
    flow["signal_date"] = pd.to_datetime(flow["signal_date"])
    dep = dep.merge(flow, on=["code", "signal_date"], how="left")
    dep = dep.merge(grid, on=["code", "signal_date"], how="inner",
                    validate="one_to_one")
    rows = []
    for pool in ("905", "1000"):
        d = dep[dep[f"member_{pool}_official"] & dep["adj_close"].notna()]
        a = d.groupby(["signal_date", "l1_bucket"]).agg(
            pind_n=("code", "size"),
            pind_breadth=("above_ma20", "mean"),
            pind_flow_persist=("large_net_ratio_pos10",
                lambda s: float((s / 10).mean()) if s.notna().any() else np.nan),
            pind_limit_up=("locked_up_STRICT",
                           lambda s: float(s.fillna(0).mean())),
            pind_ret_mean=("ret_1d_adj", "mean"),
            pind_ret_disp=("ret_1d_adj", "std"),
            pind_amt=("amount", "sum")).reset_index()
        top3 = d.sort_values("amount", ascending=False).groupby(
            ["signal_date", "l1_bucket"]).head(3).groupby(
                ["signal_date", "l1_bucket"])["amount"].sum().rename("amt_top3")
        a = a.merge(top3, on=["signal_date", "l1_bucket"], how="left")
        a["pind_top3_share"] = a["amt_top3"] / a["pind_amt"].replace(0, np.nan)
        a = a.sort_values(["l1_bucket", "signal_date"])
        a["pind_mom20"] = a.groupby("l1_bucket", sort=False)[
            "pind_ret_mean"].transform(lambda s: s.rolling(20).sum())
        a["pool"] = pool
        rows.append(a.drop(columns="amt_top3"))
    pind = pd.concat(rows, ignore_index=True)
    pind.to_parquet(pind_out, index=False)

    # Use the official-preclose rebuilt stock event table if available.  This
    # holds event definition fixed against the corrected-current P21 arm.
    official_event = P21 / "causal_feature_inputs/ignition_stock_day.parquet"
    source_event = official_event if official_event.exists() else (
        V5 / "ignition_stock_day.parquet")
    ign = pd.read_parquet(source_event)
    ign["signal_date"] = pd.to_datetime(ign["signal_date"])
    dd = ign.merge(grid, on=["code", "signal_date"], how="inner",
                   validate="one_to_one")
    secrows = []
    for pool in ("905", "1000"):
        d = dd[dd[f"member_{pool}_official"]]
        a = d.groupby(["signal_date", "l1_bucket"]).agg(
            sec_limitup_n=("lianban", lambda s: int((s >= 1).sum())),
            sec_max_lianban=("lianban", "max"),
            sec_first_board=("first_board", "sum"),
            sec_zhaban=("zhaban", "sum")).reset_index()
        a["sec_zhaban_rate"] = a["sec_zhaban"] / (
            a["sec_zhaban"] + a["sec_limitup_n"]).replace(0, np.nan)
        a["pool"] = pool
        secrows.append(a)
    sec = pd.concat(secrows, ignore_index=True)
    sec.to_parquet(sec_out, index=False)
    symlink(source_event, EVENT / "ignition_stock_day.parquet")
    audit = {"pool_industry_rows": int(len(pind)),
             "industry_event_rows": int(len(sec)),
             "event_stock_source": str(source_event),
             "unknown_preserved": True}
    json.dump(audit, open(audit_file, "w"), indent=1, ensure_ascii=False)
    return audit


def main() -> None:
    _, assignment = build_membership(True)
    for name in ("stock_day_v4.parquet",
                 "market_day_v4_official.parquet", "execution_day_v4.parquet"):
        symlink(BASE / name, ALT / name)
    # Hold the vendor-preclose event-recency definition fixed against the
    # corrected-current matched control.  Using BASE/dslu here while the event
    # table came from the rebuilt ecology would confound industry history with
    # a second change in days-since-limit-up.
    causal_dslu = P21 / "causal_feature_inputs/dslu_r2.parquet"
    if not causal_dslu.exists():
        raise FileNotFoundError("run corrected s17 event rebuild first")
    symlink(causal_dslu, ALT / "dslu_r2.parquet")
    table_audit = build_industry_tables(True)
    lag = load_module("p21lag_effective_industry",
        resolve_source(ROOT, "v19_dissertation/s15_p21_lagged_a3.py"))
    lag.OUT = ALT
    lag.EVENT_BASE = EVENT
    # Match the corrected-current corporate-action control exactly: both flow
    # and price ranks are formed inside the source study pool.  Leaving the
    # generic default here would mix an all-A divergence feature into what is
    # meant to be an industry-classification-only contrast.
    lag.DIVERGENCE_WITHIN_POOL = True
    variant = "sw2021_effective_prior_day"
    lag.build_features(0, variant)
    # DIVERGENCE_WITHIN_POOL changes x6 and therefore cur.  The frozen feature
    # bank's future o_state was built under the old all-A divergence reference;
    # keeping it would change the target as well as industry classification.
    # Reconstruct the four-anchor target from each effective-industry panel's
    # own cur path, exactly as in the corrected-current matched control.
    target_builder = load_module("p21_effective_target_builder",
        resolve_source(ROOT, "v19_dissertation/s17_p21_causal_factor_features.py"))
    for pool in ("905", "1000"):
        target_builder.rebuild_causal_targets(
            P21 / lag.artifact_name("feat", 0, pool, variant))
    result = {
        "scope": "industry-classification-only sensitivity; current-vintage vendor effective-date history observed with one-trading-day availability lag",
        "strict_announcement_PIT": False,
        "assignment_audit": assignment,
        "table_audit": table_audit,
        "pools": {}}
    for pool in ("1000", "905"):
        picks, info = lag.fit_and_pick(pool, 0, variant)
        info["engine_12p5bp"] = lag.run_engine(pool, 0, picks, variant)
        result["pools"][pool] = info
    out = RPT / "P21_SW2021_EFFECTIVE_DATE_SENSITIVITY.json"
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()

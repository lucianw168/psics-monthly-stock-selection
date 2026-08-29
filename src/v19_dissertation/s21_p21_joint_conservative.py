#!/usr/bin/env python
"""P21 joint conservative sensitivity.

Combines, in one full refit/reselection/replay arm:
  * every explanatory input at T-1;
  * prior-snapshot constituents on the 14 decision/snapshot collision dates;
  * SW2021 effective-date industry classifications observable by T-1
    (implemented as the interval active on the prior trading day, UNKNOWN kept);
  * forward-recursive factors using contemporaneous vendor pre-close; and
  * the same vendor-preclose limit ecology.

The arm is intentionally conservative and is reported separately from all
one-factor sensitivities.  It is not a fully vintage-PIT claim: no historical
announcement/version archive exists for the SW classification and T-1 use
cannot prove the original vendor vintages of cyq_perf, LHB or money-flow files.
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _release_paths import resolve_source

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
BASE = ROOT / "data/hsp_wm_v4"
P21 = ROOT / "data/v19_dissertation/p21_pit"
CF = P21 / "causal_feature_inputs"
JOINT = P21 / "joint_conservative_inputs"
EVENT = P21 / "joint_conservative_events"
RPT = ROOT / "reports/v19_dissertation"
NONLAG = RPT / "P21_NONLAG_ROBUSTNESS.json"
INDRAW = P21 / "audit_sw2021_index_member_raw.parquet"
JOINT.mkdir(parents=True, exist_ok=True)
EVENT.mkdir(parents=True, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def collision_dates() -> list[pd.Timestamp]:
    x = json.load(open(NONLAG))
    dates = x["pools"]["1000"]["constituent_snapshot_provenance"][
        "same_day_dates"]
    other = x["pools"]["905"]["constituent_snapshot_provenance"][
        "same_day_dates"]
    if dates != other:
        raise AssertionError("collision-date lists differ across pools")
    return [pd.Timestamp(d) for d in dates]


def assign_effective_industry(frame: pd.DataFrame,
                              calendar: pd.DatetimeIndex,
                              use_prior_trading_day: bool) -> pd.Series:
    """Resolve current-vintage effective intervals on a frozen availability clock."""
    hist = pd.read_parquet(INDRAW)
    hist["code"] = hist["con_code"].map(
        lambda x: ("sh" if str(x).endswith("SH") else "sz") + str(x)[:6])
    hist["in_dt"] = pd.to_datetime(hist["in_date"], format="%Y%m%d",
                                     errors="coerce")
    hist["out_dt"] = pd.to_datetime(hist["out_date"], format="%Y%m%d",
                                      errors="coerce")
    hist["new_rank"] = hist["is_new"].eq("Y").astype(int)
    hist = hist.dropna(subset=["in_dt", "l1_code"]).sort_values(
        ["code", "in_dt", "new_rank"])
    pos = {d: i for i, d in enumerate(calendar)}
    f = frame[["code", "signal_date"]].copy()
    f["signal_date"] = pd.to_datetime(f["signal_date"])
    if use_prior_trading_day:
        prior = {d: (calendar[i - 1] if i else pd.NaT)
                 for d, i in pos.items()}
        lookup = f["signal_date"].map(prior)
    else:
        lookup = f["signal_date"]
    ans = pd.Series(index=f.index, dtype=object)
    for code, idx in f.groupby("code", sort=False).groups.items():
        rows = hist[hist["code"] == code]
        if rows.empty:
            continue
        ldates = lookup.loc[idx]
        vals = np.full(len(idx), None, dtype=object)
        ordered_rows = pd.concat([
            rows[rows["out_dt"].isna()].sort_values("in_dt"),
            rows[rows["out_dt"].notna()].sort_values("in_dt")])
        for r in ordered_rows.itertuples(index=False):
            active = ldates.ge(r.in_dt)
            if pd.notna(r.out_dt):
                active &= ldates.le(r.out_dt)
            vals[active.to_numpy()] = r.l1_code
        ans.loc[idx] = vals
    return ans


def build_joint_membership(force=True) -> tuple[Path, dict]:
    grid = pd.read_parquet(BASE / "membership_v4_r2.parquet")
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    # The joint model observes explanatory inputs at S=T-1.  A class effective
    # on S is assumed usable at decision T under the one-trading-day lag, so the
    # interval is resolved exactly once at S (not again at S-1/T-2).
    grid["l1_code"] = assign_effective_industry(
        grid[["code", "signal_date"]], days,
        use_prior_trading_day=False)
    grid["has_industry"] = grid["l1_code"].notna()
    grid["l1_bucket"] = grid["l1_code"].fillna("UNKNOWN")
    pos = {d: i for i, d in enumerate(days)}
    collision_audit = []
    additions = []
    for T in collision_dates():
        if T not in pos or pos[T] == 0:
            continue
        S = days[pos[T] - 1]
        cur_idx = grid.index[grid["signal_date"].eq(T)]
        prev = grid[grid["signal_date"].eq(S)].copy()
        for pool in ("905", "1000"):
            flag = f"member_{pool}_official"
            pmap = prev.set_index("code")[flag]
            grid.loc[cur_idx, flag] = grid.loc[cur_idx, "code"].map(
                pmap).fillna(False).to_numpy(bool)
        existing = set(grid.loc[cur_idx, "code"])
        missing = prev[(prev["member_905_official"] |
                        prev["member_1000_official"]) &
                       ~prev["code"].isin(existing)].copy()
        if len(missing):
            missing["signal_date"] = T
            missing["l1_code"] = assign_effective_industry(
                missing[["code", "signal_date"]], days,
                use_prior_trading_day=False).to_numpy()
            missing["has_industry"] = missing["l1_code"].notna()
            missing["l1_bucket"] = missing["l1_code"].fillna("UNKNOWN")
            additions.append(missing)
        after_counts = {}
        for pool in ("905", "1000"):
            flag = f"member_{pool}_official"
            after_counts[pool] = int(prev[flag].sum())
        collision_audit.append({"decision_date": str(T.date()),
                                "prior_trading_date": str(S.date()),
                                "rows_appended_for_dropped_names": int(len(missing)),
                                "prior_member_counts": after_counts})
    if additions:
        grid = pd.concat([grid] + additions, ignore_index=True)

    # A target-date constituent can be absent as an entire row from the
    # source-date membership/price grid (rather than merely carrying a false
    # source-member flag).  Industry is nevertheless observable from the
    # current-vintage effective-date history at S=T-1.  Materialise a
    # non-member source-clock row for every such candidate so classification
    # never depends on price-row availability.  The synthetic row is *not*
    # admitted to the source constituent CDF and supplies no price/flow data.
    anchors = set(days[60::5])
    target_candidates = grid[
        grid["signal_date"].isin(anchors) &
        (grid["member_905_official"] | grid["member_1000_official"])
    ].sort_values(["signal_date", "code"]).drop_duplicates(
        ["signal_date", "code"], keep="last").copy()
    target_candidates["target_date"] = target_candidates["signal_date"]
    target_candidates["signal_date"] = target_candidates["target_date"].map(
        {d: days[pos[d] - 1] for d in anchors if pos.get(d, 0) > 0})
    existing_source_keys = pd.MultiIndex.from_frame(
        grid[["signal_date", "code"]])
    candidate_source_keys = pd.MultiIndex.from_frame(
        target_candidates[["signal_date", "code"]])
    missing_source = ~candidate_source_keys.isin(existing_source_keys)
    source_coverage = target_candidates.loc[missing_source].copy()
    if len(source_coverage):
        source_coverage["member_905_official"] = False
        source_coverage["member_1000_official"] = False
        for c in ("has_price", "tradable_buy", "tradable_sell", "has_flow"):
            source_coverage[c] = False
        source_coverage["l1_code"] = assign_effective_industry(
            source_coverage[["code", "signal_date"]], days,
            use_prior_trading_day=False).to_numpy()
        source_coverage["has_industry"] = source_coverage["l1_code"].notna()
        source_coverage["l1_bucket"] = source_coverage[
            "l1_code"].fillna("UNKNOWN")
        source_coverage = source_coverage.drop(columns="target_date")
        grid = pd.concat([grid, source_coverage], ignore_index=True)
    grid = grid.sort_values(["code", "signal_date"]).drop_duplicates(
        ["code", "signal_date"], keep="last")
    out = JOINT / "membership_v4_r2.parquet"
    grid.to_parquet(out, index=False)
    audit = {"industry": {
                 "source": str(INDRAW),
                 "clock": "classification effective at source S=T-1; assumed usable at decision T under one-trading-day lag; interval rule applied once (not T-2)",
                 "announcement_time_PIT_claim": False},
             "snapshot_rule": "on all 14 decision/snapshot collisions, target candidate flags are copied from the preceding trading-day/prior snapshot composition; dropped names absent from the current grid are appended",
             "n_collision_dates": len(collision_audit),
             "collision_details": collision_audit,
             "candidate_industry_resolved_directly_by_code_source_date": True,
             "candidate_source_clock_rows_materialized": int(len(source_coverage)),
             "candidate_source_clock_rows_with_known_industry": int(
                 source_coverage["l1_code"].notna().sum()),
             "joint_grid_rows": int(len(grid)),
             "duplicates": int(grid.duplicated(["code", "signal_date"]).sum())}
    json.dump(audit, open(JOINT / "joint_membership_audit.json", "w"),
              indent=1, ensure_ascii=False)
    return out, audit


def build_joint_causal_stock_features() -> tuple[Path, dict]:
    """Build the causal price feature panel on the *T-1 source dates*.

    The standalone factor-feature sensitivity (s17) only materialises the
    original five-day anchor dates because its information lag is zero.  The
    joint arm is deliberately different: every explanatory input is observed
    one trading day before the anchor.  Reusing the s17 anchor-only file would
    therefore leave almost every T-1 observation missing.  This routine
    recomputes the corporate-action-sensitive rolling features continuously by
    code on the complete causal panel and then takes exactly the source dates
    required by the lag-one builder.

    Rows belonging to either study universe never fall back to the historical
    hfq feature when the causal value is missing.  Outside-universe values are
    immaterial because the joint arm opts into within-pool divergence ranks,
    but are retained to preserve the stock-table schema.
    """
    out = JOINT / "stock_day_v4.parquet"
    grid = pd.read_parquet(JOINT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date",
                                    "member_905_official",
                                    "member_1000_official"])
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    anchors = days[60::5]
    pos = {d: i for i, d in enumerate(days)}
    # The joint target panel at T is needed to construct a causal future-state
    # label under the same prior-snapshot candidate universe; the explanatory
    # panel is observed at T-1.  Materialise both clocks.
    wanted = set(anchors) | {
        days[pos[t] - 1] for t in anchors if pos[t] > 0}
    universe_codes = set(grid.loc[
        grid["member_905_official"] | grid["member_1000_official"],
        "code"])

    causal = pd.read_parquet(P21 / "execution_day_causal_preclose.parquet",
                             columns=["code", "signal_date", "segment_id",
                                      "adj_close"])
    causal["signal_date"] = pd.to_datetime(causal["signal_date"])
    causal = causal.sort_values(["code", "signal_date"]).reset_index(drop=True)
    if causal.duplicated(["code", "signal_date"]).any():
        raise AssertionError("duplicate causal code/date rows")
    g = causal.groupby("code", sort=False)
    causal["ret_1d_causal"] = g["adj_close"].pct_change(fill_method=None)
    for n in (5, 20):
        causal[f"mom_{n}_causal"] = (
            causal["adj_close"] / g["adj_close"].shift(n) - 1)
    ma20 = g["adj_close"].transform(lambda s: s.rolling(20, 10).mean())
    hi20 = g["adj_close"].transform(lambda s: s.rolling(20, 10).max())
    lo20 = g["adj_close"].transform(lambda s: s.rolling(20, 10).min())
    causal["px_vs_ma20_causal"] = causal["adj_close"] / ma20 - 1
    causal["pos_in_20d_range_causal"] = (
        (causal["adj_close"] - lo20) /
        (hi20 - lo20).replace(0, np.nan))
    causal["pct_from_20d_high_causal"] = causal["adj_close"] / hi20 - 1
    causal["vol20_causal"] = g["ret_1d_causal"].transform(
        lambda s: s.rolling(20, 10).std())
    causal["vol60_causal"] = g["ret_1d_causal"].transform(
        lambda s: s.rolling(60, 30).std())

    prev_code = causal["code"].shift().eq(causal["code"])
    boundary = prev_code & causal["segment_id"].ne(
        causal["segment_id"].shift())
    expected = causal["adj_close"] / causal["adj_close"].shift() - 1
    chk = boundary & causal["adj_close"].notna() & causal[
        "adj_close"].shift().notna()
    boundary_err = float((causal.loc[chk, "ret_1d_causal"] -
                          expected.loc[chk]).abs().max()) if chk.any() else 0.0
    if boundary_err > 1e-12:
        raise AssertionError("joint causal rolling features reset at an "
                             f"accounting segment: {boundary_err}")

    old = pd.read_parquet(BASE / "stock_day_v4.parquet",
                          filters=[("signal_date", "in", list(wanted))])
    old["signal_date"] = pd.to_datetime(old["signal_date"])
    causal_cols = ["code", "signal_date", "mom_5_causal",
                   "mom_20_causal", "px_vs_ma20_causal",
                   "pos_in_20d_range_causal", "pct_from_20d_high_causal",
                   "vol20_causal", "vol60_causal"]
    old = old.merge(causal.loc[causal["signal_date"].isin(wanted),
                                  causal_cols],
                    on=["code", "signal_date"], how="left",
                    validate="one_to_one")
    in_scope = old["code"].isin(universe_codes)
    replacement = {
        "mom_5": "mom_5_causal", "mom_20": "mom_20_causal",
        "px_vs_ma20": "px_vs_ma20_causal",
        "pos_in_20d_range": "pos_in_20d_range_causal",
        "pct_from_20d_high": "pct_from_20d_high_causal",
        "vol20": "vol20_causal", "vol60": "vol60_causal",
    }
    market_component = old["mom_20"] - old["rs_stock_vs_mkt_20"]
    missing = {}
    for dst, src in replacement.items():
        missing[dst] = int((in_scope & old[src].isna()).sum())
        # pandas 3 rejects assigning the float64 causal calculation into the
        # frozen panel's float32 block.  Promote explicitly; no values change.
        old[dst] = old[dst].astype("float64")
        old.loc[in_scope, dst] = old.loc[in_scope, src]
    # The market leg embedded in the frozen relative-strength feature is an
    # index series and is not affected by stock corporate actions.  Preserve
    # that leg while replacing the stock momentum numerator.
    old["rs_stock_vs_mkt_20"] = old["rs_stock_vs_mkt_20"].astype("float64")
    old.loc[in_scope, "rs_stock_vs_mkt_20"] = (
        old.loc[in_scope, "mom_20_causal"] -
        market_component.loc[in_scope])
    old = old.drop(columns=list(replacement.values()))

    # The stock row's industry is also resolved at the source date.  Missing
    # classifications remain UNKNOWN downstream rather than being dropped.
    previous_l1 = old["l1_code"].copy()
    old["l1_code"] = assign_effective_industry(
        old[["code", "signal_date"]], days,
        use_prior_trading_day=False)
    if old.duplicated(["code", "signal_date"]).any():
        raise AssertionError("joint stock panel contains duplicate rows")
    old.to_parquet(out, index=False)
    audit = {
        "source_clock": "target anchors T plus explanatory source dates T-1",
        "n_source_dates": int(len(wanted)),
        "source_date_min": str(min(wanted).date()),
        "source_date_max": str(max(wanted).date()),
        "rows": int(len(old)),
        "study_universe_rows": int(in_scope.sum()),
        "missing_causal_values_by_feature": missing,
        "outside_universe_current_vintage_rows_retained_but_unused_for_divergence": int((~in_scope).sum()),
        "divergence_reference": "within-source-study-pool; no outside-universe current-vintage rank enters the model",
        "industry_classified_fraction": float(old["l1_code"].notna().mean()),
        "industry_changed_known_rows": int((previous_l1.notna() &
            old["l1_code"].notna() & previous_l1.ne(old["l1_code"])).sum()),
        "time_series_grouping": "code only; segment_id never resets rolling windows",
        "cross_segment_pairs": int(boundary.sum()),
        "cross_segment_return_max_abs_error": boundary_err,
    }
    json.dump(audit, open(JOINT / "joint_stock_feature_audit.json", "w"),
              indent=1, ensure_ascii=False)
    return out, audit


def build_joint_tables() -> dict:
    grid = pd.read_parquet(JOINT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "l1_bucket",
                                    "member_905_official",
                                    "member_1000_official"])
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    panel = pd.read_parquet(P21 / "execution_day_causal_preclose.parquet",
                            columns=["code", "signal_date", "adj_close",
                                     "amount"])
    panel["signal_date"] = pd.to_datetime(panel["signal_date"])
    panel = panel.sort_values(["code", "signal_date"]).reset_index(drop=True)
    if panel.duplicated(["code", "signal_date"]).any():
        raise AssertionError("duplicate causal code/date")
    gp = panel.groupby("code", sort=False)
    panel["ret_1d_adj"] = gp["adj_close"].pct_change(fill_method=None)
    ma20 = gp["adj_close"].transform(lambda s: s.rolling(20).mean())
    hi250 = gp["adj_close"].transform(lambda s: s.rolling(250, 60).max())
    panel["above_ma20"] = (panel["adj_close"] > ma20).astype(float)
    panel["new_high"] = (panel["adj_close"] >= hi250 * .999).astype(float)
    flow = pd.read_parquet(BASE / "stock_day_v4.parquet",
                           columns=["code", "signal_date",
                                    "large_net_ratio_pos10"])
    flow["signal_date"] = pd.to_datetime(flow["signal_date"])
    event = pd.read_parquet(CF / "ignition_stock_day.parquet")
    event["signal_date"] = pd.to_datetime(event["signal_date"])
    event["official_limitup"] = event["lianban"].fillna(0).ge(1)
    d = panel.merge(flow, on=["code", "signal_date"], how="left").merge(
        event[["code", "signal_date", "official_limitup"]],
        on=["code", "signal_date"], how="left").merge(
        grid, on=["code", "signal_date"], how="inner")
    rows, market_rows = [], []
    for pool in ("905", "1000"):
        q = d[d[f"member_{pool}_official"] & d["adj_close"].notna()]
        a = q.groupby(["signal_date", "l1_bucket"]).agg(
            pind_n=("code", "size"), pind_breadth=("above_ma20", "mean"),
            pind_flow_persist=("large_net_ratio_pos10",
                lambda s: float((s / 10).mean()) if s.notna().any() else np.nan),
            pind_limit_up=("official_limitup",
                           lambda s: float(s.fillna(False).mean())),
            pind_ret_mean=("ret_1d_adj", "mean"),
            pind_ret_disp=("ret_1d_adj", "std"),
            pind_amt=("amount", "sum")).reset_index()
        top3 = q.sort_values("amount", ascending=False).groupby(
            ["signal_date", "l1_bucket"]).head(3).groupby(
                ["signal_date", "l1_bucket"])["amount"].sum().rename("amt_top3")
        a = a.merge(top3, on=["signal_date", "l1_bucket"], how="left")
        a["pind_top3_share"] = a["amt_top3"] / a["pind_amt"].replace(0, np.nan)
        a = a.sort_values(["l1_bucket", "signal_date"])
        a["pind_mom20"] = a.groupby("l1_bucket", sort=False)[
            "pind_ret_mean"].transform(lambda s: s.rolling(20).sum())
        a["pool"] = pool
        rows.append(a.drop(columns="amt_top3"))
        m = q.groupby("signal_date").agg(
            pool_limit_up=("official_limitup",
                           lambda s: float(s.fillna(False).mean())),
            pool_amt=("amount", "sum"),
            pool_breadth=("above_ma20", "mean"),
            pool_new_high=("new_high", "mean"),
            pool_ret_disp=("ret_1d_adj", "std")).reset_index()
        m["pool"] = pool
        market_rows.append(m)
    pind = pd.concat(rows, ignore_index=True)
    pind.to_parquet(JOINT / "pool_industry_day_r2.parquet", index=False)
    replacement = pd.concat(market_rows, ignore_index=True)
    oldm = pd.read_parquet(CF / "market_day_v4_official.parquet")
    oldm["signal_date"] = pd.to_datetime(oldm["signal_date"])
    repl_cols = ["pool_limit_up", "pool_amt", "pool_breadth",
                 "pool_new_high", "pool_ret_disp"]
    oldm = oldm.drop(columns=repl_cols).merge(
        replacement, on=["pool", "signal_date"], how="left")
    oldm.to_parquet(JOINT / "market_day_v4_official.parquet", index=False)

    # Contemporaneous vendor-preclose ecology under the same industry history.
    dd = event.drop(columns="official_limitup").merge(
        grid, on=["code", "signal_date"], how="inner")
    sr = []
    for pool in ("905", "1000"):
        q = dd[dd[f"member_{pool}_official"]]
        a = q.groupby(["signal_date", "l1_bucket"]).agg(
            sec_limitup_n=("lianban", lambda s: int((s >= 1).sum())),
            sec_max_lianban=("lianban", "max"),
            sec_first_board=("first_board", "sum"),
            sec_zhaban=("zhaban", "sum")).reset_index()
        a["sec_zhaban_rate"] = a["sec_zhaban"] / (
            a["sec_zhaban"] + a["sec_limitup_n"]).replace(0, np.nan)
        a["pool"] = pool
        sr.append(a)
    sec = pd.concat(sr, ignore_index=True)
    sec.to_parquet(EVENT / "ignition_sector_day.parquet", index=False)
    link(CF / "ignition_stock_day.parquet", EVENT / "ignition_stock_day.parquet")

    # Rebuild days-since-limit-up from the same pre-close-reference event flag.
    ed = event.sort_values(["code", "signal_date"]).copy()
    lu = ed["lianban"].fillna(0).ge(1)
    ed["_last_lu"] = ed["signal_date"].where(lu).groupby(ed["code"]).ffill()
    ed["days_since_limit_up_r2"] = (
        ed["signal_date"] - ed["_last_lu"]).dt.days.clip(upper=90).fillna(90)
    ed[["code", "signal_date", "days_since_limit_up_r2"]].to_parquet(
        JOINT / "dslu_r2.parquet", index=False)
    return {"pool_industry_rows": int(len(pind)),
            "market_rows": int(len(replacement)),
            "sector_event_rows": int(len(sec)),
            "factor_time_series_grouping": "code-only continuous",
            "contemporaneous_vendor_preclose_limit_ecology": True,
            "historical_vendor_vintage_archive": False}


def apply_joint_causal_labels(lag, target_builder) -> dict:
    """Replace the frozen hfq target with a joint-universe causal target.

    The generic lag builder imports ``o_state`` from the frozen feature bank.
    That is correct for the ordinary publication-lag sensitivity, but not for
    a joint corporate-action arm: it would train on a current-vintage hfq
    future state while all inputs and execution use the forward-recursive
    factor.  We first build a zero-lag target panel under the *same* joint
    prior-snapshot membership and causal event/industry tables, reconstruct its
    four-anchor future state, and then merge that target into the T-1 panel.
    This also retains names appended from the prior snapshot that are absent
    from the ordinary s17 candidate universe.
    """
    audit = {}
    target_variant = "joint_target"
    lag.build_features(0, target_variant)
    for pool in ("905", "1000"):
        target_path = JOINT / lag.artifact_name(
            "feat", 0, pool, target_variant)
        target_builder.rebuild_causal_targets(target_path)
        target = pd.read_parquet(target_path,
                                 columns=["signal_date", "code", "o_state"])
        target["signal_date"] = pd.to_datetime(target["signal_date"])
        lagged_path = JOINT / lag.artifact_name(
            "feat", 1, pool, "joint_conservative")
        x = pd.read_parquet(lagged_path)
        x["signal_date"] = pd.to_datetime(x["signal_date"])
        old = x["o_state"].copy()
        x = x.drop(columns=["o_state"]).merge(
            target, on=["signal_date", "code"], how="left",
            validate="one_to_one")
        x["innov"] = x["o_state"] - x["cur"]
        x.to_parquet(lagged_path, index=False)
        target_keys = set(zip(target.signal_date, target.code))
        lag_keys = set(zip(x.signal_date, x.code))
        audit[pool] = {
            "lagged_rows": int(len(x)),
            "causal_target_rows": int(len(target)),
            "lagged_rows_with_causal_o_state": int(x["o_state"].notna().sum()),
            "lagged_candidate_keys_missing_from_joint_target_panel": int(
                len(lag_keys - target_keys)),
            "old_frozen_hfq_o_state_replaced_rows": int(old.notna().sum()),
            "label_definition": "joint prior-snapshot causal o_state(T; mean cur at T+1..T+4 anchors) minus causal cur(T-1)",
        }
        if len(lag_keys - target_keys):
            raise AssertionError(
                f"{pool}: joint lagged candidates missing joint causal target rows")
    json.dump(audit, open(JOINT / "joint_causal_label_audit.json", "w"),
              indent=1, ensure_ascii=False)
    return audit


def main():
    required = [P21 / "execution_day_causal_preclose.parquet",
                CF / "stock_day_v4.parquet",
                CF / "market_day_v4_official.parquet",
                CF / "ignition_stock_day.parquet"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("run corrected s17 first: " + repr(missing))
    _, membership_audit = build_joint_membership()
    _, stock_audit = build_joint_causal_stock_features()
    link(P21 / "execution_day_causal_preclose.parquet",
         JOINT / "execution_day_v4.parquet")
    table_audit = build_joint_tables()

    lag = load_module("p21_joint_lag",
        resolve_source(ROOT, "v19_dissertation/s15_p21_lagged_a3.py"))
    factor = load_module("p21_joint_factor",
        resolve_source(ROOT, "v19_dissertation/s16_p21_causal_factor_engine.py"))
    target_builder = load_module("p21_joint_target_builder",
        resolve_source(ROOT, "v19_dissertation/s17_p21_causal_factor_features.py"))
    lag.OUT = JOINT
    # Isolate all joint feature/z/pick intermediates.  The generic artifact
    # names for lag>0 predate variants and would otherwise overwrite the valid
    # ordinary lag-one sensitivity in the parent P21 directory.
    lag.P21 = JOINT
    lag.EVENT_BASE = EVENT
    # Both flow and price percentiles must be formed in the same causal study
    # pool.  An all-A rank would mix rebuilt study-universe prices with
    # current-vintage outside-universe hfq prices.
    lag.DIVERGENCE_WITHIN_POOL = True
    variant = "joint_conservative"
    lag.build_features(1, variant)
    label_audit = apply_joint_causal_labels(lag, target_builder)
    panel = P21 / "execution_day_causal_preclose.parquet"
    result = {"scope": __doc__,
              "vintage_boundary": "T-1 mitigates publication-lag risk but does not create missing vendor revision archives for cyq_perf/chip, LHB, money-flow or SW classification. This is a joint conservative sensitivity, not proof of full data-vintage PIT.",
              "full_data_vintage_PIT_claim": False,
              "membership_audit": membership_audit,
              "stock_audit": stock_audit,
              "causal_label_audit": label_audit,
              "table_audit": table_audit, "pools": {}}
    for pool in ("1000", "905"):
        picks, info = lag.fit_and_pick(pool, 1, variant)
        q = pd.read_parquet(picks)
        q["arm"] = "JOINT_CONSERVATIVE"
        final = P21 / f"picks_joint_conservative_{pool}.parquet"
        q.to_parquet(final, index=False)
        # The final arm label differs from the lag builder's intermediate
        # label; hash the file actually named in the report.
        info["picks_sha256"] = lag.sha(final)
        perf = factor.run_causal(pool, final, panel,
                                 tag="p21_joint_conservative")
        info["causal_engine_12p5bp"] = perf
        info["picks_file"] = str(final)
        result["pools"][pool] = info
    out = RPT / "P21_JOINT_CONSERVATIVE.json"
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()

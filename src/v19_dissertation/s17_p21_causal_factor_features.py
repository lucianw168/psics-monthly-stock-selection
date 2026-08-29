#!/usr/bin/env python
"""P21 dual-universe causal-factor FEATURE sensitivity.

Unlike the same-picks ledger check, this stage rebuilds price-derived members
for stocks observed in the two study universes and price-derived X/Z/M states,
recomputes the future-state innovation target, refits the fixed three-seed HGB
walk-forward learner, reselects stocks, and finally executes the new picks with
the same forward-only preclose factor.

Non-price inputs are fixed.  The full-market divergence rank retains the
current-vintage price path for stocks outside both study universes because the
audited execution panel has no causal pre-close history for them.  Accordingly
this is a dual-universe partial factor sensitivity, not an all-A-share rebuild.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _release_paths import resolve_source

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
BASE = ROOT / "data/hsp_wm_v4"
P21 = ROOT / "data/v19_dissertation/p21_pit"
ALT = P21 / "causal_feature_inputs"
CURRENT_MATCHED = P21 / "corrected_current_factor_inputs"
RPT = ROOT / "reports/v19_dissertation"
P21.mkdir(parents=True, exist_ok=True)
ALT.mkdir(parents=True, exist_ok=True)
CURRENT_MATCHED.mkdir(parents=True, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def link(name: str):
    dst = ALT / name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(BASE / name, dst)


def prepare_current_matched_inputs() -> None:
    """Give the current-factor arm the causal arm's event-recency clock.

    ``lag.OUT`` controls both price-factor tables and ``dslu_r2``.  Pointing
    the matched current arm directly at BASE therefore mixed the old frozen
    days-since-limit-up series with the causal arm's vendor-preclose rebuilt
    ecology.  This small input view keeps every ordinary current-factor table
    from BASE but explicitly shares ALT/dslu_r2 with the causal arm.  Thus the
    only intended matched-arm difference is the stock corporate-action price
    path (and the price-derived pool aggregates that follow from it).
    """
    mapping = {
        "membership_v4_r2.parquet": BASE / "membership_v4_r2.parquet",
        "stock_day_v4.parquet": BASE / "stock_day_v4.parquet",
        "pool_industry_day_r2.parquet": BASE / "pool_industry_day_r2.parquet",
        "market_day_v4_official.parquet": BASE / "market_day_v4_official.parquet",
        "execution_day_v4.parquet": BASE / "execution_day_v4.parquet",
        "dslu_r2.parquet": ALT / "dslu_r2.parquet",
    }
    for name, src in mapping.items():
        dst = CURRENT_MATCHED / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)
    json.dump({
        "matched_current_price_factor_source": str(BASE),
        "shared_event_recency_source": str(ALT / "dslu_r2.parquet"),
        "shared_event_table_source": str(ALT),
        "intended_matched_difference": "corporate-action price-factor path only",
    }, open(CURRENT_MATCHED / "matched_input_view.json", "w"),
       indent=1, ensure_ascii=False)


def causal_stock_features(force=False) -> Path:
    out = ALT / "stock_day_v4.parquet"
    if out.exists() and not force:
        return out
    cf = pd.read_parquet(P21 / "execution_day_causal_preclose.parquet",
                         columns=["code", "signal_date", "segment_id",
                                  "raw_close", "adj_close"])
    cf["signal_date"] = pd.to_datetime(cf["signal_date"])
    # ``segment_id`` is only an accounting normalization boundary.  It is not
    # an economic break in the observed price history.  Resetting lag/rolling
    # features there would give the causal-factor arm artificial missing
    # histories that the current-vintage arm does not have.  Every time-series
    # feature is therefore continuous within code and is allowed to break only
    # when an observation is genuinely absent from the canonical panel.
    cf = cf.sort_values(["code", "signal_date"]).reset_index(drop=True)
    if cf.duplicated(["code", "signal_date"]).any():
        raise AssertionError("causal panel has duplicate code-date rows")
    g = cf.groupby("code", sort=False)
    cf["ret_1d_causal"] = g["adj_close"].pct_change(fill_method=None)
    for n in (5, 20):
        cf[f"mom_{n}_causal"] = cf["adj_close"] / g["adj_close"].shift(n) - 1
    ma20 = g["adj_close"].transform(lambda s: s.rolling(20, 10).mean())
    hi20 = g["adj_close"].transform(lambda s: s.rolling(20, 10).max())
    lo20 = g["adj_close"].transform(lambda s: s.rolling(20, 10).min())
    cf["px_vs_ma20_causal"] = cf["adj_close"] / ma20 - 1
    cf["pos_in_20d_range_causal"] = ((cf["adj_close"] - lo20) /
        (hi20 - lo20).replace(0, np.nan))
    cf["pct_from_20d_high_causal"] = cf["adj_close"] / hi20 - 1
    cf["vol20_causal"] = g["ret_1d_causal"].transform(
        lambda s: s.rolling(20, 10).std())
    cf["vol60_causal"] = g["ret_1d_causal"].transform(
        lambda s: s.rolling(60, 30).std())

    prev_code = cf["code"].shift().eq(cf["code"])
    seg_boundary = prev_code & cf["segment_id"].ne(cf["segment_id"].shift())
    expected = cf["adj_close"] / cf["adj_close"].shift() - 1
    chk = seg_boundary & cf["adj_close"].notna() & cf["adj_close"].shift().notna()
    max_boundary_err = float((cf.loc[chk, "ret_1d_causal"] -
                              expected.loc[chk]).abs().max()) if chk.any() else 0.0
    if max_boundary_err > 1e-12:
        raise AssertionError(f"segment boundary reset leaked into stock features: {max_boundary_err}")

    # Only anchor rows are needed downstream.  Include the full old-market
    # cross-section on those dates so the divergence rank remains equivalent.
    grid = pd.read_parquet(BASE / "membership_v4_r2.parquet",
                           columns=["signal_date"])
    days = pd.DatetimeIndex(sorted(pd.to_datetime(grid["signal_date"]).unique()))
    anchors = set(days[60::5])
    import pyarrow.parquet as pq
    cols = pq.ParquetFile(BASE / "stock_day_v4.parquet").schema_arrow.names
    old = pd.read_parquet(BASE / "stock_day_v4.parquet",
                          filters=[("signal_date", "in", list(anchors))])
    old["signal_date"] = pd.to_datetime(old["signal_date"])
    newcols = ["code", "signal_date", "mom_5_causal", "mom_20_causal",
               "px_vs_ma20_causal", "pos_in_20d_range_causal",
               "pct_from_20d_high_causal", "vol20_causal", "vol60_causal"]
    old = old.merge(cf[cf["signal_date"].isin(anchors)][newcols],
                    on=["code", "signal_date"], how="left")
    # Codes outside the two study universes retain their old values solely to
    # preserve the all-market rank used by the divergence feature.
    for c in ("mom_5", "mom_20", "px_vs_ma20", "pos_in_20d_range",
              "pct_from_20d_high", "vol20", "vol60"):
        old[c + "_causal"] = old[c + "_causal"].fillna(old[c])
    market_component = old["mom_20"] - old["rs_stock_vs_mkt_20"]
    old["rs_stock_vs_mkt_20"] = old["mom_20_causal"] - market_component
    old["mom_5"] = old["mom_5_causal"]
    old["mom_20"] = old["mom_20_causal"]
    old["px_vs_ma20"] = old["px_vs_ma20_causal"]
    old["pos_in_20d_range"] = old["pos_in_20d_range_causal"]
    old["pct_from_20d_high"] = old["pct_from_20d_high_causal"]
    old["vol20"] = old["vol20_causal"]
    old["vol60"] = old["vol60_causal"]
    flow_rank = old.groupby("signal_date")["large_net_ratio_mean5"].rank(pct=True)
    price_rank = old.groupby("signal_date")["mom_5"].rank(pct=True)
    old["divergence_flow_minus_price_5"] = flow_rank - price_rank
    old = old[cols]
    original_anchor_rows = len(pd.read_parquet(
        BASE / "stock_day_v4.parquet", columns=["code", "signal_date"],
        filters=[("signal_date", "in", list(anchors))]))
    if len(old) != original_anchor_rows or old.duplicated(
            ["code", "signal_date"]).any():
        raise AssertionError("causal/current stock feature panels are not row matched")
    old.to_parquet(out, index=False)
    audit = {
        "time_series_grouping": "code only; segment_id never resets lag/rolling windows",
        "rows": int(len(cf)),
        "unique_code_date": True,
        "cross_segment_adjacent_pairs": int(seg_boundary.sum()),
        "cross_segment_pairs_with_prices": int(chk.sum()),
        "cross_segment_return_max_abs_error": max_boundary_err,
        "paired_anchor_rows_current": int(original_anchor_rows),
        "paired_anchor_rows_causal": int(len(old)),
        "row_match": bool(len(old) == original_anchor_rows),
    }
    json.dump(audit, open(ALT / "segment_continuity_stock_audit.json", "w"),
              indent=1, ensure_ascii=False)
    log(f"causal stock anchor features: {len(old):,}")
    return out


def causal_pool_tables(force=False):
    pind_out = ALT / "pool_industry_day_r2.parquet"
    mkt_out = ALT / "market_day_v4_official.parquet"
    if pind_out.exists() and mkt_out.exists() and not force:
        return pind_out, mkt_out
    dep = pd.read_parquet(P21 / "execution_day_causal_preclose.parquet",
                          columns=["code", "signal_date", "segment_id",
                                   "adj_close", "amount", "locked_up_STRICT"])
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    dep = dep.sort_values(["code", "signal_date"]).reset_index(drop=True)
    if dep.duplicated(["code", "signal_date"]).any():
        raise AssertionError("causal execution panel has duplicate code-date rows")
    g = dep.groupby("code", sort=False)
    dep["ret_1d_adj"] = g["adj_close"].pct_change(fill_method=None)
    ma20 = g["adj_close"].transform(lambda s: s.rolling(20, 10).mean())
    hi250 = g["adj_close"].transform(lambda s: s.rolling(250, 60).max())
    dep["above_ma20"] = (dep["adj_close"] > ma20).astype(float)
    dep["new_high"] = (dep["adj_close"] >= hi250 * .999).astype(float)
    prev_code = dep["code"].shift().eq(dep["code"])
    seg_boundary = prev_code & dep["segment_id"].ne(dep["segment_id"].shift())
    expected = dep["adj_close"] / dep["adj_close"].shift() - 1
    chk = seg_boundary & dep["adj_close"].notna() & dep["adj_close"].shift().notna()
    max_boundary_err = float((dep.loc[chk, "ret_1d_adj"] -
                              expected.loc[chk]).abs().max()) if chk.any() else 0.0
    if max_boundary_err > 1e-12:
        raise AssertionError(f"segment boundary reset leaked into pool features: {max_boundary_err}")
    grid = pd.read_parquet(BASE / "membership_v4_r2.parquet")
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    d = dep.merge(grid[["code", "signal_date", "l1_bucket",
                        "member_905_official", "member_1000_official"]],
                  on=["code", "signal_date"], how="inner")

    old_pind = pd.read_parquet(BASE / "pool_industry_day_r2.parquet")
    old_pind["signal_date"] = pd.to_datetime(old_pind["signal_date"])
    pind_rows, mkt_rows = [], []
    for pool in ("905", "1000"):
        q = d[d[f"member_{pool}_official"] & d["adj_close"].notna()]
        p = q.groupby(["signal_date", "l1_bucket"]).agg(
            pind_breadth=("above_ma20", "mean"),
            pind_ret_mean=("ret_1d_adj", "mean"),
            pind_ret_disp=("ret_1d_adj", "std")).reset_index()
        p = old_pind[old_pind["pool"] == pool].drop(
            columns=["pind_breadth", "pind_ret_mean", "pind_ret_disp",
                     "pind_mom20"]).merge(
                         p, on=["signal_date", "l1_bucket"], how="left")
        p = p.sort_values(["l1_bucket", "signal_date"])
        p["pind_mom20"] = p.groupby("l1_bucket")["pind_ret_mean"].transform(
            lambda s: s.rolling(20).sum())
        pind_rows.append(p)
        m = q.groupby("signal_date").agg(
            pool_breadth=("above_ma20", "mean"),
            pool_new_high=("new_high", "mean"),
            pool_ret_disp=("ret_1d_adj", "std")).reset_index()
        m["pool"] = pool
        mkt_rows.append(m)
    pd.concat(pind_rows, ignore_index=True).to_parquet(pind_out, index=False)
    replacement = pd.concat(mkt_rows, ignore_index=True)
    oldm = pd.read_parquet(BASE / "market_day_v4_official.parquet")
    oldm["signal_date"] = pd.to_datetime(oldm["signal_date"])
    oldm = oldm.drop(columns=["pool_breadth", "pool_new_high", "pool_ret_disp"])
    oldm = oldm.merge(replacement, on=["pool", "signal_date"], how="left")
    oldm.to_parquet(mkt_out, index=False)
    audit = {
        "time_series_grouping": "code only; segment_id never resets lag/rolling windows",
        "rows": int(len(dep)),
        "unique_code_date": True,
        "cross_segment_adjacent_pairs": int(seg_boundary.sum()),
        "cross_segment_pairs_with_prices": int(chk.sum()),
        "cross_segment_return_max_abs_error": max_boundary_err,
        "industry_rows": int(sum(len(v) for v in pind_rows)),
        "market_rows": int(len(replacement)),
    }
    json.dump(audit, open(ALT / "segment_continuity_pool_audit.json", "w"),
              indent=1, ensure_ascii=False)
    log("causal pool industry/market tables written")
    return pind_out, mkt_out


def causal_ignition_tables(panel_path: Path) -> dict:
    """Rebuild limit ecology from a contemporaneous limit reference.

    The frozen V5 table used previous raw close.  That is incorrect on an
    ex-right/ex-dividend day.  Here both a limit-up close and an intraday touch
    use the same-day vendor-reported limit_ref (falling back only to the
    same-day vendor-reported preclose_off), never a later adjustment factor.
    These current-query fields are not a historical vendor-vintage archive.
    """
    cols = ["code", "signal_date", "raw_high", "raw_close", "limit_band",
            "locked_up_STRICT", "limit_ref", "limit_ref_source",
            "preclose_off"]
    dep = pd.read_parquet(panel_path, columns=cols)
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    dep = dep.sort_values(["code", "signal_date"]).reset_index(drop=True)
    allowed = dep["limit_ref_source"].isin(
        ["official", "official_daily_preclose_p21_fill"])
    ref = dep["limit_ref"].where(allowed & dep["limit_ref"].gt(0),
                                  dep["preclose_off"])
    # After the one-time Tushare supplement there must be no unknown reference;
    # a current-vintage `derived` limit_ref is never accepted.
    if ref.isna().any() or ref.le(0).any():
        raise AssertionError("contemporaneous pre-close/limit reference remains incomplete")
    limit_px = ref * (1 + dep["limit_band"].fillna(.10))
    valid = ref.gt(0) & dep["raw_close"].notna()
    lu = valid & dep["raw_close"].ge(limit_px * .998)
    touched = (ref.gt(0) & dep["raw_high"].notna()
               & dep["raw_high"].ge(limit_px * .998))
    dep["locked_seal"] = dep["locked_up_STRICT"].fillna(0).astype(bool)
    grp_break = (~lu).groupby(dep["code"]).cumsum()
    dep["lianban"] = lu.groupby([dep["code"], grp_break]).cumsum().astype(float)
    dep["first_board"] = (dep["lianban"] == 1) & lu
    dep["zhaban"] = touched & (~lu)
    dep["ever_limit_10d"] = dep.groupby("code", sort=False)[
        "locked_up_STRICT"].transform(lambda s: s.fillna(0).rolling(10, 1).max())
    stock_cols = ["code", "signal_date", "lianban", "first_board", "zhaban",
                  "ever_limit_10d", "locked_seal"]
    stock = dep[stock_cols].copy()
    stock.to_parquet(ALT / "ignition_stock_day.parquet", index=False)

    grid = pd.read_parquet(BASE / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "l1_bucket",
                                    "member_905_official",
                                    "member_1000_official"])
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    dd = stock.merge(grid, on=["code", "signal_date"], how="inner")
    rows = []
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
        rows.append(a)
    pd.concat(rows, ignore_index=True).to_parquet(
        ALT / "ignition_sector_day.parquet", index=False)

    old = pd.read_parquet(ROOT / "data/hsp_wm_v5/ignition_stock_day.parquet")
    old["signal_date"] = pd.to_datetime(old["signal_date"])
    cmp = old.merge(stock, on=["code", "signal_date"], how="inner",
                    suffixes=("_old", "_causal"))
    old_lu = cmp["lianban_old"].fillna(0).ge(1)
    new_lu = cmp["lianban_causal"].fillna(0).ge(1)
    old_touch = old_lu | cmp["zhaban_old"].fillna(False).astype(bool)
    new_touch = new_lu | cmp["zhaban_causal"].fillna(False).astype(bool)
    audit = {
        "rule": "limit_px=(same-day vendor-reported limit_ref, else same-day vendor-reported preclose_off)*(1+known limit_band); 0.998 tolerance; no previous raw-close proxy; current query is not a historical-vintage archive",
        "rows": int(len(stock)),
        "official_reference_missing_rows": int(ref.isna().sum()),
        "limit_ref_source_counts": {
            str(k): int(v) for k, v in dep["limit_ref_source"].value_counts(
                dropna=False).items()},
        "current_vintage_derived_limit_ref_rows_accepted": int(
            ((dep["limit_ref_source"] == "derived") &
             dep["limit_ref"].eq(ref)).sum()),
        "causal_limitup_close_rows": int(lu.sum()),
        "causal_intraday_touch_rows": int(touched.sum()),
        "old_vs_causal_limitup_close_changed_rows": int((old_lu != new_lu).sum()),
        "old_vs_causal_intraday_touch_changed_rows": int((old_touch != new_touch).sum()),
        "old_vs_causal_first_board_changed_rows": int((
            cmp["first_board_old"].fillna(False).astype(bool) !=
            cmp["first_board_causal"].fillna(False).astype(bool)).sum()),
        "old_vs_causal_zhaban_changed_rows": int((
            cmp["zhaban_old"].fillna(False).astype(bool) !=
            cmp["zhaban_causal"].fillna(False).astype(bool)).sum()),
    }
    json.dump(audit, open(ALT / "causal_ignition_audit.json", "w"),
              indent=1, ensure_ascii=False)
    log(f"causal limit ecology rebuilt: close changes={audit['old_vs_causal_limitup_close_changed_rows']}, touch changes={audit['old_vs_causal_intraday_touch_changed_rows']}")
    return audit


def rebuild_days_since_limit_up() -> Path:
    """Rebuild the F5 recency channel from the same pre-close event ecology."""
    stock = pd.read_parquet(ALT / "ignition_stock_day.parquet",
                            columns=["code", "signal_date", "lianban"])
    stock["signal_date"] = pd.to_datetime(stock["signal_date"])
    stock = stock.sort_values(["code", "signal_date"])
    lu = stock["lianban"].fillna(0).ge(1)
    stock["_last_lu"] = stock["signal_date"].where(lu).groupby(
        stock["code"]).ffill()
    stock["days_since_limit_up_r2"] = (
        stock["signal_date"] - stock["_last_lu"]).dt.days.clip(
            upper=90).fillna(90)
    out = ALT / "dslu_r2.parquet"
    stock[["code", "signal_date", "days_since_limit_up_r2"]].to_parquet(
        out, index=False)
    return out


def rebuild_causal_targets(path: Path):
    x = pd.read_parquet(path)
    x["signal_date"] = pd.to_datetime(x["signal_date"])
    x = x.sort_values(["code", "signal_date"])
    x["cur"] = (x["x1_rs"] + x["x4_expand"]) / 2 - x["x6_distrib"]
    anchors = sorted(x["signal_date"].unique())
    ai = {a: i for i, a in enumerate(anchors)}
    future = np.zeros(len(x)); count = np.zeros(len(x))
    key = pd.MultiIndex.from_frame(x[["signal_date", "code"]])
    curmap = x.set_index(["signal_date", "code"])["cur"]
    for k in (1, 2, 3, 4):
        target_dates = pd.Series(x["signal_date"].map(ai) + k).map(
            {i: a for i, a in enumerate(anchors)})
        kkey = pd.MultiIndex.from_arrays([target_dates, x["code"]])
        v = curmap.reindex(kkey).to_numpy()
        good = np.isfinite(v)
        future[good] += v[good]; count[good] += 1
    x["o_state"] = np.where(count > 0, future / np.maximum(count, 1), np.nan)
    x["innov"] = x["o_state"] - x["cur"]
    x.to_parquet(path, index=False)


def main():
    factor = load_module("p21factor", resolve_source(
        ROOT, "v19_dissertation/s16_p21_causal_factor_engine.py"))
    # Rebuild once after the limit_ref fields were added to the causal panel.
    # Always rebuild in this audit stage: the earlier panel may already contain
    # the new columns but still predate the supplemental pre-close cache/meta.
    panel, factor_meta = factor.build_panel(True)
    log("building complete causal-factor price feature layer")
    causal_stock_features(True)
    causal_pool_tables(True)
    ignition_audit = causal_ignition_tables(panel)
    rebuild_days_since_limit_up()
    prepare_current_matched_inputs()
    link("membership_v4_r2.parquet")
    # causal execution file is consumed both by the feature builder and engine
    dst = ALT / "execution_day_v4.parquet"
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(P21 / "execution_day_causal_preclose.parquet", dst)

    lag = load_module("p21lag", resolve_source(
        ROOT, "v19_dissertation/s15_p21_lagged_a3.py"))
    lag.EVENT_BASE = ALT
    # Avoid a mixed all-market reference (causal pool paths plus current-vintage
    # outside-pool paths): both matched arms recompute divergence in the source
    # study pool from their own factor path.
    lag.DIVERGENCE_WITHIN_POOL = True
    # Matched current-factor arm: same corrected PIT chip fill and same official
    # pre-close limit ecology as the causal arm.  Only the price-factor feature
    # path differs.  It is replayed in both current-vendor and causal ledgers.
    current_variant = "corrected_current_factor"
    lag.OUT = CURRENT_MATCHED
    lag.build_features(0, current_variant)
    for pool in ("905", "1000"):
        rebuild_causal_targets(P21 / lag.artifact_name(
            "feat", 0, pool, current_variant))

    causal_variant = "causal_factor"
    lag.OUT = ALT
    lag.build_features(0, causal_variant)
    for pool in ("905", "1000"):
        rebuild_causal_targets(P21 / lag.artifact_name(
            "feat", 0, pool, causal_variant))
    result = {
        "scope": "three-layer corporate-action audit: frozen-picks ledger; corrected-current-factor retrain; dual-study-universe causal-factor retrain. Corrected current and causal arms share PIT chip imputation, contemporaneous vendor-preclose limit ecology, model/interface and causal execution. To avoid a mixed all-market price reference, divergence_flow_minus_price_5 is recomputed within each source study pool for both arms. Current query is not a historical-vintage archive.",
        "all_A_share_factor_rebuild": False,
        "outside_dual_universe_divergence_rank_path": "not used; divergence rank is recomputed within source study pool in both matched arms",
        "directly_rebuilt_price_features": [
            "mom_5", "mom_20", "px_vs_ma20", "pos_in_20d_range",
            "pct_from_20d_high", "vol20", "vol60",
            "rs_stock_vs_mkt_20", "divergence_flow_minus_price_5"],
        "recomputed_state_families": [
            "X1,X2,X3,X4,X5,X6,X8 and X d5/d20",
            "Z1,Z1b,Z2,Z6,Z8 and sector EWMA gate",
            "M2,M7", "cur,o_state,innov"],
        "fixed_nonprice_inputs": [
            "money-flow levels/slopes", "turnover/amount",
            "LHB", "chip distribution", "membership", "official index returns"],
        "corporate_action_factor_meta": factor_meta,
        "causal_limit_ecology_audit": ignition_audit,
        "days_since_limit_up_rebuilt_from_same_ecology": True,
        "pools": {}}
    for pool in ("1000", "905"):
        # Corrected current factor, first through its native current-vendor
        # ledger and then the causal ledger (the latter is the matched feature
        # comparison used for attribution).
        lag.OUT = CURRENT_MATCHED
        current_picks, current_info = lag.fit_and_pick(
            pool, 0, current_variant)
        current_native = lag.run_engine(pool, 0, current_picks,
                                        current_variant)
        current_causal = factor.run_causal(
            pool, current_picks, panel, tag="p21_corrected_current_causal")

        lag.OUT = ALT
        picks, info = lag.fit_and_pick(pool, 0, causal_variant)
        d = pd.read_parquet(picks)
        d["arm"] = "CAUSAL_FACTOR_FEATURES"
        final_picks = P21 / f"picks_causal_factor_features_{pool}.parquet"
        d.to_parquet(final_picks, index=False)
        # The arm label changes before the final file is written, so the
        # intermediate fit_and_pick hash no longer identifies picks_file.
        # Refresh it after the deterministic relabel/write.
        info["picks_sha256"] = lag.sha(final_picks)
        perf = factor.run_causal(pool, final_picks, panel,
                                 tag="p21_causal_features")
        a = pd.read_parquet(current_picks); b = pd.read_parquet(final_picks)
        monthly_overlap = []
        for m in sorted(set(a.month) | set(b.month)):
            aa = set(a[a.month == m].code); bb = set(b[b.month == m].code)
            monthly_overlap.append({"month": str(m),
                                    "intersection": len(aa & bb),
                                    "symmetric_difference": len(aa ^ bb)})
        result["pools"][pool] = {
            "corrected_current_factor": {**current_info,
                "native_current_vendor_engine_12p5bp": current_native,
                "matched_causal_engine_12p5bp": current_causal,
                "cross_segment_holdings": factor.cross_segment_holdings(
                    pool, "p21_corrected_current_causal",
                    "ALL_FEATURES_LAG0", panel),
                "picks_file": str(current_picks)},
            "causal_factor": {**info, "matched_causal_engine_12p5bp": perf,
                "cross_segment_holdings": factor.cross_segment_holdings(
                    pool, "p21_causal_features",
                    "CAUSAL_FACTOR_FEATURES", panel),
                "picks_file": str(final_picks)},
            "matched_feature_path_comparison": {
                "comparison": "causal-factor features minus corrected-current-factor features; both use causal execution ledger",
                "monthly_pick_overlap": monthly_overlap,
                "terminal_difference": float(perf["terminal"] -
                    current_causal["terminal"]),
                "mdd_difference": float(perf["mdd_daily"] -
                    current_causal["mdd_daily"]),
                "calmar_difference": float(perf["calmar"] -
                    current_causal["calmar"]),
            }}
    out = RPT / "P21_CAUSAL_FACTOR_FEATURES.json"
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()

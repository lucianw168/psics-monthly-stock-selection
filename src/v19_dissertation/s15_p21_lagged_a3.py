#!/usr/bin/env python
"""P21: strict one/two-trading-day information-lag sensitivity for SICS/A3.

The outcome anchor and the monthly decision date remain T.  Every explanatory
input used by the learner and sector gate is rebuilt from the trading date
T-lag: stock/raw/F5 features, X/Z/M states and sector event state.  Models are
then re-fitted under the original expanding walk-forward rule and the resulting
20-name portfolios are replayed by the audited daily engine.

This is intentionally additive.  It never overwrites a frozen V5/V19 artifact.
"""
from __future__ import annotations

import os

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from _release_paths import resolve_source
from sklearn.ensemble import HistGradientBoostingRegressor as HGR

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "data/hsp_wm_v4"
V5 = ROOT / "data/hsp_wm_v5"
EVENT_BASE = V5
FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"
P21 = ROOT / "data/v19_dissertation/p21_pit"
RPT = ROOT / "reports/v19_dissertation"
PY = ROOT / ".venv_v2/bin/python"
ENGINE = resolve_source(ROOT, "v11_causal_audit/daily_engine_v11.py")
P21.mkdir(parents=True, exist_ok=True)

MINCOV = 0.5
XS8 = ["x1_rs", "x2_accum", "x3_ignite", "x4_expand", "x5_overheat",
       "x6_distrib", "x7_liquid", "x8_risk"]
RAW = ["large_net_ratio_pos10", "large_net_ratio_mean10",
       "large_net_ratio_slope5", "large_net_ratio_accel",
       "xl_net_ratio_mean10", "divergence_flow_minus_price_5",
       "rs_stock_vs_mkt_20", "pos_in_20d_range", "pct_from_20d_high",
       "mom_5", "mom_20", "vol20", "turn_z20", "amount_ratio20"]
ZS = ["z1_trend", "z1b_accel", "z2_breadth", "z3_accum", "z4_ignite",
      "z5_diffuse", "z6_crowd", "z7_hotshare", "z8_risk"]
MS = ["m1_trend", "m2_breadth", "m3_limit", "m4_vol", "m5_dd", "m6_liq",
      "m7_disp"]
F5S = ["lianban", "lianban_d5", "zhaban_5d", "zhaban_10d",
       "first_board_5d", "ever_limit_10d"]
CHIPS = ["winner", "winner_d5", "cost50_d20", "cost_width",
         "px_vs_cost50"]
F5Z = ["sec_limitup_n_pm", "sec_first_board_pm", "sec_zhaban_rate",
       "sec_max_lianban", "sec_limitup_n_pm_d5", "sec_first_board_pm_d5",
       "sec_zhaban_rate_d5", "sec_max_lianban_d5"]
H = dict(max_depth=3, max_iter=150, learning_rate=0.08)
DIVERGENCE_WITHIN_POOL = False


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def comp(parts):
    d = pd.concat([pd.Series(np.asarray(a, float)) for a in parts], axis=1)
    cov = d.notna().mean(axis=1)
    val = d.fillna(0.5).mean(axis=1)
    val[cov < MINCOV] = np.nan
    return val.to_numpy(), cov.to_numpy()


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def source_map(lag: int) -> pd.DataFrame:
    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet",
                           columns=["signal_date"])
    days = pd.DatetimeIndex(sorted(pd.to_datetime(grid["signal_date"]).unique()))
    anchors = days[60::5]
    pos = {d: i for i, d in enumerate(days)}
    rows = []
    for target in anchors:
        i = pos[target] - lag
        if i >= 0:
            rows.append({"signal_date": target, "source_date": days[i]})
    return pd.DataFrame(rows)


def build_event_tables(srcmap: pd.DataFrame):
    """Build daily rolling event/chip features, then retain source dates."""
    wanted = set(srcmap["source_date"])
    mapper = srcmap.set_index("source_date")["signal_date"]

    ign = pd.read_parquet(EVENT_BASE / "ignition_stock_day.parquet")
    ign["signal_date"] = pd.to_datetime(ign["signal_date"])
    ign = ign.sort_values(["code", "signal_date"])
    gi = ign.groupby("code", sort=False)
    ign["zhaban_5d"] = gi["zhaban"].transform(
        lambda s: s.astype(float).rolling(5, 1).sum())
    ign["zhaban_10d"] = gi["zhaban"].transform(
        lambda s: s.astype(float).rolling(10, 1).sum())
    ign["first_board_5d"] = gi["first_board"].transform(
        lambda s: s.astype(float).rolling(5, 1).sum())
    ign["lianban_d5"] = ign["lianban"] - gi["lianban"].shift(5)

    # LHB is an event table.  Explicit zero on non-event trading dates before
    # forming the trailing sums reproduces the frozen F5 semantics.
    lhb = pd.read_parquet(V5 / "lhb_stock_day.parquet")
    lhb["signal_date"] = pd.to_datetime(lhb["signal_date"])
    base = ign[["code", "signal_date"]].merge(
        lhb[["code", "signal_date", "lhb_net"]],
        on=["code", "signal_date"], how="left")
    base["lhb_net"] = base["lhb_net"].fillna(0.0)
    gb = base.groupby("code", sort=False)
    base["lhb_net_5d"] = gb["lhb_net"].transform(
        lambda s: s.rolling(5, 1).sum())
    base["lhb_net_20d"] = gb["lhb_net"].transform(
        lambda s: s.rolling(20, 1).sum())
    ign = ign[ign["signal_date"].isin(wanted)].copy()
    base = base[base["signal_date"].isin(wanted)].copy()
    ign["source_date"] = ign["signal_date"]
    base["source_date"] = base["signal_date"]
    ign["signal_date"] = ign["source_date"].map(mapper)
    base["signal_date"] = base["source_date"].map(mapper)

    cq = pd.read_parquet(V5 / "raw_tushare/cyq_perf_2019_2025.parquet")
    cq["source_date"] = pd.to_datetime(cq["trade_date"], format="%Y%m%d")
    cq["code"] = cq["ts_code"].map(
        lambda c: ("sh" if c.endswith("SH") else "sz") + c[:6])
    cq = cq.sort_values(["code", "source_date"])
    gq = cq.groupby("code", sort=False)
    cq["winner"] = cq["winner_rate"] / 100.0
    cq["winner_d5"] = cq["winner"] - gq["winner"].shift(5)
    cq["cost50_d20"] = cq["cost_50pct"] / gq["cost_50pct"].shift(20) - 1
    cq["cost_width"] = ((cq["cost_85pct"] - cq["cost_15pct"])
                         / cq["cost_50pct"].replace(0, np.nan))
    cq = cq[cq["source_date"].isin(wanted)].copy()
    cq["signal_date"] = cq["source_date"].map(mapper)

    igs = pd.read_parquet(EVENT_BASE / "ignition_sector_day.parquet")
    igs["signal_date"] = pd.to_datetime(igs["signal_date"])
    pind = pd.read_parquet(OUT / "pool_industry_day_r2.parquet",
                           columns=["pool", "signal_date", "l1_bucket",
                                    "pind_n"])
    pind["signal_date"] = pd.to_datetime(pind["signal_date"])
    igs = igs.merge(pind, on=["pool", "signal_date", "l1_bucket"],
                    how="left")
    for c in ("sec_limitup_n", "sec_first_board"):
        igs[c + "_pm"] = igs[c] / igs["pind_n"].replace(0, np.nan)
    igs = igs.sort_values(["pool", "l1_bucket", "signal_date"])
    gs = igs.groupby(["pool", "l1_bucket"], sort=False)
    for c in ("sec_limitup_n_pm", "sec_first_board_pm", "sec_zhaban_rate",
              "sec_max_lianban"):
        igs[c + "_d5"] = igs[c] - gs[c].shift(5)
    igs = igs[igs["signal_date"].isin(wanted)].copy()
    igs["source_date"] = igs["signal_date"]
    igs["signal_date"] = igs["source_date"].map(mapper)
    return ign, base, cq, igs


def artifact_name(kind: str, lag: int, pool: str | None = None,
                  variant: str = "standard", suffix: str = "parquet") -> str:
    """Return collision-free names for standard lag and lag-0 twin panels.

    The historical lag-1/2 names are retained.  Lag 0 must always carry an
    explicit variant because both the current-vintage twin and the causal-
    factor rebuild use this builder.
    """
    if lag == 0:
        stem = f"{kind}_{variant}_lag0"
    else:
        stem = f"{kind}_lag{lag}"
    if pool is not None:
        stem += f"_{pool}"
    return f"{stem}.{suffix}"


def pit_chip_fill(d: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Fill chip fields without using a future cross-section.

    Individual missing values use the same-source-date cross-sectional median.
    If an entire source date is missing, the fallback is the pooled median of
    observations from *strictly earlier* source dates.  A date with no prior
    observation remains NaN and is later mapped to the model's neutral 0.5
    after cross-sectional ranking.  Every fallback is counted for audit.
    """
    out = d.copy()
    date_col = "source_date" if "source_date" in out.columns else "signal_date"
    out[date_col] = pd.to_datetime(out[date_col])
    dates = sorted(out[date_col].dropna().unique())
    audit = {}
    for c in cols:
        original = out[c].copy()
        same_date_median = out.groupby(date_col, sort=False)[c].transform("median")
        filled = original.fillna(same_date_median)
        history_parts: list[np.ndarray] = []
        all_missing_dates = 0
        history_rows = 0
        no_history_rows = 0
        for dt in dates:
            idx = out.index[out[date_col] == dt]
            current = original.loc[idx].to_numpy(float)
            if not np.isfinite(current).any():
                all_missing_dates += 1
                if history_parts:
                    hist = np.concatenate(history_parts)
                    fallback = float(np.median(hist))
                    need = filled.loc[idx].isna()
                    filled.loc[idx[need.to_numpy()]] = fallback
                    history_rows += int(need.sum())
                else:
                    no_history_rows += int(filled.loc[idx].isna().sum())
            finite = current[np.isfinite(current)]
            if len(finite):
                history_parts.append(finite)
        out[c] = filled
        audit[c] = {
            "original_missing_rows": int(original.isna().sum()),
            "same_date_cross_section_filled_rows": int(
                (original.isna() & same_date_median.notna()).sum()),
            "all_missing_source_dates": int(all_missing_dates),
            "strict_prior_history_filled_rows": int(history_rows),
            "no_prior_history_rows_left_neutral_nan": int(no_history_rows),
            "remaining_nan_before_rank": int(out[c].isna().sum()),
        }
    return out, audit


def pit_chip_fill_against_reference(
        target: pd.DataFrame, reference_raw: pd.DataFrame,
        cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Impute target candidates from the T-lag source-pool distribution.

    A target entrant must not alter either the same-date median or the strict
    historical fallback.  ``reference_raw`` is intentionally the unfilled
    source constituent panel.  This is the chip analogue of source-CDF ranks.
    """
    out = target.copy()
    date_col = "source_date" if "source_date" in out.columns else "signal_date"
    rdate_col = ("source_date" if "source_date" in reference_raw.columns
                 else "signal_date")
    out[date_col] = pd.to_datetime(out[date_col])
    ref = reference_raw.copy()
    ref[rdate_col] = pd.to_datetime(ref[rdate_col])
    dates = sorted(out[date_col].dropna().unique())
    audit = {}
    for c in cols:
        original = out[c].copy()
        filled = original.copy()
        history: list[np.ndarray] = []
        same_rows = prior_rows = no_history_rows = all_missing_dates = 0
        for dt in dates:
            tidx = out.index[out[date_col] == dt]
            rv = ref.loc[ref[rdate_col] == dt, c].to_numpy(float)
            finite = rv[np.isfinite(rv)]
            need = filled.loc[tidx].isna()
            if len(finite):
                filled.loc[tidx[need.to_numpy()]] = float(np.median(finite))
                same_rows += int(need.sum())
            else:
                all_missing_dates += 1
                if history:
                    filled.loc[tidx[need.to_numpy()]] = float(
                        np.median(np.concatenate(history)))
                    prior_rows += int(need.sum())
                else:
                    no_history_rows += int(need.sum())
            if len(finite):
                history.append(finite)
        out[c] = filled
        audit[c] = {
            "original_target_missing_rows": int(original.isna().sum()),
            "source_pool_same_date_median_filled_rows": int(same_rows),
            "source_pool_all_missing_dates": int(all_missing_dates),
            "strict_prior_source_pool_history_filled_rows": int(prior_rows),
            "no_source_pool_history_rows_left_nan": int(no_history_rows),
            "remaining_nan_before_rank": int(filled.isna().sum()),
        }
    return out, audit


def empirical_midrank(target: pd.DataFrame, reference: pd.DataFrame,
                      column: str) -> pd.Series:
    """Percentile of target values in the same-date reference empirical CDF."""
    ans = pd.Series(np.nan, index=target.index, dtype=float)
    ref_groups = {dt: idx for dt, idx in reference.groupby(
        "signal_date", sort=False).groups.items()}
    for dt, idx in target.groupby("signal_date", sort=False).groups.items():
        ridx = ref_groups.get(dt)
        if ridx is None:
            continue
        rv = reference.loc[ridx, column].to_numpy(float)
        rv = np.sort(rv[np.isfinite(rv)])
        if not len(rv):
            continue
        xv = target.loc[idx, column].to_numpy(float)
        good = np.isfinite(xv)
        left = np.searchsorted(rv, xv[good], side="left")
        right = np.searchsorted(rv, xv[good], side="right")
        vals = np.full(len(xv), np.nan)
        vals[good] = (left + right + 1.0) / (2.0 * len(rv))
        ans.loc[idx] = vals
    return ans


def build_features(lag: int, variant: str = "standard") -> dict[str, Path]:
    srcmap = source_map(lag)
    wanted = set(srcmap["source_date"])
    mapper = srcmap.set_index("source_date")["signal_date"]
    log(f"lag{lag}: {len(srcmap)} anchors, building source-date features")

    memcols = ["signal_date", "code", "member_905_official",
               "member_1000_official", "l1_bucket", "tradable_buy",
               "has_flow", "has_industry", "has_price"]
    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet", columns=memcols)
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    srcmem = grid[grid["signal_date"].isin(wanted)].copy()
    srcmem["source_date"] = srcmem["signal_date"]
    srcmem["signal_date"] = srcmem["source_date"].map(mapper)
    targets = set(srcmap["signal_date"])
    targetmem = grid[grid["signal_date"].isin(targets)][
        ["signal_date", "code", "member_905_official",
         "member_1000_official"]].copy()

    sdcols = ["code", "signal_date", "l1_code", "large_net_ratio_pos10",
              "large_net_ratio_mean5", "large_net_ratio_mean10", "large_net_ratio_slope5",
              "large_net_ratio_accel", "large_net_ratio_stab10",
              "xl_net_ratio_mean10", "divergence_flow_minus_price_5",
              "rs_stock_vs_mkt_20", "pos_in_20d_range",
              "pct_from_20d_high", "px_vs_ma20", "mom_5", "mom_20",
              "vol20", "vol60", "turn_z20", "amount_ratio20",
              "suspension_flag", "isST", "amt20"]
    sd = pd.read_parquet(OUT / "stock_day_v4.parquet", columns=sdcols,
                         filters=[("signal_date", "in", list(wanted))])
    sd["signal_date"] = pd.to_datetime(sd["signal_date"])
    sd = sd[sd["signal_date"].isin(wanted)].copy()
    sd["source_date"] = sd["signal_date"]
    sd["signal_date"] = sd["source_date"].map(mapper)
    dslu = pd.read_parquet(OUT / "dslu_r2.parquet")
    dslu["signal_date"] = pd.to_datetime(dslu["signal_date"])
    dslu = dslu[dslu["signal_date"].isin(wanted)].copy()
    dslu["source_date"] = dslu["signal_date"]
    dslu["signal_date"] = dslu["source_date"].map(mapper)
    sd = sd.merge(dslu[["code", "signal_date", "days_since_limit_up_r2"]],
                  on=["code", "signal_date"], how="left")

    pind = pd.read_parquet(OUT / "pool_industry_day_r2.parquet")
    pind["signal_date"] = pd.to_datetime(pind["signal_date"])
    pind = pind[pind["signal_date"].isin(wanted)].copy()
    pind["source_date"] = pind["signal_date"]
    pind["signal_date"] = pind["source_date"].map(mapper)
    mko = pd.read_parquet(OUT / "market_day_v4_official.parquet")
    mko["signal_date"] = pd.to_datetime(mko["signal_date"])
    mko = mko[mko["signal_date"].isin(wanted)].copy()
    mko["source_date"] = mko["signal_date"]
    mko["signal_date"] = mko["source_date"].map(mapper)
    ign, lhbroll, cq, igs = build_event_tables(srcmap)

    paths = {}
    fill_audit = {}
    for pool in ("905", "1000"):
        # Candidate identity is frozen at target T.  Its observations and
        # classification come from source T-lag.  This prevents lag sensitivity
        # from silently becoming a source∩target constituent experiment.
        srcattrs = srcmem.drop(columns=["member_905_official",
                                        "member_1000_official"])
        mem = targetmem[targetmem[f"member_{pool}_official"]][
            ["signal_date", "code"]].merge(
                srcattrs, on=["signal_date", "code"], how="left",
                validate="one_to_one")
        # A target-date entrant can legitimately be absent from the source
        # constituent pool.  It is still a target candidate: attach the known
        # source date explicitly and retrieve its raw observation from the
        # full stock panel.  Do not reduce the experiment to source∩target.
        target_to_source = srcmap.set_index("signal_date")["source_date"]
        mem["source_date"] = mem["source_date"].fillna(
            mem["signal_date"].map(target_to_source))
        source_pool = srcmem[srcmem[f"member_{pool}_official"]].copy()
        d = mem.merge(sd.drop(columns="source_date"),
                      on=["code", "signal_date"], how="left")
        dref = source_pool.merge(sd.drop(columns="source_date"),
                                 on=["code", "signal_date"], how="left")

        # Industry and availability fields for target entrants are not in the
        # source constituent grid.  The full source-date stock observation can
        # supply its classification; the remaining audit flags are descriptive
        # only and are never used to filter the candidate before execution.
        d["l1_bucket"] = d["l1_bucket"].fillna(d["l1_code"])
        d["l1_bucket"] = d["l1_bucket"].fillna("UNKNOWN")
        dref["l1_bucket"] = dref["l1_bucket"].fillna(dref["l1_code"])
        dref["l1_bucket"] = dref["l1_bucket"].fillna("UNKNOWN")
        for c in ("tradable_buy", "has_flow", "has_industry", "has_price"):
            d[c] = d[c].fillna(False)

        if DIVERGENCE_WITHIN_POOL:
            # Corporate-action sensitivity cannot use a mixed all-A reference
            # in which pool stocks are rebuilt causally but outside stocks keep
            # current-vintage hfq paths.  Recompute both matched arms inside the
            # source study pool, and evaluate target entrants against that same
            # empirical CDF.  This is deliberately opt-in: ordinary lag0/1/2
            # retain the frozen all-market feature semantics.
            dref["divergence_flow_minus_price_5"] = (
                dref.groupby("signal_date")["large_net_ratio_mean5"].rank(pct=True)
                - dref.groupby("signal_date")["mom_5"].rank(pct=True))
            d["divergence_flow_minus_price_5"] = (
                empirical_midrank(d, dref, "large_net_ratio_mean5")
                - empirical_midrank(d, dref, "mom_5"))

        def make_x(dd, reference=None):
            """Build state ranks against the source-date constituent CDF.

            ``dd`` may be the target-date candidate set.  Ranking it within
            itself would let a membership change alter every explanatory
            percentile and would confound the information-lag experiment.
            The reference is therefore always the T-lag constituent pool.
            Mid-ranks reproduce pandas' average percentile exactly for source
            members; an out-of-reference entrant receives its empirical-CDF
            insertion mid-rank without entering the reference distribution.
            """
            ref = dd if reference is None else reference
            cache = {}

            def rank(c):
                if c in cache:
                    return cache[c]
                cache[c] = empirical_midrank(dd, ref, c)
                return cache[c]

            xx = dd[["signal_date", "source_date", "code", "l1_bucket", "amt20",
                     "suspension_flag", "isST", "tradable_buy", "has_flow",
                     "has_industry", "has_price"]].copy()
            comps = {
                "x1_rs": [rank("rs_stock_vs_mkt_20"), rank("mom_20"), rank("mom_5")],
                "x2_accum": [rank("large_net_ratio_pos10"), rank("large_net_ratio_mean10"),
                              rank("xl_net_ratio_mean10"), rank("large_net_ratio_stab10"),
                              1-rank("pos_in_20d_range"), 1-rank("vol20")],
                "x3_ignite": [rank("large_net_ratio_slope5"), rank("large_net_ratio_accel"),
                               rank("amount_ratio20"), rank("turn_z20"),
                               rank("pos_in_20d_range")],
                "x4_expand": [rank("mom_5"), rank("amount_ratio20"),
                               rank("turn_z20"), rank("px_vs_ma20")],
                "x5_overheat": [rank("pos_in_20d_range"), rank("turn_z20"),
                                 rank("vol20"), 1-rank("days_since_limit_up_r2"),
                                 rank("pct_from_20d_high")],
                "x6_distrib": [rank("pos_in_20d_range"),
                                1-rank("large_net_ratio_mean5"),
                                1-rank("divergence_flow_minus_price_5")],
                "x7_liquid": [rank("amt20"),
                               1-dd["suspension_flag"].fillna(0).astype(float)],
            }
            for k, parts in comps.items():
                xx[k], xx[f"{k}_cov"] = comp(parts)
            xx["x8_risk"], xx["x8_risk_cov"] = comp(
                [rank("vol20"), rank("vol60"),
                 1-rank("pct_from_20d_high"), xx["x6_distrib"]])
            return xx

        xref = make_x(dref)
        x = make_x(d, reference=dref)
        target_keys = set(zip(mem.signal_date, mem.code))
        source_keys = set(zip(source_pool.signal_date, source_pool.code))
        fill_audit[pool] = {
            "membership_alignment": {
                "target_member_rows": len(target_keys),
                "source_member_rows": len(source_keys),
                "target_not_source_member_rows_retained": len(target_keys-source_keys),
                "source_not_target_member_rows_excluded_from_candidates": len(source_keys-target_keys),
                "candidate_rows_missing_source_attributes": int(mem["source_date"].isna().sum()),
                "candidate_rows_missing_source_raw_features": int(
                    d["mom_5"].isna().sum()),
                "rank_reference": "all target-candidate state ranks evaluated against the T-lag source constituent empirical CDF; target entrants do not alter the CDF",
                "divergence_reference": ("source study-pool CDF for both flow and price"
                    if DIVERGENCE_WITHIN_POOL else
                    "frozen all-market divergence input"),
                "rule": "candidate identity from target T membership; individual observation from T-lag; rank CDF/Z/M/sector gate from T-lag pool",
            }}
        # For every code that belongs to both sets, target-CDF ranks must equal
        # the independently built source ranks.  This catches any accidental
        # return to target-set ranking.
        common = x.merge(xref, on=["signal_date", "code"], how="inner",
                         suffixes=("_target", "_source"))
        rank_cols = [c for c in XS8 if c != "x7_liquid"] + ["x7_liquid"]
        rank_err = 0.0
        for c in rank_cols:
            e = (common[f"{c}_target"] - common[f"{c}_source"]).abs().max()
            if pd.notna(e):
                rank_err = max(rank_err, float(e))
        if rank_err > 1e-12:
            raise AssertionError(f"target ranks are not source-CDF ranks: {rank_err}")
        fill_audit[pool]["membership_alignment"][
            "common_member_rank_max_abs_error"] = rank_err

        # Z and the sector gate remain a genuine T-lag pool aggregate.
        agg = xref.groupby(["signal_date", "l1_bucket"]).agg(
            accum=("x2_accum", "mean"),
            accum_q75=("x2_accum", lambda s: s.quantile(.75)),
            ignite=("x3_ignite", "mean"),
            ignite_q75=("x3_ignite", lambda s: s.quantile(.75)),
            hot_share=("x5_overheat", lambda s: float((s > .7).mean())),
            dis_share=("x6_distrib", lambda s: float((s > .7).mean())),
        ).reset_index()
        zp = pind[pind["pool"] == pool].drop(columns=["pool", "source_date"])
        z = agg.merge(zp, on=["signal_date", "l1_bucket"], how="left")
        z = z.sort_values(["l1_bucket", "signal_date"])
        gz = z.groupby("l1_bucket", sort=False)
        z["pind_breadth_chg"] = gz["pind_breadth"].diff()
        z["pind_flow_accel"] = gz["pind_flow_persist"].diff()
        rz = lambda c: z.groupby("signal_date")[c].rank(pct=True)
        zc = {
            "z1_trend": [rz("pind_mom20"), rz("pind_ret_mean")],
            "z1b_accel": [rz("pind_flow_accel"), rz("pind_breadth_chg")],
            "z2_breadth": [rz("pind_breadth")],
            "z3_accum": [rz("accum"), rz("accum_q75"), rz("pind_flow_persist")],
            "z4_ignite": [rz("ignite"), rz("ignite_q75"), rz("pind_limit_up")],
            "z5_diffuse": [1-rz("pind_top3_share")],
            "z6_crowd": [rz("pind_amt"), rz("pind_ret_disp")],
            "z7_hotshare": [rz("hot_share"), rz("dis_share")],
            "z8_risk": [rz("pind_ret_disp")],
        }
        for k, parts in zc.items():
            z[k], z[f"{k}_cov"] = comp(parts)

        mm = mko[mko["pool"] == pool].sort_values("signal_date").copy()
        def expq(s):
            return s.expanding(min_periods=12).apply(
                lambda a: float((a[:-1] <= a[-1]).mean())
                if len(a) > 1 else np.nan, raw=True)
        mcps = {
            "m1_trend": [expq(mm["idx_ret5"]), expq(mm["idx_ret20"]),
                          expq(mm["idx_ret60"])],
            "m2_breadth": [expq(mm["pool_breadth"]), expq(mm["pool_new_high"])],
            "m3_limit": [expq(mm["pool_limit_up"])],
            "m4_vol": [expq(mm["idx_vol20"])],
            "m5_dd": [1-expq(mm["idx_dd60"])],
            "m6_liq": [expq(mm["pool_amt"])],
            "m7_disp": [expq(mm["pool_ret_disp"])],
        }
        for k, parts in mcps.items():
            mm[k], mm[f"{k}_cov"] = comp(parts)

        # Merge every continuous/raw channel twice: once for target candidates
        # and once for the source constituent reference distribution.  Both
        # imputation and percentile conversion below use only the latter.
        rawpx = pd.read_parquet(OUT / "execution_day_v4.parquet",
                                columns=["code", "signal_date", "raw_close"])
        rawpx["signal_date"] = pd.to_datetime(rawpx["signal_date"])
        rawpx = rawpx[rawpx["signal_date"].isin(wanted)]
        rawpx["signal_date"] = rawpx["signal_date"].map(mapper)
        iz = igs[igs["pool"] == pool].drop(columns=["pool", "source_date"])

        def attach_cont(xx, raw_source):
            xx = xx.merge(raw_source[["code", "signal_date"] + RAW],
                          on=["code", "signal_date"], how="left")
            xx = xx.merge(ign[["code", "signal_date"] + F5S],
                          on=["code", "signal_date"], how="left")
            xx = xx.merge(lhbroll[["code", "signal_date", "lhb_net_5d",
                                   "lhb_net_20d"]],
                          on=["code", "signal_date"], how="left")
            xx["lhb_r5"] = slog(xx["lhb_net_5d"] /
                                 xx["amt20"].replace(0, np.nan)).fillna(0)
            xx["lhb_r20"] = slog(xx["lhb_net_20d"] /
                                  xx["amt20"].replace(0, np.nan)).fillna(0)
            for c in F5S:
                xx[c] = xx[c].fillna(0.0)
            xx = xx.merge(cq[["code", "signal_date", "winner", "winner_d5",
                              "cost50_d20", "cost_width", "cost_50pct"]],
                          on=["code", "signal_date"], how="left")
            xx = xx.merge(rawpx, on=["code", "signal_date"], how="left")
            xx["px_vs_cost50"] = xx["raw_close"] / xx["cost_50pct"] - 1
            xx["chips_missing"] = xx["winner"].isna().astype(float)
            xx = xx.merge(iz[["signal_date", "l1_bucket"] + F5Z],
                          on=["signal_date", "l1_bucket"], how="left")
            xx = xx.merge(z[["signal_date", "l1_bucket"] + ZS],
                          on=["signal_date", "l1_bucket"], how="left")
            xx = xx.merge(mm[["signal_date"] + MS],
                          on="signal_date", how="left")
            return xx

        x = attach_cont(x, d)
        xref = attach_cont(xref, dref)
        xref_raw_chips = xref.copy()
        xref, ref_chip_audit = pit_chip_fill(xref, CHIPS)
        x, chip_audit = pit_chip_fill_against_reference(
            x, xref_raw_chips, CHIPS)
        fill_audit[pool]["chip_imputation"] = {
            "target_against_source_pool": chip_audit,
            "source_pool_reference": ref_chip_audit,
        }

        x["cur"] = (x["x1_rs"] + x["x4_expand"]) / 2 - x["x6_distrib"]
        x = x.sort_values(["code", "signal_date"])
        gx = x.groupby("code", sort=False)
        for c in ("x1_rs", "x2_accum", "x3_ignite", "x4_expand", "x6_distrib"):
            x[f"{c}_d5"] = x[c] - gx[c].shift(1)
            x[f"{c}_d20"] = x[c] - gx[c].shift(4)
        cont = RAW + ["lhb_r5", "lhb_r20"] + CHIPS + F5Z + F5S
        for c in cont:
            x[c] = empirical_midrank(x, xref, c)
            xref[c] = xref.groupby("signal_date")[c].rank(pct=True)

        common_cont = x[["signal_date", "code"] + cont].merge(
            xref[["signal_date", "code"] + cont],
            on=["signal_date", "code"], how="inner",
            suffixes=("_target", "_source"))
        cont_rank_err = 0.0
        for c in cont:
            e = (common_cont[f"{c}_target"] -
                 common_cont[f"{c}_source"]).abs().max()
            if pd.notna(e):
                cont_rank_err = max(cont_rank_err, float(e))
        if cont_rank_err > 1e-12:
            raise AssertionError(
                f"continuous target ranks are not source-CDF ranks: {cont_rank_err}")
        fill_audit[pool]["membership_alignment"][
            "common_continuous_rank_max_abs_error"] = cont_rank_err

        # Original anchor outcomes stay at T.  Re-express innovation relative
        # to the lagged current state so the target remains internally coherent.
        labels = pd.read_parquet(FB / f"feat_{pool}.parquet",
                                 columns=["signal_date", "code", "o_state",
                                          "y_ex_idx", "y_e5a", "y_ret", "y_mfe"])
        labels["signal_date"] = pd.to_datetime(labels["signal_date"])
        x = x.merge(labels, on=["signal_date", "code"], how="left")
        x["innov"] = x["o_state"] - x["cur"]
        z["ewma3"] = z.groupby("l1_bucket")["z1_trend"].transform(
            lambda s: s.rolling(3, 1).mean())

        fp = P21 / artifact_name("feat", lag, pool, variant)
        zp = P21 / artifact_name("z", lag, pool, variant)
        x.to_parquet(fp, index=False)
        z.to_parquet(zp, index=False)
        paths[pool] = fp
        log(f"lag{lag} {pool}: {len(x):,} rows -> {fp.name}")
    audit_path = P21 / artifact_name("pit_fill_audit", lag, None,
                                      variant, suffix="json")
    json.dump({"lag": lag, "variant": variant,
               "rule": "same-source-date cross-sectional median; all-missing source date uses strictly prior pooled history median; no-prior-history remains NaN and is neutralised to 0.5 only at model input",
               "pools": fill_audit}, open(audit_path, "w"),
              indent=1, ensure_ascii=False)
    return paths


def core_sat(te: pd.DataFrame, score_col: str) -> list[str]:
    te = te.copy()
    te["lv_rank"] = te["x8_risk"].rank()
    core, nc = [], {}
    for _, r in te.sort_values("lv_rank").iterrows():
        if len(core) >= 14:
            break
        sec = r["l1_bucket"]
        if nc.get(sec, 0) >= 4:
            continue
        core.append(r["code"]); nc[sec] = nc.get(sec, 0) + 1
    sat, ns = [], {}
    for _, r in te[~te["code"].isin(core)].sort_values(
            score_col, ascending=False).iterrows():
        if len(sat) >= 6:
            break
        sec = r["l1_bucket"]
        if ns.get(sec, 0) >= 2:
            continue
        sat.append(r["code"]); ns[sec] = ns.get(sec, 0) + 1
    # Same transparent low-risk fallback used by the submission controls.
    fallback = []
    for cap in (2, 4, 999):
        rem = te[~te["code"].isin(core + sat + fallback)]
        for _, r in rem.sort_values("lv_rank").iterrows():
            if len(core) + len(sat) + len(fallback) >= 20:
                break
            sec = r["l1_bucket"]
            nfb = sum(te.set_index("code").loc[c, "l1_bucket"] == sec
                      for c in fallback)
            if ns.get(sec, 0) + nfb >= cap:
                continue
            fallback.append(r["code"])
        if len(core) + len(sat) + len(fallback) >= 20:
            break
    return core + sat + fallback


def fit_and_pick(pool: str, lag: int,
                 variant: str = "standard") -> tuple[Path, dict]:
    x = pd.read_parquet(P21 / artifact_name("feat", lag, pool, variant))
    z = pd.read_parquet(P21 / artifact_name("z", lag, pool, variant))
    for d in (x, z):
        d["signal_date"] = pd.to_datetime(d["signal_date"])
    meta = json.load(open(FB / f"meta_{pool}.json"))
    anchors = [pd.Timestamp(a) for a in meta["anchors"]]
    dec = [pd.Timestamp(a) for a in meta["dec"]]
    aidx = {a: i for i, a in enumerate(anchors)}
    feats = meta["F5"]

    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet",
                           columns=["signal_date", "code",
                                    f"member_{pool}_official", "tradable_buy"])
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    days = pd.DatetimeIndex(sorted(grid["signal_date"].unique()))
    dpos = {d: i for i, d in enumerate(days)}
    mem_t = grid.set_index(["signal_date", "code"])[f"member_{pool}_official"]
    trad = grid.set_index(["signal_date", "code"])["tradable_buy"]
    rows, month_counts = [], {}
    for n, T in enumerate(dec):
        trmonths = [a for a in anchors if a in aidx and aidx[a] + 4 < aidx[T]]
        tr = x[x["signal_date"].isin(trmonths) & x["innov"].notna()]
        zt = z[(z["signal_date"] == T) & (z["l1_bucket"] != "UNKNOWN")]
        top4 = zt.sort_values("ewma3", ascending=False)["l1_bucket"].head(4).tolist()
        te_all = x[x["signal_date"] == T].copy()
        # Freeze the target-date constituent universe, but do not pre-filter
        # t+1 fillability: the audited engine, exactly as in final SICS, owns
        # limit-up/suspension rejection and leaves an unfilled slot as cash.
        te_all = te_all[[bool(mem_t.get((T, c), False))
                         for c in te_all["code"]]]
        te = te_all[te_all["l1_bucket"].isin(top4)].copy()
        if len(tr) < 5000 or len(te) < 30:
            # Exact final-product cold-start semantics (s11_sics_isonull.py):
            # transparent low-risk fallback until the learner has 5k rows.
            te["score"] = -te["x8_risk"].rank()
        else:
            d2 = tr[tr["innov"].notna()]
            pred = np.zeros(len(te))
            for seed in (0, 1, 2):
                mdl = HGR(**H, random_state=seed)
                mdl.fit(d2[feats].fillna(0.5).to_numpy(float), d2["innov"])
                pred += mdl.predict(te[feats].fillna(0.5).to_numpy(float))
            te["score"] = te["cur"].to_numpy() + pred / 3
        picks = core_sat(te, "score")
        # A lagged information set can occasionally leave fewer than 20 names
        # in the four selected industries.  The portfolio contract remains 20:
        # fill transparently from the target-date pool by lowest observed risk,
        # without using t+1 fillability or any future label.
        if len(picks) < 20:
            for code in te_all[~te_all["code"].isin(picks)].sort_values(
                    ["x8_risk", "code"])["code"]:
                picks.append(code)
                if len(picks) == 20:
                    break
        if len(picks) != 20:
            raise AssertionError(f"{pool} {T.date()} cannot fill 20 names")
        month_counts[str(T.date())] = len(picks)
        for code in picks:
            rows.append({"arm": f"ALL_FEATURES_LAG{lag}",
                         "month": str(T.date()), "code": code})
        if (n + 1) % 10 == 0:
            log(f"lag{lag} {pool}: fit {n+1}/{len(dec)}")
    out = P21 / artifact_name("picks_all_features", lag, pool, variant)
    pd.DataFrame(rows).to_parquet(out, index=False)
    info = {"pool": pool, "lag_trading_days": lag,
            "variant": variant,
            "n_months": len(month_counts),
            "min_names": min(month_counts.values()) if month_counts else 0,
            "max_names": max(month_counts.values()) if month_counts else 0,
            "picks_sha256": sha(out)}
    return out, info


def run_engine(pool: str, lag: int, picks: Path,
               variant: str = "standard") -> dict:
    tag = f"p21{variant}lag{lag}" if lag == 0 else f"p21lag{lag}"
    arm = f"ALL_FEATURES_LAG{lag}"
    cmd = [str(PY), str(ENGINE), "--pool", pool, "--picksfile", str(picks),
           "--tag", tag, "--ledger_arms", arm]
    cp = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if cp.returncode:
        raise RuntimeError(cp.stdout[-3000:] + "\n" + cp.stderr[-3000:])
    report = ROOT / f"reports/v11_causal_audit/engine/engine_{tag}_{pool}.json"
    return json.load(open(report))["arms"][arm]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, choices=[0, 1, 2], required=True)
    ap.add_argument("--variant", default="standard",
                    help="Required collision-free label for lag0 (e.g. current).")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--pool", choices=["905", "1000"], default=None)
    args = ap.parse_args()
    lag = args.lag
    variant = args.variant
    if lag == 0 and variant == "standard":
        raise ValueError("lag0 requires an explicit --variant label")
    needed = [P21 / artifact_name("feat", lag, p, variant)
              for p in ("905", "1000")]
    if not all(p.exists() for p in needed):
        build_features(lag, variant)
    if args.build_only:
        return 0
    pools = [args.pool] if args.pool else ["905", "1000"]
    result = {"lag_trading_days": lag, "variant": variant,
              "availability_semantics":
              "All X/F5/Z/M and sector-gate inputs at T-lag, ranked/aggregated in the T-lag pool; original outcome anchor and decision date T; target innovation is future o_state(T) minus lagged current state; target-date membership is retained and next-open fillability is handled only by the audited engine (not pre-filtered)."}
    for pool in pools:
        picks, info = fit_and_pick(pool, lag, variant)
        info["engine_12p5bp"] = run_engine(pool, lag, picks, variant)
        result[pool] = info
    if lag == 0:
        stem = f"{variant}_lag0_result"
    else:
        stem = f"lag{lag}_result"
    out = P21 / f"{stem}{'_'+args.pool if args.pool else ''}.json"
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

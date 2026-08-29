#!/usr/bin/env python
"""Submission revision evidence pack.

This script does not search model specifications.  It isolates already-raised
methodological questions with fixed, transparent comparisons:

* zero predicted innovation (rank satellites by current state),
* 20-day momentum satellites under the same 14+6 interface,
* UNKNOWN-sector inclusion and removal of the sector gate,
* benchmark alignment to the first investable next-day open,
* block-bootstrap sensitivity at 3/6/12 months,
* full summaries of the existing 199-replicate permutation distributions,
* complete non-inferiority gate reporting for the JEPA grid, and
* execution-ledger and point-in-time membership diagnostics.

Outputs are additive and never overwrite the frozen V5 result artifacts.
"""
from __future__ import annotations

import glob
import json
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingRegressor as HGR

warnings.filterwarnings("ignore")

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
FB = ROOT / "data/hierarchical_latent_jepa_wm_v8/featbank"
OUT = ROOT / "data/v5_submission_revision"
REPORT = ROOT / "reports/v19_dissertation/P20_REVISION_AUDIT.json"
LED = ROOT / "data/v11_causal_audit/ledger"
ER = ROOT / "reports/v11_causal_audit/engine"
ENGINE = ROOT / "src/v11_causal_audit/daily_engine_v11.py"
PY = os.environ.get("PSICS_PYTHON", "python")
RAW_WEIGHTS = ROOT / "data/monthly_sector_wm_v1/raw_tushare"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cblock(a, block: int, n: int = 10_000, seed: int = 20260828):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    L = len(a)
    rng = np.random.default_rng(seed + block)
    starts = rng.integers(0, L, size=(n, int(np.ceil(L / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :])
    idx = idx.reshape(n, -1)[:, :L] % L
    means = a[idx].mean(axis=1)
    return {
        "n_draws": n,
        "block_months": block,
        "mean_pct_mo": round(float(a.mean()) * 100, 4),
        "ci95_pct_mo": [round(float(x) * 100, 4)
                         for x in np.quantile(means, [0.025, 0.975])],
    }


def core_sat(te: pd.DataFrame, score_col: str) -> list[str]:
    te = te.copy()
    te["lv_rank"] = te["x8_risk"].rank()
    core, core_n = [], {}
    for _, row in te.sort_values("lv_rank").iterrows():
        sec = row["l1_bucket"]
        if len(core) >= 14:
            break
        if core_n.get(sec, 0) >= 4:
            continue
        core.append(row["code"])
        core_n[sec] = core_n.get(sec, 0) + 1

    satellite, sat_n = [], {}
    for _, row in te[~te["code"].isin(core)].sort_values(
            score_col, ascending=False).iterrows():
        sec = row["l1_bucket"]
        if len(satellite) >= 6:
            break
        if sat_n.get(sec, 0) >= 2:
            continue
        satellite.append(row["code"])
        sat_n[sec] = sat_n.get(sec, 0) + 1

    fallback = []
    sec_map = te.set_index("code")["l1_bucket"]
    for cap in (2, 4, 999):
        remaining = te[~te["code"].isin(core + satellite + fallback)]
        for _, row in remaining.sort_values("lv_rank").iterrows():
            if len(core) + len(satellite) + len(fallback) >= 20:
                break
            sec = row["l1_bucket"]
            n_fb = sum(sec_map[c] == sec for c in fallback)
            if sat_n.get(sec, 0) + n_fb >= cap:
                continue
            fallback.append(row["code"])
        if len(core) + len(satellite) + len(fallback) >= 20:
            break
    return core + satellite + fallback


def make_revision_picks(pool: str) -> Path:
    """Build fixed comparator and sector-coverage arms.

    Model predictions are fitted once per decision month and reused by the
    UNKNOWN/no-sector sensitivities.  The two transparent satellite arms do
    not fit a learner.
    """
    meta = json.load(open(FB / f"meta_{pool}.json"))
    f5 = meta["F5"]
    anchors = [pd.Timestamp(a) for a in meta["anchors"]]
    decisions = [pd.Timestamp(d) for d in meta["dec"]]
    aidx = {a: i for i, a in enumerate(anchors)}
    x = pd.read_parquet(FB / f"feat_{pool}.parquet")
    z = pd.read_parquet(FB / f"z2_{pool}.parquet")
    frozen_picks = pd.read_parquet(
        ROOT / f"data/v5_submission/sics_real_picks_{pool}.parquet")
    frozen_scores = pd.read_parquet(
        ROOT / f"data/hsp_wm_v6/scores_dump_{pool}.parquet",
        columns=["month", "code", "sA3"])
    frozen_scores["month"] = pd.to_datetime(frozen_scores["month"])
    x["signal_date"] = pd.to_datetime(x["signal_date"])
    z["signal_date"] = pd.to_datetime(z["signal_date"])
    rows = []
    for mi, T in enumerate(decisions):
        tr_months = [a for a in anchors if aidx[a] + 4 < aidx[T]]
        tr = x[x["signal_date"].isin(tr_months) & x["innov"].notna()]
        today = x[x["signal_date"] == T].copy()
        zt = z[(z["signal_date"] == T) & (z["l1_bucket"] != "UNKNOWN")]
        top4 = list(zt.sort_values("ewma3", ascending=False)
                    ["l1_bucket"].head(4))
        gated = today[today["l1_bucket"].isin(top4)].copy()

        # Exact prediction-component controls under the same top-four-sector,
        # 14-core/6-satellite interface.
        gated["score_current"] = gated["cur"]  # predicted innovation = 0
        gated["score_momentum"] = gated["mom_20"]
        for arm, score in (("SICS_ZERO_INNOV", "score_current"),
                           ("SICS_MOM20", "score_momentum")):
            for code in core_sat(gated, score):
                rows.append({"arm": arm, "month": str(T.date()),
                             "code": code})

        # Same learned score, but change only the sector-coverage interface.
        if len(tr) >= 5000 and len(today) >= 30:
            pred = np.zeros(len(today))
            Xtr = tr[f5].fillna(0.5).to_numpy(float)
            ytr = tr["innov"].to_numpy(float)
            Xte = today[f5].fillna(0.5).to_numpy(float)
            for seed in (0, 1, 2):
                pred += HGR(max_depth=3, max_iter=150, learning_rate=0.08,
                            random_state=seed).fit(Xtr, ytr).predict(Xte)
            today["score_sics"] = today["cur"].to_numpy() + pred / 3
        else:
            today["score_sics"] = -today["x8_risk"].rank()

        # Use the frozen ordered reference portfolio for the engine twin.  The
        # stored score dump also anchors known top-four candidates; scores for
        # newly eligible UNKNOWN/out-of-gate names are produced by the same
        # fixed HGB specification above.
        fp = frozen_picks[pd.to_datetime(frozen_picks["month"]) == T]
        for code in fp["code"]:
            rows.append({"arm": "SICS_REBUILT", "month": str(T.date()),
                         "code": code})
        fs = frozen_scores[frozen_scores["month"] == T][["code", "sA3"]]
        if len(fs):
            score_map = fs.set_index("code")["sA3"]
            known = today["code"].isin(score_map.index)
            today.loc[known, "score_sics"] = today.loc[known, "code"].map(score_map)

        unknown_added = today[(today["l1_bucket"].isin(top4)) |
                              (today["l1_bucket"] == "UNKNOWN")].copy()
        for arm, frame in (("SICS_UNKNOWN_BUCKET", unknown_added),
                           ("SICS_NO_SECTOR_GATE", today)):
            for code in core_sat(frame, "score_sics"):
                rows.append({"arm": arm, "month": str(T.date()),
                             "code": code})
        if (mi + 1) % 10 == 0:
            log(f"{pool} comparator months {mi + 1}/{len(decisions)}")

    picks = pd.DataFrame(rows)
    assert picks.groupby(["arm", "month"])["code"].nunique().eq(20).all()
    path = OUT / f"revision_picks_{pool}.parquet"
    picks.to_parquet(path, index=False)
    return path


def run_revision_engine(pool: str, picks: Path) -> dict:
    tag = "v20revision"
    cmd = [str(PY), str(ENGINE), "--pool", pool, "--picksfile", str(picks),
           "--tag", tag, "--ledger_arms",
           "SICS_REBUILT,SICS_ZERO_INNOV,SICS_MOM20,SICS_UNKNOWN_BUCKET,SICS_NO_SECTOR_GATE"]
    cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if cp.returncode:
        raise RuntimeError(cp.stderr[-2000:] + "\n" + cp.stdout[-2000:])
    return json.load(open(ER / f"engine_{tag}_{pool}.json"))["arms"]


def monthly_nav(path: Path) -> pd.Series:
    d = pd.read_parquet(path)
    d["d"] = pd.to_datetime(d["d"])
    return d.set_index("d")["nav"].resample("ME").last().pct_change().dropna()


def aligned_total_return(pool: str, strategy_nav_path: Path) -> dict:
    code = {"1000": "000852", "905": "000905"}[pool]
    bench = pd.read_parquet(
        ROOT / "data/benchmark_world_model_daily_v1/benchmark_total_return_day.parquet")
    bench["date"] = pd.to_datetime(bench["date"])
    b = bench[bench["bench"] == code].set_index("date")
    px = pd.read_parquet(ROOT / f"data/wm_execution_v14/index_state_{code}.parquet")
    px["date"] = pd.to_datetime(px["date"])
    px = px.set_index("date")[["open", "close"]]
    nav = pd.read_parquet(strategy_nav_path)
    nav["d"] = pd.to_datetime(nav["d"])
    n = nav.set_index("d")["nav"]
    first, last = n.index[0], n.index[-1]
    # Official total-return data are close-only.  The intraday adjustment
    # factor is assumed constant, giving a transparent open-aligned proxy.
    tr_open0 = float(b.loc[first, "tr_close"] *
                     px.loc[first, "open"] / px.loc[first, "close"])
    idx = b["tr_close"].reindex(n.index).ffill() / tr_open0
    dd = idx / idx.cummax() - 1
    years = (last - first).days / 365.25
    terminal = float(idx.iloc[-1])
    sm = n.resample("ME").last().pct_change().dropna()
    im = idx.resample("ME").last().pct_change().dropna()
    both = pd.concat([sm.rename("strategy"), im.rename("index")], axis=1).dropna()
    active = both["strategy"] - both["index"]
    idx_vol = float(im.std(ddof=1) * np.sqrt(12))
    idx_down = im[im < 0]
    idx_sharpe = float(im.mean() * 12 / idx_vol) if idx_vol else np.nan
    idx_sortino = (float(im.mean() * 12 /
                         (idx_down.std(ddof=1) * np.sqrt(12)))
                   if len(idx_down) > 2 else np.nan)
    te = float(active.std(ddof=1) * np.sqrt(12))
    ir = float(active.mean() / active.std(ddof=1) * np.sqrt(12))
    beta_ = float(np.cov(both["strategy"], both["index"], ddof=1)[0, 1] /
                  np.var(both["index"], ddof=1))

    def annual(series: pd.Series) -> dict:
        out, previous = {}, 1.0
        for year, group in series.groupby(series.index.year):
            out[str(int(year))] = round(float(group.iloc[-1] / previous - 1) * 100, 4)
            previous = float(group.iloc[-1])
        return out

    return {
        "method": "TR_open_proxy = official TR_close * official price_open / official price_close on first investable day",
        "first_investable_open": str(first.date()),
        "last_close": str(last.date()),
        "terminal": round(terminal, 4),
        "cagr_pct": round((terminal ** (1 / years) - 1) * 100, 2),
        "mdd_pct": round(float(dd.min()) * 100, 2),
        "vol_ann_pct": round(idx_vol * 100, 2),
        "sharpe": round(idx_sharpe, 4),
        "sortino": round(idx_sortino, 4),
        "calmar": round(((terminal ** (1 / years) - 1) /
                          abs(float(dd.min()))), 4),
        "index_monthly_win_rate": round(float((im > 0).mean()), 4),
        "active_ann_pct": round(float(active.mean()) * 1200, 2),
        "te_ann_pct": round(te * 100, 2),
        "information_ratio": round(ir, 4),
        "beta": round(beta_, 4),
        "monthly_win_rate": round(float((active > 0).mean()), 4),
        "strategy_annual_pct": annual(n),
        "index_annual_pct": annual(idx),
        "monthly_returns": {str(k.date()): float(v) for k, v in
                            idx.resample("ME").last().pct_change().dropna().items()},
        "assumption": "the official total-return adjustment factor is constant within the entry day; the close-aligned official series remains a sensitivity",
    }


def null_summary(pool: str) -> dict:
    real = json.load(open(ROOT / f"data/v5_submission/sics_real_{pool}.json"))
    real = real["SICS_REAL"]
    terminal, calmar = [], []
    for path in sorted(glob.glob(str(ROOT / f"data/v5_submission/sics_batch_{pool}_*.json"))):
        for arm, vals in json.load(open(path)).items():
            if arm.startswith("N"):
                terminal.append(vals["terminal"])
                calmar.append(vals["calmar"])
    out = {"n": len(terminal), "primary_statistic": "Calmar ratio",
           "secondary_correlated_statistic": "terminal wealth",
           "real": {"terminal": real["terminal"], "calmar": real["calmar"]}}
    for name, values in (("terminal", terminal), ("calmar", calmar)):
        a = np.asarray(values, float)
        exceed = int(np.sum(a >= real[name]))
        out[name] = {
            "mean": round(float(a.mean()), 4),
            "median": round(float(np.median(a)), 4),
            "q05": round(float(np.quantile(a, .05)), 4),
            "q95": round(float(np.quantile(a, .95)), 4),
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
            "n_at_or_above_real": exceed,
            "add_one_p": round((exceed + 1) / (len(a) + 1), 4),
            "binomial_one_sided_95_upper": (1.0 if exceed == len(a) else round(float(
                beta.ppf(.95, exceed + 1, len(a) - exceed)), 4)),
        }
    out["interpretation"] = (
        "finite-resolution Monte Carlo evidence conditional on the selected specification; "
        "it does not adjust for the wider model-development history")
    return out


def expand_weights(pool: str, rows: pd.DataFrame) -> pd.DataFrame:
    code = {"1000": "000852", "905": "000905"}[pool]
    w = pd.read_csv(RAW_WEIGHTS / f"index_weight_{code}.csv",
                    dtype={"trade_date": str})
    # Normalise both merge keys to the same nanosecond dtype. Pandas can
    # preserve microsecond precision from CSV while parquet uses nanoseconds.
    w["signal_date"] = pd.to_datetime(w["trade_date"]).astype("datetime64[ns]")
    w["code"] = w["con_code"].map(
        lambda c: c.split(".")[1].lower() + c.split(".")[0])
    w = w.sort_values(["code", "signal_date"])
    rows = rows.copy()
    rows["signal_date"] = pd.to_datetime(rows["signal_date"]).astype("datetime64[ns]")
    parts = []
    for c, g in rows.sort_values(["code", "signal_date"]).groupby("code"):
        ww = w[w["code"] == c][["signal_date", "weight"]]
        if len(ww) == 0:
            q = g.copy(); q["index_weight"] = np.nan
        else:
            q = pd.merge_asof(g.sort_values("signal_date"),
                              ww.sort_values("signal_date"),
                              on="signal_date", direction="backward")
            q = q.rename(columns={"weight": "index_weight"})
        parts.append(q)
    return pd.concat(parts, ignore_index=True)


def unknown_diagnostics(pool: str) -> dict:
    meta = json.load(open(FB / f"meta_{pool}.json"))
    dec = set(pd.to_datetime(meta["dec"]))
    cols = ["signal_date", "code", "l1_bucket", "y_ret", "y_e5a",
            "amount_ratio20", "turn_z20"]
    x = pd.read_parquet(FB / f"feat_{pool}.parquet", columns=cols)
    x["signal_date"] = pd.to_datetime(x["signal_date"])
    x = x[x["signal_date"].isin(dec)].copy()
    sd = pd.read_parquet(ROOT / "data/hsp_wm_v4/stock_day_v4.parquet",
                         columns=["signal_date", "code", "amt20", "turn"])
    sd["signal_date"] = pd.to_datetime(sd["signal_date"])
    x = x.merge(sd, on=["signal_date", "code"], how="left")
    x = expand_weights(pool, x)
    x["unknown"] = x["l1_bucket"].eq("UNKNOWN")
    result = {"n_rows": int(len(x)), "unknown_share": round(float(x["unknown"].mean()), 4)}
    metrics = ["index_weight", "amt20", "turn", "y_ret", "y_e5a"]
    result["groups"] = {}
    for flag, g in x.groupby("unknown"):
        result["groups"]["UNKNOWN" if flag else "classified"] = {
            "n": int(len(g)),
            **{m: {"mean": round(float(g[m].mean()), 6),
                   "median": round(float(g[m].median()), 6),
                   "coverage": round(float(g[m].notna().mean()), 4)}
               for m in metrics}}
    # Month-level differences, reported as descriptive conditional intervals.
    result["unknown_minus_classified_by_month"] = {}
    for m in metrics:
        d = x.groupby(["signal_date", "unknown"])[m].mean().unstack()
        if True in d and False in d:
            diff = (d[True] - d[False]).dropna()
            result["unknown_minus_classified_by_month"][m] = {
                str(b): cblock(diff.to_numpy(), b) for b in (3, 6, 12)}
    return result


def constituent_timing(pool: str) -> dict:
    code = {"1000": "000852", "905": "000905"}[pool]
    meta = json.load(open(FB / f"meta_{pool}.json"))
    decisions = set(pd.to_datetime(meta["dec"]).normalize())
    w = pd.read_csv(RAW_WEIGHTS / f"index_weight_{code}.csv",
                    dtype={"trade_date": str})
    snaps = set(pd.to_datetime(w["trade_date"].unique()).normalize())
    same = sorted(decisions & snaps)
    return {
        "source_field": "Tushare index_weight.trade_date",
        "asof_rule": "snapshot composition is applied on [trade_date, next trade_date), never before the snapshot date",
        "n_decision_dates": len(decisions),
        "n_decisions_on_snapshot_date": len(same),
        "same_day_dates": [str(x.date()) for x in same],
        "caveat": "trade_date is treated as the effective observation date; a separate announcement timestamp is not available in the local archive",
    }


def execution_audit(pool: str) -> dict:
    nav_path = LED / f"nav_v18_A0_A3_{pool}.parquet"
    trade_path = LED / f"trades_v18_A0_A3_{pool}.parquet"
    nav = pd.read_parquet(nav_path)
    trades = pd.read_parquet(trade_path)
    trades["fill_date"] = pd.to_datetime(trades["fill_date"])
    dep = pd.read_parquet(ROOT / "data/hsp_wm_v4/execution_day_v4.parquet",
                          columns=["code", "signal_date", "raw_open",
                                   "hfq_factor", "suspension_flag",
                                   "locked_up_STRICT", "locked_dn_STRICT"])
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    tr = trades.merge(dep, left_on=["code", "fill_date"],
                      right_on=["code", "signal_date"], how="left")
    actual = tr[tr["side"].isin(["BUY", "SELL"])]
    adj_err = (actual["adj_px"] - actual["raw_px"] * actual["hfq_factor"]).abs()
    # Chronological T+1 check in the ledger.
    violations = []
    for code, g in trades[trades["side"].isin(["BUY", "SELL"])].sort_values(
            "fill_date").groupby("code"):
        last_buy = None
        for row in g.itertuples():
            if row.side == "BUY":
                last_buy = row.fill_date
            elif row.side == "SELL" and last_buy is not None and row.fill_date <= last_buy:
                violations.append((code, str(last_buy.date()), str(row.fill_date.date())))
    pairs = trades[trades["side"].isin(["BUY", "SELL"])].groupby(
        ["code", "fill_date"])["side"].nunique()
    return {
        "min_cash": round(float(nav["cash"].min()), 10),
        "same_code_same_day_buy_sell": int((pairs > 1).sum()),
        "t_plus_one_violations": len(violations),
        "actual_buys_at_sealed_limit_up": int(((tr["side"] == "BUY") &
                                                tr["locked_up_STRICT"].fillna(False)).sum()),
        "actual_sells_at_sealed_limit_down": int(((tr["side"] == "SELL") &
                                                   tr["locked_dn_STRICT"].fillna(False)).sum()),
        "actual_trades_on_suspended_days": int((actual["suspension_flag"].fillna(False)).sum()),
        "max_abs_adj_price_identity_error": round(float(adj_err.max()), 12),
        "n_buy_unfilled": int((trades["side"] == "BUY_UNFILLED").sum()),
        "accounting_note": (
            "fillability is tested on raw exchange opens, while shares and cash are kept in "
            "split/dividend-adjusted accounting units using adj_px = raw_open * hfq_factor; "
            "this preserves total-return continuity but is not a literal raw-share cash ledger"),
        "sell_deferral_rule": (
            "pending sales are retried at each subsequent open and cannot fill while suspended "
            "or sealed limit-down; the stored ledger records the eventual fill, not every failed attempt"),
    }


def complete_noninferiority_table() -> dict:
    p18 = json.load(open(ROOT / "reports/v18_taskaware_jepa/P18_ARMS.json"))
    out = {}
    for pool in ("1000", "905"):
        e12 = json.load(open(ER / f"engine_v18_{pool}.json"))["arms"]
        e25 = json.load(open(ER / f"engine_v18_{pool}_c250.json"))["arms"]
        base = e12["A0_A3"]
        out[pool] = {}
        for arm in ("C_D0T0", "C_D0T1", "C_D1R0", "C_D1T0", "C_D1T1", "C_D1T1s"):
            if arm not in e12 or arm not in p18[pool]:
                continue
            r = e12[arm]
            lower = p18[pool][arm]["lower95"]
            checks = {
                "active_lower95_ge_minus_0p10": lower >= -0.10,
                "terminal_ge_95pct_base": r["terminal"] >= 0.95 * base["terminal"],
                "calmar_ge_95pct_base": r["calmar"] >= 0.95 * base["calmar"],
                "mdd_within_1pp": r["mdd_daily"] >= base["mdd_daily"] - 0.01,
            }
            out[pool][arm] = {
                "active_lower95_pct_mo": lower,
                "terminal": r["terminal"],
                "terminal_ratio_to_SICS": round(r["terminal"] / base["terminal"], 4),
                "calmar": r["calmar"],
                "calmar_ratio_to_SICS": round(r["calmar"] / base["calmar"], 4),
                "mdd_pct": round(r["mdd_daily"] * 100, 2),
                "mdd_difference_pp": round((r["mdd_daily"] - base["mdd_daily"]) * 100, 2),
                "terminal_25bp": e25[arm]["terminal"],
                "checks": checks,
                "passes_all_four": all(checks.values()),
            }
    return out


def main() -> int:
    revision_results, aligned, boot, nulls, unknown, membership, execution = {}, {}, {}, {}, {}, {}, {}
    for pool in ("1000", "905"):
        picks = make_revision_picks(pool)
        revision_results[pool] = run_revision_engine(pool, picks)
        expected = {"1000": 3.4426, "905": 1.6964}[pool]
        rebuilt = revision_results[pool]["SICS_REBUILT"]["terminal"]
        if abs(rebuilt - expected) > 1e-6:
            raise AssertionError(
                f"{pool} revision twin {rebuilt} != frozen SICS {expected}")
        sics_nav = LED / f"nav_v18_A0_A3_{pool}.parquet"
        aligned[pool] = aligned_total_return(pool, sics_nav)

        sics_m = monthly_nav(sics_nav)
        idx_m = pd.Series(aligned[pool]["monthly_returns"], dtype=float)
        idx_m.index = pd.to_datetime(idx_m.index)
        transp_m = monthly_nav(LED / f"nav_v181bench_TRANSPARENT_LV20_{pool}.parquet")
        zero_m = monthly_nav(LED / f"nav_v20revision_SICS_ZERO_INNOV_{pool}.parquet")
        momentum_m = monthly_nav(LED / f"nav_v20revision_SICS_MOM20_{pool}.parquet")
        d1t0_m = monthly_nav(LED / f"nav_v18_C_D1T0_{pool}.parquet")
        d1r0_m = monthly_nav(LED / f"nav_v18_C_D1R0_{pool}.parquet")
        series = {
            "SICS_minus_open_aligned_TR_index": (sics_m - idx_m).dropna(),
            "SICS_minus_20_lowvol_transparent": (sics_m - transp_m).dropna(),
            "SICS_minus_zero_innovation_same_14plus6": (sics_m - zero_m).dropna(),
            "SICS_minus_momentum_same_14plus6": (sics_m - momentum_m).dropna(),
            "trained_D1T0_minus_matched_input_random_D1R0": (d1t0_m - d1r0_m).dropna(),
        }
        boot[pool] = {name: {str(b): cblock(a, b) for b in (3, 6, 12)}
                      for name, a in series.items()}
        nulls[pool] = null_summary(pool)
        unknown[pool] = unknown_diagnostics(pool)
        membership[pool] = constituent_timing(pool)
        execution[pool] = execution_audit(pool)
        log(f"{pool} revision evidence complete")

    out = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "fixed submission sensitivities; no model search",
        "revision_arms_12p5bp": revision_results,
        "next_open_aligned_total_return_benchmark": aligned,
        "block_bootstrap_sensitivity": boot,
        "sics_label_permutation_full_distribution": nulls,
        "unknown_sector_diagnostics": unknown,
        "constituent_snapshot_timing": membership,
        "execution_ledger_audit": execution,
        "jepa_noninferiority_complete_table": complete_noninferiority_table(),
    }
    json.dump(out, open(REPORT, "w"), indent=1, ensure_ascii=False)
    log(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

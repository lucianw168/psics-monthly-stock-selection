#!/usr/bin/env python
"""V19.1 — canonical dissertation metrics. ONE A3 NAV per pool (daily engine ledger, initial capital 1.0),
official TOTAL-RETURN index B&H aligned to the same window, transparent base, D1T0 extension (secondary).
Full risk-return set + block-bootstrap CI of monthly active vs TR index + annual returns. -> P19_FINAL_METRICS.json"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); LED = ROOT / "data/v11_causal_audit/ledger"; R = ROOT / "reports/v19_dissertation"; R.mkdir(exist_ok=True)
BEN = pd.read_parquet(ROOT / "data/benchmark_world_model_daily_v1/benchmark_total_return_day.parquet")
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def cblock(a, b=6, n=5000, seed=0):
    a = np.asarray(a, float); L = len(a); rng = np.random.default_rng(seed)
    st = rng.integers(0, L, size=(n, int(np.ceil(L / b)))); idx = (st[:, :, None] + np.arange(b)[None, None, :]).reshape(n, -1)[:, :L] % L; m = a[idx].mean(1)
    return [round(float(np.quantile(m, .025)) * 100, 3), round(float(np.quantile(m, .975)) * 100, 3)]
def nav_of(tag, arm, pool):
    n = pd.read_parquet(LED / f"nav_{tag}_{arm}_{pool}.parquet"); n["d"] = pd.to_datetime(n["d"]); s = n.set_index("d")["nav"]
    s.iloc[0] = s.iloc[0]  # ledger starts after day-1; prepend initial capital at previous day
    first = s.index[0] - pd.Timedelta(days=1)
    return pd.concat([pd.Series([1.0], index=[first]), s])
def metrics(nav, idx_m=None):
    ret = nav.pct_change().dropna(); yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    mdd = float((nav / nav.cummax() - 1).min()); term = float(nav.iloc[-1]); cagr = float(term ** (1 / yrs) - 1)
    m = nav.resample("ME").last(); m.iloc[0] = nav.iloc[0] if m.index[0] <= nav.index[0] else m.iloc[0]
    mr = m.pct_change().dropna(); vol = float(mr.std() * np.sqrt(12)); dn = mr[mr < 0]
    out = {"terminal": round(term, 4), "cagr_pct": round(cagr * 100, 2), "vol_ann_pct": round(vol * 100, 2),
           "sharpe": round(float(mr.mean() * 12 / vol), 2) if vol > 0 else None,
           "sortino": round(float(mr.mean() * 12 / (dn.std() * np.sqrt(12))), 2) if len(dn) > 2 else None,
           "mdd_pct": round(mdd * 100, 2), "calmar": round(cagr / abs(mdd), 2) if mdd < 0 else None,
           "monthly_win_rate": round(float((mr > 0).mean()), 3)}
    if idx_m is not None:
        a = (mr - idx_m).dropna(); te = float(a.std() * np.sqrt(12))
        cov = float(np.cov(mr.align(idx_m, join="inner")[0], idx_m.align(mr, join="inner")[0])[0, 1]); beta = cov / float(idx_m.var())
        out |= {"active_ann_pct": round(float(a.mean() * 12) * 100, 2), "te_ann_pct": round(te * 100, 2),
                "ir": round(float(a.mean() * 12 / te), 2) if te > 0 else None, "beta": round(beta, 2),
                "active_mo_ci_pct": cblock(a.to_numpy()), "active_monthly": {str(k.date()): round(float(v), 5) for k, v in a.items()}}
    return out
def main():
    out = {}
    for pool, icode, iname in (("1000", "000852", "CSI1000"), ("905", "000905", "CSI500")):
        A3 = nav_of("v18", "A0_A3", pool); D1 = nav_of("v18", "C_D1T0", pool); TB = nav_of("v181bench", "TRANSPARENT_LV20", pool)
        b = BEN[BEN["bench"] == icode].set_index("date")["tr_close"]; b = b.reindex(A3.index).ffill().bfill(); I = b / b.iloc[0]
        bp = pd.read_parquet(ROOT / f"data/wm_execution_v14/index_state_{icode}.parquet")[["date", "close"]].set_index("date")["close"].reindex(A3.index).ffill().bfill(); IP = bp / bp.iloc[0]
        idx_m = I.resample("ME").last().pct_change().dropna()
        # turnover & cost drag from trades ledger
        tr = pd.read_parquet(LED / f"nav_v18_A0_A3_{pool}.parquet"); tt = pd.read_parquet(LED / f"trades_v18_A0_A3_{pool}.parquet")
        nav_d = pd.read_parquet(LED / f"nav_v18_A0_A3_{pool}.parquet"); yrs = (A3.index[-1] - A3.index[0]).days / 365.25
        buys = tt[tt["side"] == "BUY"]; notional = float((buys["shares"] * buys["adj_px"]).sum())
        turn = round(notional / yrs, 2) if np.isfinite(notional) else None  # per unit initial capital
        cost_drag = round(notional * 2 * 0.00125 / yrs * 100, 2) if np.isfinite(notional) else None
        w = (1 - nav_d.set_index(pd.to_datetime(nav_d["d"]))["cash"] / nav_d.set_index(pd.to_datetime(nav_d["d"]))["nav"]).clip(0, 1)
        res = {"window": [str(A3.index[0].date()), str(A3.index[-1].date())],
               "A3": metrics(A3, idx_m), "INDEX_TR": metrics(I), "INDEX_PRICE_terminal": round(float(IP.iloc[-1]), 4),
               "TRANSPARENT": metrics(TB, idx_m), "D1T0": metrics(D1, idx_m),
               "avg_equity_share": round(float(w.mean()), 3), "turnover_ann_x": turn, "cost_drag_ann_pct": cost_drag}
        # annual returns
        for k, nav in (("A3", A3), ("INDEX_TR", I)):
            y = nav.resample("YE").last(); y = pd.concat([pd.Series([1.0], index=[nav.index[0]]), y]).pct_change().dropna()
            res[k]["annual_pct"] = {str(ix.year): round(float(v) * 100, 1) for ix, v in y.items()}
        out[pool] = res
        log(f"{pool}: A3 {res['A3']['terminal']} vs TR {res['INDEX_TR']['terminal']} | active {res['A3']['active_ann_pct']}%/yr CI(mo) {res['A3']['active_mo_ci_pct']} IR {res['A3']['ir']} beta {res['A3']['beta']} | transp {res['TRANSPARENT']['terminal']} D1T0 {res['D1T0']['terminal']}")
    json.dump(out, open(R / "P19_FINAL_METRICS.json", "w"), indent=1); log("wrote P19_FINAL_METRICS.json")
if __name__ == "__main__": main()

#!/usr/bin/env python
"""V8 daily execution engine (picks-file mode only). Semantics inherited from
the audited s5_v41_daily.py ext/E5 path, plus the V8 execution-truth rules:
  BUY at t+1 open only if open finite AND not suspended AND NOT locked_up_STRICT
  (all-day limit-up seal); unfilled -> cash, never substituted.
  SELL at open only if open finite AND not suspended AND not locked_dn_STRICT.
  TP: close-confirmed >= +10% -> sell at next fillable open.
  Costs only on actual trades; continuing positions untouched; cash >= 0;
  weights capped (no leverage). Full trade + daily ledgers + assertions.
--legacy_no_lup: disables ONLY the locked-up buy check, to prove bit-identity
with the historical engine on the same picks (validation bridge)."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "data/hsp_wm_v4"
V8D = ROOT / "data/v11_causal_audit"
V8R = ROOT / "reports/v11_causal_audit/engine"

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def perf_abs(nav):
    nav = pd.Series(nav).dropna()
    dd = nav / nav.cummax() - 1
    yrs = len(nav) / 244
    t = float(nav.iloc[-1]); cagr = t ** (1 / yrs) - 1
    mr = nav.iloc[::21].pct_change().dropna()
    return {"terminal": round(t, 4), "cagr": round(cagr, 4),
            "mdd_daily": round(float(dd.min()), 4),
            "calmar": round(cagr / abs(dd.min()), 4) if dd.min() < 0 else None,
            "sharpe_m": round(float(mr.mean() / (mr.std() or 1) * np.sqrt(12)), 3)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["905", "1000"])
    ap.add_argument("--picksfile", required=True)
    ap.add_argument("--cost", type=float, default=0.00125)
    ap.add_argument("--legacy_no_lup", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ledger_arms", default="", help="comma list of arms to ledger in full")
    ap.add_argument("--maxn", type=int, default=20, help="max holdings per month; weight = 1/maxn (default 20 = frozen contract); 0 = V14: hold all picks of the month, weight = 1/n_picks(month)")
    ap.add_argument("--no_tp", action="store_true", help="V14: disable the +10%% take-profit rule (pure monthly rebalance)")
    args = ap.parse_args()
    pool, cost = args.pool, args.cost
    stem = args.tag or Path(args.picksfile).stem
    (V8D / "ledger").mkdir(parents=True, exist_ok=True); V8R.mkdir(parents=True, exist_ok=True)
    x = pd.read_parquet(OUT / "states_x_v4_r2.parquet", columns=["pool", "signal_date"])
    x["signal_date"] = pd.to_datetime(x["signal_date"])
    anchors = sorted(x[x["pool"] == pool]["signal_date"].unique())
    s = pd.Series(anchors)
    dec = [d for d in s.groupby(s.dt.to_period("M")).max()
           if pd.Timestamp("2021-01-01") <= d <= pd.Timestamp("2025-11-30")]
    dep = pd.read_parquet(OUT / "execution_day_v4.parquet",
                          columns=["code", "signal_date", "raw_open", "adj_close",
                                   "hfq_factor", "suspension_flag",
                                   "locked_dn_STRICT", "locked_up_STRICT"])
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    days = pd.DatetimeIndex(sorted(dep["signal_date"].unique()))
    dpos = {d: i for i, d in enumerate(days)}
    piv = lambda v: dep.pivot_table(index="signal_date", columns="code", values=v).reindex(days)
    RAWOP = piv("raw_open"); FP = piv("hfq_factor").reindex(columns=RAWOP.columns)
    OP = RAWOP * FP
    CL = piv("adj_close").reindex(columns=RAWOP.columns)
    SUS = piv("suspension_flag").reindex(columns=RAWOP.columns).fillna(1).astype(bool)
    LDN = piv("locked_dn_STRICT").reindex(columns=RAWOP.columns).fillna(0).astype(bool)
    LUP = piv("locked_up_STRICT").reindex(columns=RAWOP.columns).fillna(0).astype(bool)
    codes = list(RAWOP.columns); cidx = {c: i for i, c in enumerate(codes)}
    OPv, CLv, RAWv = OP.to_numpy(), CL.to_numpy(), RAWOP.to_numpy()
    SUSv, LDNv, LUPv = SUS.to_numpy(), LDN.to_numpy(), LUP.to_numpy()
    # last-known close forward fill for marking
    CLff = CL.ffill().to_numpy()
    PK = pd.read_parquet(args.picksfile)
    ledger_arms = set(a for a in args.ledger_arms.split(",") if a)
    results, navs = {}, {}
    for arm, g0 in PK.groupby("arm"):
        picks = {m: (list(gg["code"]) if args.maxn == 0 else list(gg["code"])[:args.maxn]) for m, gg in g0.groupby("month")}
        wgt = 1.0 / args.maxn if args.maxn > 0 else None  # V14: per-month equal weight set below
        cash, posn, pend = 1.0, {}, {}
        nav_rows, trades = [], []
        for di, T in enumerate(dec):
            e_i = dpos[T] + 1
            nxt_i = dpos[dec[di + 1]] + 1 if di + 1 < len(dec) else min(dpos[T] + 21, len(days) - 1)
            tgt = [c for c in picks.get(str(T.date()), []) if c in cidx]
            if args.maxn == 0: wgt = 1.0 / max(len(tgt), 1)
            assert len(set(tgt)) == len(tgt), f"duplicate codes in picks for {arm} {T.date()} (V13.2 guard: duplicates would double-buy)"
            for c in list(posn):
                if c not in tgt:
                    pend[c] = "RESET"
            # audited legacy ordering: new-buy list fixed BEFORE pending sells
            # execute -> a TP-pending stock re-picked this month is sold and
            # NOT re-bought (slot stays cash this month)
            new_buys = [c for c in tgt if c not in posn]
            # pending sells at e open (incl RESET)
            for c in list(pend):
                j = cidx[c]
                if c in posn and np.isfinite(OPv[e_i, j]) and not SUSv[e_i, j] and not LDNv[e_i, j]:
                    pr = posn[c]["sh"] * OPv[e_i, j] * (1 - cost)
                    cash += pr
                    trades.append({"arm": arm, "code": c, "side": "SELL", "reason": pend[c],
                                   "signal_date": str(T.date()), "fill_date": str(days[e_i].date()),
                                   "raw_px": float(RAWv[e_i, j]), "adj_px": float(OPv[e_i, j]),
                                   "shares": posn[c]["sh"], "fee": posn[c]["sh"] * OPv[e_i, j] * cost,
                                   "entry_adj_px": posn[c]["entry_px"]})
                    del posn[c]; del pend[c]
            # V11 FIX: size orders with information available at the t+1 OPEN: previous close (e_i-1) marks, never the t+1 close
            w_now = cash + sum(p["sh"] * (CLff[e_i - 1, cidx[c]] if np.isfinite(CLff[e_i - 1, cidx[c]]) else p["entry_px"])
                               for c, p in posn.items())
            if args.maxn == 0:
                # V14.1 FIX (audit): true per-month equal weight — rebalance continuing holdings to 1/n_t via TRIM (sell excess) / ADD (buy shortfall)
                target = wgt * w_now
                cont = [c for c in tgt if c in posn and c not in pend]
                for c in cont:  # trims first (raise cash)
                    j = cidx[c]; mark = CLff[e_i - 1, j] if np.isfinite(CLff[e_i - 1, j]) else posn[c]["entry_px"]; cur_val = posn[c]["sh"] * mark
                    if cur_val > target * 1.001 and np.isfinite(OPv[e_i, j]) and not SUSv[e_i, j] and not LDNv[e_i, j]:
                        dsh = (cur_val - target) / mark; pr = dsh * OPv[e_i, j] * (1 - cost); cash += pr; posn[c]["sh"] -= dsh
                        trades.append({"arm": arm, "code": c, "side": "SELL", "reason": "TRIM", "signal_date": str(T.date()), "fill_date": str(days[e_i].date()), "raw_px": float(RAWv[e_i, j]), "adj_px": float(OPv[e_i, j]), "shares": dsh, "fee": dsh * OPv[e_i, j] * cost, "entry_adj_px": posn[c]["entry_px"]})
                for c in cont:  # adds
                    j = cidx[c]; mark = CLff[e_i - 1, j] if np.isfinite(CLff[e_i - 1, j]) else posn[c]["entry_px"]; cur_val = posn[c]["sh"] * mark
                    if cur_val < target * 0.999 and np.isfinite(OPv[e_i, j]) and not SUSv[e_i, j] and not ((not args.legacy_no_lup) and LUPv[e_i, j]):
                        notional = min(target - cur_val, max(0.0, cash) / (1 + cost))
                        if notional <= 0: continue
                        px0 = OPv[e_i, j]; posn[c]["sh"] += notional / px0; cash -= notional * (1 + cost)
                        trades.append({"arm": arm, "code": c, "side": "BUY", "reason": "ADD", "signal_date": str(T.date()), "fill_date": str(days[e_i].date()), "raw_px": float(RAWv[e_i, j]), "adj_px": float(px0), "shares": notional / px0, "fee": notional * cost, "entry_adj_px": posn[c]["entry_px"]})
            for c in new_buys:
                j = cidx[c]
                reason = None
                if args.maxn == 0 and max(0.0, cash) / (1 + cost) < 1e-9: reason = "CASH_EXHAUSTED"
                elif not np.isfinite(OPv[e_i, j]): reason = "NO_OPEN"
                elif SUSv[e_i, j]: reason = "SUSPENDED"
                elif (not args.legacy_no_lup) and LUPv[e_i, j]: reason = "LIMIT_UP_SEALED"
                if reason:
                    trades.append({"arm": arm, "code": c, "side": "BUY_UNFILLED", "reason": reason,
                                   "signal_date": str(T.date()), "fill_date": str(days[e_i].date()),
                                   "raw_px": float(RAWv[e_i, j]) if np.isfinite(RAWv[e_i, j]) else None,
                                   "adj_px": None, "shares": 0.0, "fee": 0.0, "entry_adj_px": None})
                    continue
                notional = min(wgt * w_now, max(0.0, cash) / (1 + cost))
                if notional <= 0:
                    continue
                px0 = OPv[e_i, j]
                posn[c] = {"sh": notional / px0, "entry_px": px0}
                cash -= notional * (1 + cost)
                trades.append({"arm": arm, "code": c, "side": "BUY", "reason": "REBALANCE",
                               "signal_date": str(T.date()), "fill_date": str(days[e_i].date()),
                               "raw_px": float(RAWv[e_i, j]), "adj_px": float(px0),
                               "shares": notional / px0, "fee": notional * cost, "entry_adj_px": float(px0)})
            assert cash >= -1e-9, "negative cash"
            span = range(e_i, nxt_i) if di + 1 < len(dec) else range(e_i, nxt_i + 1)
            for d_i in span:
                for c in list(pend):
                    j = cidx[c]
                    if c in posn and np.isfinite(OPv[d_i, j]) and not SUSv[d_i, j] and not LDNv[d_i, j]:
                        pr = posn[c]["sh"] * OPv[d_i, j] * (1 - cost); cash += pr
                        trades.append({"arm": arm, "code": c, "side": "SELL", "reason": pend[c],
                                       "signal_date": str(T.date()), "fill_date": str(days[d_i].date()),
                                       "raw_px": float(RAWv[d_i, j]), "adj_px": float(OPv[d_i, j]),
                                       "shares": posn[c]["sh"], "fee": posn[c]["sh"] * OPv[d_i, j] * cost,
                                       "entry_adj_px": posn[c]["entry_px"]})
                        del posn[c]; del pend[c]
                for c, p in posn.items():
                    if c in pend: continue
                    px = CLv[d_i, cidx[c]]
                    if (not args.no_tp) and np.isfinite(px) and px / p["entry_px"] - 1 >= 0.10:
                        pend[c] = "TP"
                v = cash
                for c, p in posn.items():
                    px = CLff[d_i, cidx[c]]
                    v += p["sh"] * (px if np.isfinite(px) else p["entry_px"])
                assert cash >= -1e-9
                nav_rows.append({"d": days[d_i], "nav": v, "cash": cash, "n_pos": len(posn)})
        navdf = pd.DataFrame(nav_rows).drop_duplicates("d").set_index("d")
        results[arm] = perf_abs(navdf["nav"])
        n_unf = sum(1 for t in trades if t["side"] == "BUY_UNFILLED")
        n_lup = sum(1 for t in trades if t.get("reason") == "LIMIT_UP_SEALED")
        results[arm].update({"n_trades": sum(1 for t in trades if t["side"] in ("BUY", "SELL")),
                             "n_buy_unfilled": n_unf, "n_limit_up_refused": n_lup})
        csuf = ("" if abs(cost - 0.00125) < 1e-12 else "_c" + str(int(round(cost * 1e4 * 10)))) + ("_notp" if args.no_tp else "")
        if arm in ledger_arms or len(PK["arm"].unique()) <= 12:
            navdf.reset_index().to_parquet(V8D / "ledger" / f"nav_{stem}_{arm}_{pool}{csuf}.parquet", index=False)
            pd.DataFrame(trades).to_parquet(V8D / "ledger" / f"trades_{stem}_{arm}_{pool}{csuf}.parquet", index=False)
        log(f"{arm}: {results[arm]['terminal']} mddD {results[arm]['mdd_daily']} unfilled {n_unf} (LUP {n_lup})")
    out = {"pool": pool, "picksfile": args.picksfile, "cost": cost,
           "legacy_no_lup": args.legacy_no_lup,
           "picks_sha256": hashlib.sha256(open(args.picksfile, "rb").read()).hexdigest(),
           "arms": results}
    json.dump(out, open(V8R / f"engine_{stem}_{pool}{'_legacy' if args.legacy_no_lup else ''}"
                        f"{'' if abs(cost-0.00125)<1e-12 else '_c'+str(int(round(cost*1e4*10)))}{'_notp' if args.no_tp else ''}.json", "w"), indent=1)
    log("engine done")
    return 0

if __name__ == "__main__":
    sys.exit(main())

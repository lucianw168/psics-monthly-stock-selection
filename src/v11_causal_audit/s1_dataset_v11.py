#!/usr/bin/env python
"""P1 — strict-PIT learning perception dataset (immutable daily panels).
Stock panel  : days x codes x F_s  (float32) + mask (uint8)
Sector panel : days x sectors x F_sec per pool; Market panel: days x F_m per pool
Membership   : days x codes pool flags, sector ids, tradable_buy
Windows (t-59..t) are sliced at training time; scalers fit on outer-train only
(done in P2/P3, NOT here). LHB and chips shifted +1 day (published after close).
No full-sample statistics are used here (raw values + masks only)."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
V4, V5 = ROOT / "data/hsp_wm_v4", ROOT / "data/hsp_wm_v5"
OUT = ROOT / "data/v11_causal_audit/panels"
OUT.mkdir(parents=True, exist_ok=True)

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def main():
    mem = pd.read_parquet(V4 / "membership_v4_r2.parquet")
    mem["signal_date"] = pd.to_datetime(mem["signal_date"])
    mem = mem[mem["member_905_official"] | mem["member_1000_official"]]
    days = pd.DatetimeIndex(sorted(mem["signal_date"].unique()))
    codes = sorted(mem["code"].unique())
    cidx = {c: i for i, c in enumerate(codes)}; didx = {d: i for i, d in enumerate(days)}
    D, C = len(days), len(codes)
    log(f"grid {D} days x {C} codes")
    def piv(df, v, fill=np.nan):
        p = df.pivot_table(index="signal_date", columns="code", values=v, aggfunc="first")
        return p.reindex(index=days, columns=codes).to_numpy(dtype=np.float32)
    # membership / sector / tradability
    sectors = sorted(mem["l1_bucket"].dropna().unique())
    sidx = {s: i for i, s in enumerate(sectors)}
    mem["sid"] = mem["l1_bucket"].map(sidx).fillna(-1).astype(int)
    M905 = piv(mem, "member_905_official") == 1
    M1000 = piv(mem, "member_1000_official") == 1
    SID = np.nan_to_num(piv(mem, "sid"), nan=-1).astype(np.int16)
    TRB = np.nan_to_num(piv(mem, "tradable_buy"), nan=0).astype(np.uint8)
    np.save(OUT / "member_905.npy", M905); np.save(OUT / "member_1000.npy", M1000)
    np.save(OUT / "sector_id.npy", SID); np.save(OUT / "tradable_buy.npy", TRB)
    # prices
    ex = pd.read_parquet(V4 / "execution_day_v4.parquet",
                         columns=["code", "signal_date", "raw_open", "raw_high", "raw_low", "raw_close",
                                  "adj_close", "amount", "turn", "suspension_flag", "amt20"])
    ex["signal_date"] = pd.to_datetime(ex["signal_date"]); ex = ex[ex["code"].isin(cidx)]
    ADJ = piv(ex, "adj_close"); HI = piv(ex, "raw_high"); LO = piv(ex, "raw_low"); RC = piv(ex, "raw_close")
    AMT = piv(ex, "amount"); TURN = piv(ex, "turn"); AMT20 = piv(ex, "amt20")
    with np.errstate(all="ignore"):
        prev = np.vstack([np.full((1, C), np.nan, np.float32), ADJ[:-1]])
        RET = ADJ / prev - 1
        prevrc = np.vstack([np.full((1, C), np.nan, np.float32), RC[:-1]])
        AMP = (HI - LO) / prevrc
        LAMT = np.log1p(AMT)
        # 60d drawdown from rolling high
        roll_hi = pd.DataFrame(ADJ).rolling(60, 1).max().to_numpy()
        DD60 = ADJ / roll_hi - 1
    # stock_day flow & technicals
    sd = pd.read_parquet(V4 / "stock_day_v4.parquet")
    sd["signal_date"] = pd.to_datetime(sd["signal_date"]); sd = sd[sd["code"].isin(cidx)]
    SDF = ["large_net_ratio_pos3", "large_net_ratio_pos5", "large_net_ratio_pos10", "large_net_ratio_mean5",
           "large_net_ratio_mean10", "large_net_ratio_slope5", "large_net_ratio_accel", "large_net_ratio_stab10",
           "xl_net_ratio_mean10", "divergence_flow_minus_price_5", "rs_stock_vs_mkt_20", "pos_in_20d_range",
           "pct_from_20d_high", "px_vs_ma20", "mom_5", "mom_20", "vol20", "vol60", "turn_z20", "amount_ratio20",
           "days_since_limit_up"]
    SDP = {f: piv(sd, f) for f in SDF}
    log("stock_day pivoted")
    # limit ecology
    ig = pd.read_parquet(V5 / "ignition_stock_day.parquet"); ig["signal_date"] = pd.to_datetime(ig["signal_date"])
    ig = ig[ig["code"].isin(cidx)]
    LIAN = piv(ig, "lianban"); FB = piv(ig, "first_board"); ZB = piv(ig, "zhaban"); LS = piv(ig, "locked_seal"); EL10 = piv(ig, "ever_limit_10d")
    def rsum(A, w): return pd.DataFrame(np.nan_to_num(A)).rolling(w, 1).sum().to_numpy(dtype=np.float32)
    ZB5, ZB20, FB5, FB20 = rsum(ZB, 5), rsum(ZB, 20), rsum(FB, 5), rsum(FB, 20)
    # LHB (shift +1 day availability)
    lhb = pd.read_parquet(V5 / "lhb_stock_day.parquet"); lhb["signal_date"] = pd.to_datetime(lhb["signal_date"])
    lhb = lhb[lhb["code"].isin(cidx)]
    LNET = np.nan_to_num(piv(lhb, "lhb_net")); LREC = np.nan_to_num(piv(lhb, "lhb_records"))
    LNET = np.vstack([np.zeros((1, C), np.float32), LNET[:-1]]); LREC = np.vstack([np.zeros((1, C), np.float32), LREC[:-1]])
    with np.errstate(all="ignore"):
        LHB_R = np.sign(LNET) * np.log1p(np.abs(LNET) / np.where(AMT20 > 0, AMT20, np.nan))
    LHB_R = np.nan_to_num(LHB_R).astype(np.float32)
    LHB20 = rsum(LREC > 0, 20)
    last = np.full(C, -10**6); DSL = np.zeros((D, C), np.float32)
    for t in range(D):
        last = np.where(LREC[t] > 0, t, last); DSL[t] = np.minimum(t - last, 60)
    # chips (shift +1 day)
    cq = pd.read_parquet(V5 / "raw_tushare/cyq_perf_2019_2025.parquet")
    cq["signal_date"] = pd.to_datetime(cq["trade_date"], format="%Y%m%d")
    cq["code"] = cq["ts_code"].map(lambda c: ("sh" if c.endswith("SH") else "sz") + c[:6])
    cq = cq[cq["code"].isin(cidx)]
    WR = piv(cq, "winner_rate") / 100.0; C50 = piv(cq, "cost_50pct"); C15 = piv(cq, "cost_15pct"); C85 = piv(cq, "cost_85pct")
    sh1 = lambda A: np.vstack([np.full((1, C), np.nan, np.float32), A[:-1]])
    WR, C50, C15, C85 = sh1(WR), sh1(C50), sh1(C15), sh1(C85)
    with np.errstate(all="ignore"):
        PXC50 = RC / C50 - 1
        CW = (C85 - C15) / C50
        WR5 = WR - np.vstack([np.full((5, C), np.nan, np.float32), WR[:-5]])
        C50D20 = C50 / np.vstack([np.full((20, C), np.nan, np.float32), C50[:-20]]) - 1
    log("chips done")
    # pool-relative & sector-relative returns, cross-sectional ranks (per pool, daily)
    fields = {}
    fields.update({"ret_1d": RET, "amp": AMP, "log_amt": LAMT, "turn": TURN, "dd60": DD60})
    fields.update(SDP)
    fields.update({"lianban": LIAN, "first_board": FB, "zhaban": ZB, "locked_seal": LS, "ever_limit_10d": EL10,
                   "zhaban_5d": ZB5, "zhaban_20d": ZB20, "first_board_5d": FB5, "first_board_20d": FB20,
                   "lhb_r": LHB_R, "lhb_rec": LREC, "lhb_20d": LHB20, "days_since_lhb": DSL,
                   "winner_rate": WR, "px_vs_cost50": PXC50, "cost_width": CW, "winner_d5": WR5, "cost50_d20": C50D20})
    # relative returns and ranks need pool context: compute per pool then merge by membership
    REL_POOL = np.full((D, C), np.nan, np.float32); REL_SEC = np.full((D, C), np.nan, np.float32)
    RK_MOM_POOL = np.full((D, C), np.nan, np.float32); RK_TURN_POOL = np.full((D, C), np.nan, np.float32)
    RK_MOM_SEC = np.full((D, C), np.nan, np.float32)
    sector_panels, market_panels = {}, {}
    SEC_F = ["q10_ret", "q25_ret", "q50_ret", "q75_ret", "q90_ret", "q50_mom20", "q90_mom20", "frac_accum", "frac_ignite",
             "frac_expand", "frac_distrib", "lu_diffusion", "zhaban_rate", "max_lianban", "crowding", "resid_corr",
             "co_drop", "leader_leadlag", "n_members", "q50_turn", "q50_vol20", "mean_flow10"]
    MKT_F = ["ret_cc", "idx_ret5", "idx_ret20", "idx_ret60", "idx_vol20", "idx_dd60", "limit_up_share", "susp_share",
             "log_amt_sum", "breadth_up", "ret_disp", "global_up_breadth", "global_limit_up_ratio", "global_ret_disp"]
    mk = pd.read_parquet(V4 / "market_day_v4_official.parquet"); mk["signal_date"] = pd.to_datetime(mk["signal_date"])
    for pool, MP in (("905", M905), ("1000", M1000)):
        mret = np.where(MP, RET, np.nan)
        pool_ew = np.nanmean(mret, axis=1, keepdims=True)
        REL_POOL = np.where(MP, RET - pool_ew, REL_POOL)
        mom = np.where(MP, SDP["mom_20"], np.nan); tur = np.where(MP, TURN, np.nan)
        rk = lambda A: (pd.DataFrame(A).rank(axis=1, pct=True).to_numpy(dtype=np.float32))
        RK_MOM_POOL = np.where(MP, rk(mom), RK_MOM_POOL); RK_TURN_POOL = np.where(MP, rk(tur), RK_TURN_POOL)
        S = len(sectors); SP = np.full((D, S, len(SEC_F)), np.nan, np.float32)
        for si, sname in enumerate(sectors):
            SM = MP & (SID == si)
            n = SM.sum(axis=1)
            if n.max() < 3: continue
            r = np.where(SM, RET, np.nan)
            sec_ew = np.nanmean(r, axis=1, keepdims=True)
            REL_SEC = np.where(SM, RET - sec_ew, REL_SEC)
            RK_MOM_SEC = np.where(SM, rk(np.where(SM, SDP["mom_20"], np.nan)), RK_MOM_SEC)
            with np.errstate(all="ignore"):
                q = np.nanpercentile(r, [10, 25, 50, 75, 90], axis=1).T
                m20 = np.where(SM, SDP["mom_20"], np.nan)
                qm = np.nanpercentile(m20, [50, 90], axis=1).T
                fl = np.where(SM, SDP["large_net_ratio_mean10"], np.nan); m5 = np.where(SM, SDP["mom_5"], np.nan)
                def mfrac(cond):                       # member-denominator fraction (NaN-aware)
                    c_ = np.where(SM & np.isfinite(cond_src), cond, False); d_ = (SM & np.isfinite(cond_src)).sum(axis=1)
                    return c_.sum(axis=1) / np.where(d_ > 0, d_, np.nan)
                cond_src = fl; frac_accum = mfrac(fl > 0)
                cond_src = np.where(SM, 1.0, np.nan); frac_ignite = mfrac((np.nan_to_num(FB) + np.nan_to_num(ZB)) > 0)
                cond_src = np.where(np.isfinite(m5) & np.isfinite(fl), 1.0, np.nan); frac_expand = mfrac((m5 > 0) & (fl > 0)); frac_distrib = mfrac((m5 > 0) & (fl < 0))
                cond_src = np.where(SM, 1.0, np.nan); lu_diff = mfrac(np.nan_to_num(LIAN) >= 1); lu = np.where(SM, np.nan_to_num(LIAN) >= 1, np.nan)
                zbr = np.nansum(np.where(SM, np.nan_to_num(ZB), 0), axis=1) / np.maximum(
                    np.nansum(np.where(SM, np.nan_to_num(ZB), 0), axis=1) + np.nansum(lu == 1, axis=1), 1)
                maxl = np.nanmax(np.where(SM, np.nan_to_num(LIAN), 0), axis=1)
                amt_s = np.nansum(np.where(SM, AMT, 0), axis=1); amt_p = np.nansum(np.where(MP, AMT, 0), axis=1)
                crowd = amt_s / np.where(amt_p > 0, amt_p, np.nan)
                rdf = pd.DataFrame(r)
                var_mean = pd.Series(sec_ew[:, 0]).rolling(20, 10).var().to_numpy()
                mean_var = rdf.rolling(20, 10).var().mean(axis=1).to_numpy()
                nn = np.maximum(n, 2)
                resid_corr = (var_mean * nn - mean_var) / np.maximum((nn - 1) * mean_var, 1e-12)
                cond_src = r; co_drop = mfrac(r < -0.03)
                amt_rank = pd.DataFrame(np.where(SM, AMT, np.nan)).rank(axis=1, ascending=False).to_numpy()
                lead = np.nanmean(np.where(amt_rank <= 5, RET, np.nan), axis=1)
                rest = np.nanmean(np.where((amt_rank > 5) & SM, RET, np.nan), axis=1)
                ll = pd.Series(lead).shift(1).rolling(20, 10).corr(pd.Series(rest)).to_numpy()
                q50_turn = np.nanmedian(np.where(SM, TURN, np.nan), axis=1)
                q50_vol = np.nanmedian(np.where(SM, SDP["vol20"], np.nan), axis=1)
                mflow = np.nanmean(fl, axis=1)
            SP[:, si, :] = np.column_stack([q, qm, frac_accum, frac_ignite, frac_expand, frac_distrib, lu_diff, zbr, maxl,
                                            crowd, resid_corr, co_drop, ll, n, q50_turn, q50_vol, mflow]).astype(np.float32)
        sector_panels[pool] = SP
        mp = mk[mk["pool"] == pool].set_index("signal_date").reindex(days)
        with np.errstate(all="ignore"):
            nm_ = np.isfinite(mret).sum(axis=1); breadth = np.where(np.isfinite(mret), mret > 0, False).sum(axis=1) / np.where(nm_ > 0, nm_, np.nan); disp = np.nanstd(mret, axis=1)
        MK = np.column_stack([mp["ret_cc"], mp["idx_ret5"], mp["idx_ret20"], mp["idx_ret60"], mp["idx_vol20"], mp["idx_dd60"],
                              mp["limit_up_share"], mp["susp_share"], np.log1p(mp["amt_sum"].to_numpy(float)), breadth, disp,
                              mp["global_mkt_up_breadth"], mp["global_mkt_limit_up_ratio"], mp["global_mkt_ret_disp"]]).astype(np.float32)
        market_panels[pool] = MK
        log(f"pool {pool}: sector/market panels done")
    fields.update({"rel_pool_1d": REL_POOL, "rel_sec_1d": REL_SEC, "rk_mom20_pool": RK_MOM_POOL,
                   "rk_turn_pool": RK_TURN_POOL, "rk_mom20_sec": RK_MOM_SEC})
    F = list(fields.keys())
    X = np.stack([fields[f] for f in F], axis=-1).astype(np.float32)
    MASK = np.isfinite(X).astype(np.uint8)
    np.save(OUT / "stock_X.npy", X); np.save(OUT / "stock_mask.npy", MASK)
    for pool in ("905", "1000"):
        np.save(OUT / f"sector_{pool}.npy", sector_panels[pool]); np.save(OUT / f"market_{pool}.npy", market_panels[pool])
    avail = {f: "t_close" for f in F}
    for f in ("lhb_r", "lhb_rec", "lhb_20d", "days_since_lhb", "winner_rate", "px_vs_cost50", "cost_width", "winner_d5", "cost50_d20"):
        avail[f] = "t-1_close (published after close; shifted +1 day)"
    meta = {"days": [str(d.date()) for d in days], "codes": codes, "sectors": sectors, "stock_fields": F,
            "sector_fields": SEC_F, "market_fields": MKT_F, "availability_time": avail,
            "shapes": {"stock_X": list(X.shape), "sector_905": list(sector_panels["905"].shape),
                       "market_905": list(market_panels["905"].shape)},
            "notes": ["raw values + masks only; scalers/winsorizers fit on outer-train windows in P2/P3",
                      "no full-sample statistics", "sector stats computed on official daily membership",
                      "global_* market fields are extra context only"]}
    json.dump(meta, open(OUT / "meta.json", "w"))
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*"))}
    json.dump(sha, open(OUT / "SHA256SUMS.json", "w"), indent=1)
    json.dump({"rows_days": D, "codes": C, "n_stock_fields": len(F), "date_range": [meta["days"][0], meta["days"][-1]],
               "nan_share_stock": float(1 - MASK.mean())}, open(ROOT / "reports/v11_causal_audit/p1_meta.json", "w"))
    log(f"dataset sealed: X {X.shape}, nan share {1-MASK.mean():.3f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())

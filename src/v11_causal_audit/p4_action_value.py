#!/usr/bin/env python
"""P4 — action-value dataset. For each decision month: P = 14 core + A3 top-6;
candidates = A3 ranks 7..12. For every feasible swap j->i (sector cap <=2),
dU = U(P-j+i) - U(P) with U = monthly log return - 0.5*intra-month MDD
- 0.5*CVaR10(daily) - turnover cost (lambda=gamma=0.5 frozen a priori).
Daily portfolio paths from adj close with E5 TP logic (close-confirm +10% ->
exit next open -> cash), EW 1/20, entry at t+1 open. Features: candidate/out
state (F5, latent, semantic heads), core aggregate latent, sector overlap,
60d corr with core basket, co-drop history, turnover cost."""
import glob, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); V11 = ROOT / "data/v11_causal_audit"; V8D = ROOT / "data/hierarchical_latent_jepa_wm_v8"; FB = V8D / "featbank"; OUT = ROOT / "data/hsp_wm_v4"
COST = 0.00125; LAM, GAM = 0.5, 0.5
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def main():
    dep = pd.read_parquet(OUT / "execution_day_v4.parquet", columns=["code", "signal_date", "raw_open", "adj_close", "hfq_factor", "suspension_flag", "locked_up_STRICT"]); dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    days = pd.DatetimeIndex(sorted(dep["signal_date"].unique())); dpos = {d: i for i, d in enumerate(days)}
    OP = (dep.pivot_table(index="signal_date", columns="code", values="raw_open").reindex(days) * dep.pivot_table(index="signal_date", columns="code", values="hfq_factor").reindex(days))
    CL = dep.pivot_table(index="signal_date", columns="code", values="adj_close").reindex(days).reindex(columns=OP.columns).ffill(); SUS = dep.pivot_table(index="signal_date", columns="code", values="suspension_flag").reindex(days).reindex(columns=OP.columns).fillna(1).astype(bool)
    LUP = dep.pivot_table(index="signal_date", columns="code", values="locked_up_STRICT").reindex(days).reindex(columns=OP.columns).fillna(0).astype(bool)
    RET = CL.pct_change()
    for pool in ("1000", "905"):
        cand = pd.read_parquet(V8D / f"a3_clean_candidates_{pool}.parquet"); cand["is_core"] = cand["is_core"].astype(bool); picks0 = pd.read_parquet(V8D / f"a3_clean_picks_{pool}.parquet")
        months = sorted(picks0["month"].unique()); core = {m: list(g["code"])[:14] for m, g in picks0.groupby("month")}
        fs = sorted(glob.glob(str(V11 / "preds" / f"pred_R3_{pool}_*_s*.parquet"))); Z = None
        if fs:
            P = pd.concat([pd.read_parquet(f) for f in fs]); P["month"] = pd.to_datetime(P["signal_date"]).dt.date.astype(str); Z = P.groupby(["month", "code"])[[f"z{j}" for j in range(32)] + ["r_hat"] + [c for c in P.columns if c.startswith("sem_")]].mean()
        feat = pd.read_parquet(FB / f"feat_{pool}.parquet"); feat["month"] = pd.to_datetime(feat["signal_date"]).dt.date.astype(str); F5 = json.load(open(FB / f"meta_{pool}.json"))["F5"]; Fi = feat.set_index(["month", "code"])[F5]
        rows = []
        def path(code, e_i, n_i):
            """daily return vector of a 1/20 sleeve in stock `code` from entry e_i to n_i (exclusive), E5 TP logic; NaN if unfillable."""
            if code not in OP.columns: return None
            op = OP[code].to_numpy(); cl = CL[code].to_numpy(); sus = SUS[code].to_numpy(); lup = LUP[code].to_numpy()
            if not np.isfinite(op[e_i]) or sus[e_i] or lup[e_i]: return np.zeros(n_i - e_i)         # unfilled -> cash (0 return)
            entry = op[e_i]; r = np.zeros(n_i - e_i); px_prev = entry; exited = False; pend = False
            for k, d in enumerate(range(e_i, n_i)):
                if exited: break
                if pend and np.isfinite(op[d]) and not sus[d]:
                    r[k] = op[d] * (1 - COST) / px_prev - 1; exited = True; continue
                c = cl[d]
                if not np.isfinite(c): r[k] = 0.0; continue
                r[k] = c / px_prev - 1 if k > 0 else c * 1.0 / (entry * (1 + COST)) - 1; px_prev = c
                if c / entry - 1 >= 0.10: pend = True
            return r
        def U(mat):                                     # mat: days x 20 (sleeve returns); EW portfolio
            pr = mat.mean(1); nav = np.cumprod(1 + pr); mdd = float((nav / np.maximum.accumulate(nav) - 1).min()); cvar = float(-np.sort(pr)[:max(1, len(pr) // 10)].mean())
            return float(np.log(nav[-1])) - LAM * (-mdd) - GAM * cvar
        for mi, m in enumerate(months):
            T = pd.Timestamp(m); e_i = dpos[T] + 1; n_i = dpos[pd.Timestamp(months[mi + 1])] + 1 if mi + 1 < len(months) else min(dpos[T] + 21, len(days) - 1)
            c = cand[(cand["month"] == m) & (~cand["is_core"])].sort_values("sA3", ascending=False)
            t12, cnt = [], {}
            for _, r in c.iterrows():
                if len(t12) >= 12: break
                if cnt.get(r["l1_bucket"], 0) >= 4: continue
                t12.append(r["code"]); cnt[r["l1_bucket"]] = cnt.get(r["l1_bucket"], 0) + 1
            if len(t12) < 8: continue
            sec = dict(zip(c["code"], c["l1_bucket"])); held, cnt = [], {}
            for code in t12:
                if len(held) >= 6: break
                if cnt.get(sec[code], 0) >= 2: continue
                held.append(code); cnt[sec[code]] = cnt.get(sec[code], 0) + 1
            cands = [x for x in t12 if x not in held]; base_codes = core[m] + held
            paths = {code: path(code, e_i, n_i) for code in set(base_codes + cands)}
            if any(paths[x] is None for x in base_codes): continue
            M0 = np.column_stack([paths[x] for x in base_codes]); U0 = U(M0)
            core_ret_d = RET.loc[days[e_i - 60]:days[e_i - 1], [x for x in core[m] if x in RET.columns]].mean(1)
            for j in held:
                for i in cands:
                    if paths[i] is None: continue
                    cj = {s: n for s, n in cnt.items()}; cj[sec[j]] -= 1
                    if cj.get(sec[i], 0) >= 2: continue
                    M1 = M0.copy(); M1[:, base_codes.index(j)] = paths[i]; dU = U(M1) - U0 - 2 * COST / 20
                    ri = RET.loc[days[e_i - 60]:days[e_i - 1], i] if i in RET.columns else None
                    corr_core = float(ri.corr(core_ret_d)) if ri is not None else np.nan; codrop_hist = float(((ri < -0.03) & (core_ret_d < -0.01)).mean()) if ri is not None else np.nan
                    row = {"month": m, "pool": pool, "out": j, "cand_in": i, "dU": dU, "sector_overlap_in": int(cnt.get(sec[i], 0)), "corr_core_60d": corr_core, "codrop_hist_60d": codrop_hist,
                           "a3rank_in": t12.index(i) + 1, "a3rank_out": t12.index(j) + 1}
                    for tag, code in (("in", i), ("out", j)):
                        f = Fi.loc[(m, code)] if (m, code) in Fi.index else None
                        if f is not None:
                            for k in F5: row[f"{tag}_{k}"] = float(f[k])
                        if Z is not None and (m, code) in Z.index:
                            z = Z.loc[(m, code)]
                            for k in Z.columns: row[f"{tag}_{k}"] = float(z[k])
                    if Z is not None:
                        zc = Z.reindex([(m, x) for x in core[m]]).dropna(); 
                        if len(zc): 
                            for k in [f"z{j_}" for j_ in range(32)]: row[f"core_{k}"] = float(zc[k].mean())
                    rows.append(row)
            if mi % 12 == 0: log(f"{pool} {m} rows {len(rows)}")
        df = pd.DataFrame(rows); df.to_parquet(V11 / f"p4_action_value_{pool}.parquet", index=False)
        log(f"{pool}: {len(df)} swaps, dU mean {df['dU'].mean():.4f} sd {df['dU'].std():.4f}, share dU>0 {(df['dU']>0).mean():.3f}")
if __name__ == "__main__":
    sys.exit(main())

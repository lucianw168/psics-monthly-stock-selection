#!/usr/bin/env python
"""P2/P3 — JEPA pretraining, one (pool, test_year, seed) per call. Walk-forward:
train anchors t with t+20 < test_start - 20 (purge+embargo, asserted); inner
validation = last 10% of train anchors (time-ordered). Scalers fit on train
cells only. Target encoder = EMA(0.996), stop-grad targets, 4 non-overlapping
horizons predicted from z_world in ONE pass each (no recursion). Losses frozen:
0.6/0.25/0.15 pred + 0.10 var + 0.01 cov + 0.10 hier. AdamW 1e-3/1e-4,
bs 512, <=50 epochs, patience 5. Writes weights + inference latents for the
test year (context, predicted, and realized-future latents for EVALUATION)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
from jepa_model import HierEncoder, Predictor, variance_loss, covariance_loss

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
PAN = ROOT / "data/hierarchical_latent_jepa_wm_v8/panels"
MOD = ROOT / "data/hierarchical_latent_jepa_wm_v8/models"
LAT = ROOT / "data/hierarchical_latent_jepa_wm_v8/latents"
for p in (MOD, LAT): p.mkdir(parents=True, exist_ok=True)
W = 60; HS = [5, 10, 15, 20]; EMB = 20

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

class Data:
    def __init__(self, pool, test_year, shift_targets=0):
        meta = json.load(open(PAN / "meta.json"))
        self.days = pd.DatetimeIndex(meta["days"]); self.codes = meta["codes"]
        self.X = np.load(PAN / "stock_X.npy", mmap_mode="r")
        self.MK = np.load(PAN / "stock_mask.npy", mmap_mode="r")
        self.MP = np.load(PAN / f"member_{pool}.npy"); self.SID = np.load(PAN / "sector_id.npy")
        self.SP = np.load(PAN / f"sector_{pool}.npy"); self.MKT = np.load(PAN / f"market_{pool}.npy")
        self.F = self.X.shape[2]; self.Fs = self.SP.shape[2]; self.Fm = self.MKT.shape[1]
        x = pd.read_parquet(ROOT / "data/hsp_wm_v4/states_x_v4_r2.parquet", columns=["pool", "signal_date"])
        anc = sorted(pd.to_datetime(x[x["pool"] == pool]["signal_date"].unique()))
        didx = {d: i for i, d in enumerate(self.days)}
        self.anchors = np.array([didx[a] for a in anc if a in didx and didx[a] >= W - 1])
        self.test_start = int(np.searchsorted(self.days, pd.Timestamp(f"{test_year}-01-01")))
        self.test_end = int(np.searchsorted(self.days, pd.Timestamp(f"{test_year}-12-31"), side="right")) - 1
        self.train_anchors = self.anchors[self.anchors + max(HS) < self.test_start - EMB]
        self.test_anchors = self.anchors[(self.anchors >= self.test_start) & (self.anchors <= self.test_end)]
        assert len(self.train_anchors) and (self.train_anchors.max() + max(HS)) < self.test_start - EMB, "embargo violated"
        self.train_end = int(self.train_anchors.max() + max(HS))     # last day any train target touches
        self.shift = shift_targets
        # samples
        def samples(anchs):
            T, C = [], []
            for t in anchs:
                m = self.MP[t] & (self.SID[t] >= 0)
                ok = self.MK[t - W + 1:t + 1, :, 0].sum(0) >= 40
                cs = np.where(m & ok)[0]
                T.append(np.full(len(cs), t)); C.append(cs)
            return np.concatenate(T), np.concatenate(C)
        self.trT, self.trC = samples(self.train_anchors)
        self.teT, self.teC = samples(self.test_anchors)
        # scalers on train cells only
        rng = np.random.default_rng(0)
        sel = rng.choice(len(self.trT), min(len(self.trT), 60000), replace=False)
        cells = np.asarray(self.X[self.trT[sel][:, None] - np.arange(0, W, 6)[None, :], self.trC[sel][:, None], :]).reshape(-1, self.F)
        self.q01 = np.nanpercentile(cells, 1, 0); self.q99 = np.nanpercentile(cells, 99, 0)
        self.med = np.nanmedian(cells, 0)
        self.iqr = np.maximum.reduce([np.nanpercentile(cells, 75, 0) - np.nanpercentile(cells, 25, 0), (self.q99 - self.q01) / 4, np.full(self.F, 1e-3)])
        sp = self.SP[:self.train_end + 1].reshape(-1, self.Fs)
        self.sq01 = np.nanpercentile(sp, 1, 0); self.sq99 = np.nanpercentile(sp, 99, 0)
        self.smed = np.nanmedian(sp, 0)
        self.siqr = np.maximum.reduce([np.nanpercentile(sp, 75, 0) - np.nanpercentile(sp, 25, 0), (self.sq99 - self.sq01) / 4, np.full(self.Fs, 1e-3)])
        mk = self.MKT[:self.train_end + 1]
        self.mq01 = np.nanpercentile(mk, 1, 0); self.mq99 = np.nanpercentile(mk, 99, 0)
        self.mmed = np.nanmedian(mk, 0)
        self.miqr = np.maximum.reduce([np.nanpercentile(mk, 75, 0) - np.nanpercentile(mk, 25, 0), (self.mq99 - self.mq01) / 4, np.full(self.Fm, 1e-3)])
        self.ar = np.arange(-W + 1, 1)
    def scaler_state(self):
        return {k: getattr(self, k).tolist() for k in ("q01", "q99", "med", "iqr", "smed", "siqr", "sq01", "sq99", "mmed", "miqr", "mq01", "mq99")}
    def batch(self, T, C, offset=0):
        """context windows ending at T+offset (offset=0 ctx, offset=h target)."""
        tt = T + offset
        if self.shift and offset:                 # time-block circular shift of TARGETS (diagnostic null)
            lo, hi = self.train_anchors.min(), self.train_end
            tt = lo + (tt - lo + self.shift) % (hi - lo + 1)
        win = tt[:, None] + self.ar[None, :]
        xs = np.asarray(self.X[win, C[:, None], :], dtype=np.float32)
        ms = np.asarray(self.MK[win, C[:, None], :], dtype=np.float32)
        xs = np.clip(xs, np.nan_to_num(self.q01, nan=-1e9), np.nan_to_num(self.q99, nan=1e9)); xs = (xs - np.nan_to_num(self.med)) / np.nan_to_num(self.iqr, nan=1.0); xs = np.clip(np.nan_to_num(xs), -10, 10)
        sid = self.SID[T, C]
        xsec = np.asarray(self.SP[win, sid[:, None], :], dtype=np.float32)
        xsec = np.clip(np.nan_to_num((np.clip(xsec, np.nan_to_num(self.sq01, nan=-1e9), np.nan_to_num(self.sq99, nan=1e9)) - np.nan_to_num(self.smed)) / np.nan_to_num(self.siqr, nan=1.0)), -10, 10)
        msec = np.isfinite(np.asarray(self.SP[win, sid[:, None], :])).astype(np.float32)
        xm = np.asarray(self.MKT[win], dtype=np.float32)
        mm = np.isfinite(xm).astype(np.float32)
        xm = np.clip(np.nan_to_num((np.clip(xm, np.nan_to_num(self.mq01, nan=-1e9), np.nan_to_num(self.mq99, nan=1e9)) - np.nan_to_num(self.mmed)) / np.nan_to_num(self.miqr, nan=1.0)), -10, 10)
        return (np.concatenate([xs, ms], -1).astype(np.float32), np.concatenate([xsec, msec], -1).astype(np.float32),
                np.concatenate([xm, mm], -1).astype(np.float32), sid, tt)

def mask_block(x, rng, frac=0.30):
    B, T, F2 = x.shape; F = F2 // 2
    tl, fl = int(T * frac), int(F * frac)
    t0 = rng.integers(0, T - tl + 1, B); f0 = rng.integers(0, F - fl + 1, B)
    x = x.copy()
    for i in range(B):
        x[i, t0[i]:t0[i] + tl, f0[i]:f0[i] + fl] = 0.0
        x[i, t0[i]:t0[i] + tl, F + f0[i]:F + f0[i] + fl] = 0.0
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--shift", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    D = Data(args.pool, args.year, shift_targets=args.shift)
    tag = f"{args.pool}_{args.year}_s{args.seed}" + (f"_shift{args.shift}" if args.shift else "")
    log(f"{tag}: train samples {len(D.trT):,} ({len(D.train_anchors)} anchors, target end day {D.train_end}), "
        f"test anchors {len(D.test_anchors)}, test start {D.test_start}, embargo gap {D.test_start - D.train_end} days")
    enc = HierEncoder(2 * D.F, 2 * D.Fs, 2 * D.Fm).to(dev); pred = Predictor().to(dev)
    tgt = HierEncoder(2 * D.F, 2 * D.Fs, 2 * D.Fm).to(dev); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    hier_A = torch.nn.Linear(32, 16).to(dev); hier_B = torch.nn.Linear(16, 8).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(hier_A.parameters()) + list(hier_B.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    n = len(D.trT); order = np.argsort(D.trT, kind="stable")
    cut = int(n * 0.9); tr_idx, va_idx = order[:cut], order[cut:]
    if args.smoke: tr_idx, va_idx = tr_idx[:4096], va_idx[:1024]
    BS = 512
    # member pooling table (EMA encoder, no grad): (t, sid) -> mean z_stock
    def build_pool_table(enc_, T, C):
        tab, cnt = {}, {}
        with torch.no_grad():
            for i in range(0, len(T), 2048):
                xs, _, _, sid, _ = D.batch(T[i:i + 2048], C[i:i + 2048])
                z = enc_.encode_stock(torch.tensor(xs, device=dev)).cpu().numpy()
                for k in range(len(z)):
                    key = (int(T[i + k]), int(sid[k])); tab[key] = tab.get(key, 0) + z[k]; cnt[key] = cnt.get(key, 0) + 1
        return {k: v / cnt[k] for k, v in tab.items()}
    def pool_lookup(tab, T, sid):
        return np.stack([tab.get((int(t), int(s)), np.zeros(32, np.float32)) for t, s in zip(T, sid)]).astype(np.float32)
    def sector_mean_lookup(tab, T):
        out = []
        for t in T:
            zs = [v for (tt, s), v in tab.items() if tt == int(t)]
            out.append(np.mean(zs, 0) if zs else np.zeros(32, np.float32))
        return np.stack(out).astype(np.float32)
    def forward_loss(idx, train=True):
        T, C = D.trT[idx], D.trC[idx]
        xs, xsec, xm, sid, _ = D.batch(T, C)
        if train: xs = mask_block(xs, rng)
        mp = pool_lookup(ptab, T, sid)
        zs, zsec, zm, zw = enc(torch.tensor(xs, device=dev), torch.tensor(xsec, device=dev), torch.tensor(xm, device=dev), torch.tensor(mp, device=dev))
        Ls = Lsec = Lm = 0.0; Vs = Vsec = Vm = 0.0
        for hi, h in enumerate(HS):
            xs_t, xsec_t, xm_t, _, tt = D.batch(T, C, offset=h)
            mp_t = pool_lookup(ptab, tt, sid)
            with torch.no_grad():
                ts, tsec, tm, _ = tgt(torch.tensor(xs_t, device=dev), torch.tensor(xsec_t, device=dev), torch.tensor(xm_t, device=dev), torch.tensor(mp_t, device=dev))
            ps, psec, pm = pred(zw, torch.full((len(T),), hi, device=dev, dtype=torch.long))
            Ls = Ls + ((ps - ts) ** 2).mean() / 4; Lsec = Lsec + ((psec - tsec) ** 2).mean() / 4; Lm = Lm + ((pm - tm) ** 2).mean() / 4
            Vs = Vs + ts.var(0).mean() / 4; Vsec = Vsec + tsec.var(0).mean() / 4; Vm = Vm + tm.var(0).mean() / 4
        Lpred = 0.60 * Ls + 0.25 * Lsec + 0.15 * Lm
        # scale-invariant monitor: relative error vs target variance (1 - R^2), weighted like L_pred
        Lrel = (0.60 * Ls / (Vs + 1e-6) + 0.25 * Lsec / (Vsec + 1e-6) + 0.15 * Lm / (Vm + 1e-6))
        Lvar = variance_loss(zw); Lcov = covariance_loss(zw)
        smean = torch.tensor(sector_mean_lookup_cache(T), device=dev)
        Lhier = ((zsec - hier_A(torch.tensor(mp, device=dev))) ** 2).mean() + ((zm - hier_B(hier_A(smean))) ** 2).mean()
        return Lpred + 0.10 * Lvar + 0.01 * Lcov + 0.10 * Lhier, Lpred.item(), Ls.item(), Lsec.item(), Lm.item(), Lvar.item(), Lrel.item()
    smean_cache = {}
    def sector_mean_lookup_cache(T):
        miss = [int(t) for t in set(T.tolist()) if int(t) not in smean_cache]
        if miss:
            for t, v in zip(miss, sector_mean_lookup(ptab, np.array(miss))): smean_cache[t] = v
        return np.stack([smean_cache[int(t)] for t in T])
    best, bad, hist = 1e9, 0, []
    for ep in range(args.epochs):
        all_idx = np.concatenate([tr_idx, va_idx])
        ptab = build_pool_table(tgt, D.trT[all_idx], D.trC[all_idx]); smean_cache.clear()
        # pool entries for ALL target anchors (t+h) of train AND val samples
        for h in HS:
            ptab.update({k: v for k, v in build_pool_table(tgt, D.trT[all_idx] + h, D.trC[all_idx]).items() if k not in ptab})
        enc.train(); perm = rng.permutation(tr_idx); tl = []; trl = []
        for i in range(0, len(perm), BS):
            loss, lp, ls, lsec, lm, lv, lrel = forward_loss(perm[i:i + BS])
            trl.append(lrel)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt.step()
            with torch.no_grad():
                for pt, pe in zip(tgt.parameters(), enc.parameters()): pt.mul_(0.996).add_(pe.detach(), alpha=0.004)
            tl.append(lp)
        enc.eval(); vl = []; vrel = []
        with torch.no_grad():
            for i in range(0, len(va_idx), BS):
                r_ = forward_loss(va_idx[i:i + BS], train=False); vl.append(r_[1]); vrel.append(r_[6])
        v = float(np.mean(vrel)); hist.append({"epoch": ep, "train_pred": float(np.mean(tl)), "train_rel": float(np.mean(trl)),
                                                "val_pred_abs": float(np.mean(vl)), "val_rel_1mR2": v})
        log(f"{tag} ep{ep} train_rel {np.mean(trl):.4f} val_rel {v:.4f} (abs val_pred {np.mean(vl):.4f})")
        if v < best - 1e-5:
            best, bad = v, 0
            torch.save({"enc": enc.state_dict(), "tgt": tgt.state_dict(), "pred": pred.state_dict(),
                        "scaler": D.scaler_state(), "hist": hist}, MOD / f"jepa_{tag}.pt")
        else:
            bad += 1
            if bad >= 5: log("early stop"); break
    # ---- inference on test-year anchors (context + predictions + realized-future latents for EVAL ONLY) ----
    ck = torch.load(MOD / f"jepa_{tag}.pt", map_location=dev); enc.load_state_dict(ck["enc"]); tgt.load_state_dict(ck["tgt"]); pred.load_state_dict(ck["pred"])
    enc.eval(); rows = {}
    T, C = D.teT, D.teC
    if args.smoke: T, C = T[:2048], C[:2048]
    ptab = build_pool_table(tgt, T, C)
    for h in HS:
        okh = (T + h) < len(D.days)
        if okh.any(): ptab.update(build_pool_table(tgt, (T + h)[okh], C[okh]))
    outs = {"t": [], "code": [], "sid": [], "zw": [], "zs": [], "zsec": [], "zm": []}
    for h in HS: outs[f"ps_{h}"] = []; outs[f"psec_{h}"] = []; outs[f"pm_{h}"] = []; outs[f"rs_{h}"] = []; outs[f"rsec_{h}"] = []; outs[f"rm_{h}"] = []
    with torch.no_grad():
        for i in range(0, len(T), 1024):
            Tb, Cb = T[i:i + 1024], C[i:i + 1024]
            xs, xsec, xm, sid, _ = D.batch(Tb, Cb)
            zs, zsec, zm, zw = enc(torch.tensor(xs, device=dev), torch.tensor(xsec, device=dev), torch.tensor(xm, device=dev), torch.tensor(pool_lookup(ptab, Tb, sid), device=dev))
            outs["t"].append(Tb); outs["code"].append(Cb); outs["sid"].append(sid)
            for k, v in (("zw", zw), ("zs", zs), ("zsec", zsec), ("zm", zm)): outs[k].append(v.cpu().numpy())
            for hi, h in enumerate(HS):
                ps, psec, pm = pred(zw, torch.full((len(Tb),), hi, device=dev, dtype=torch.long))
                outs[f"ps_{h}"].append(ps.cpu().numpy()); outs[f"psec_{h}"].append(psec.cpu().numpy()); outs[f"pm_{h}"].append(pm.cpu().numpy())
                okh = (Tb + h) < len(D.days)
                rs_ = np.full((len(Tb), 32), np.nan, np.float32); rsec_ = np.full((len(Tb), 16), np.nan, np.float32); rm_ = np.full((len(Tb), 8), np.nan, np.float32)
                if okh.any():
                    xs_t, xsec_t, xm_t, sid_t, tt = D.batch(Tb[okh], Cb[okh], offset=h)
                    ts, tsec, tm, _ = tgt(torch.tensor(xs_t, device=dev), torch.tensor(xsec_t, device=dev), torch.tensor(xm_t, device=dev), torch.tensor(pool_lookup(ptab, tt, sid_t), device=dev))
                    rs_[okh] = ts.cpu().numpy(); rsec_[okh] = tsec.cpu().numpy(); rm_[okh] = tm.cpu().numpy()
                outs[f"rs_{h}"].append(rs_); outs[f"rsec_{h}"].append(rsec_); outs[f"rm_{h}"].append(rm_)
    np.savez_compressed(LAT / f"latents_{tag}.npz", **{k: np.concatenate(v) for k, v in outs.items()},
                        days=np.array([str(d.date()) for d in D.days]), codes=np.array(D.codes))
    json.dump({"tag": tag, "train_samples": int(len(D.trT)), "n_train_anchors": int(len(D.train_anchors)),
               "train_target_end_day": str(D.days[D.train_end].date()), "test_start_day": str(D.days[D.test_start].date()),
               "embargo_days": int(D.test_start - D.train_end), "best_val_rel_1mR2": best,
               "early_stop_metric": "scale-invariant relative prediction error (1-R^2 vs target variance); absolute MSE is non-stationary under EMA targets + variance regularization", "epochs_run": len(hist), "hist": hist,
               "config": {"arch": "TCN32x3 d{1,2,4}/sec TCN2+DeepSets/mkt TCN2/fuse MLP->32", "ema": 0.996, "lr": 1e-3,
                          "wd": 1e-4, "bs": 512, "max_epochs": args.epochs, "patience": 5, "mask_frac": 0.30,
                          "loss": "0.6/0.25/0.15 pred + 0.10 var + 0.01 cov + 0.10 hier"}},
              open(MOD / f"jepa_{tag}.json", "w"), indent=1)
    log(f"{tag} done: best val {best:.4f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())

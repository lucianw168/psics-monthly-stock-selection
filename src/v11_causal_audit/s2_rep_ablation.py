#!/usr/bin/env python
"""V9 S2 — A3-anchored residual network, one (pool, test_year, seed) per call.
Batch = one anchor date (all members) so sector DeepSets is exact and
differentiable. Targets: 32 semantic innovations (X_{t+k} - A_k X_t, demeaned
within date x sector) [aux 0.5] + residual r = innov_real - a3oof [main].
--shift S: time-shuffle twin (targets circularly shifted by S anchors within
the training window, per code)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); PAN = ROOT / "data/v11_causal_audit/panels"; V9 = ROOT / "data/v9_a3_anchored"; V11 = ROOT / "data/v11_causal_audit"
(V11 / "models").mkdir(exist_ok=True, parents=True); (V11 / "preds").mkdir(exist_ok=True)
W = 60; XS8 = ["x1_rs", "x2_accum", "x3_ignite", "x4_expand", "x5_overheat", "x6_distrib", "x7_liquid", "x8_risk"]
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

class CausalBlock(nn.Module):
    def __init__(self, ch, dil, p=0.10):
        super().__init__(); self.pad = 2 * dil; self.conv = nn.Conv1d(ch, ch, 3, dilation=dil); self.ln = nn.LayerNorm(ch); self.drop = nn.Dropout(p)
    def forward(self, x):
        h = Fn.pad(x.transpose(1, 2), (self.pad, 0)); h = self.conv(h).transpose(1, 2); return x + self.drop(Fn.gelu(self.ln(h)))
class TCN63(nn.Module):                                   # receptive field 1 + 2*(1+2+4+8+16) = 63
    def __init__(self, f_in, ch, out):
        super().__init__(); self.inp = nn.Linear(f_in, ch); self.blocks = nn.ModuleList([CausalBlock(ch, d) for d in (1, 2, 4, 8, 16)]); self.out = nn.Linear(ch, out)
    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks: h = b(h)
        return self.out(h[:, -1])
class ResidNet(nn.Module):
    def __init__(self, f_raw, f5, f_sec, f_mkt):
        super().__init__()
        self.tcn = TCN63(2 * f_raw, 32, 32); self.ms = nn.Sequential(nn.Linear(4 * f_raw, 64), nn.GELU()); self.f5 = nn.Sequential(nn.Linear(f5, 32), nn.GELU())
        self.stock = nn.Sequential(nn.Linear(32 + 64 + 32, 64), nn.GELU(), nn.Dropout(0.10), nn.Linear(64, 32))
        self.phi = nn.Sequential(nn.Linear(32, 32), nn.GELU()); self.sec_tcn = TCN63(2 * f_sec, 32, 16); self.rho = nn.Linear(32 + 16, 16)
        self.mkt = TCN63(2 * f_mkt, 32, 8)
        self.fuse = nn.Sequential(nn.Linear(32 + 16 + 8, 64), nn.GELU(), nn.Linear(64, 32))
        self.head_sem = nn.Linear(32, 32); self.head_res = nn.Sequential(nn.Linear(32 + 32, 32), nn.GELU(), nn.Linear(32, 1))
    def forward(self, xw, xms, xf5, xsec, xm, sid):
        zs = self.stock(torch.cat([self.tcn(xw), self.ms(xms), self.f5(xf5)], 1))
        ph = self.phi(zs); ns = int(sid.max().item()) + 1
        pooled = torch.zeros(ns, 32, device=zs.device).index_add_(0, sid, ph); cnt = torch.zeros(ns, device=zs.device).index_add_(0, sid, torch.ones_like(sid, dtype=torch.float))
        pooled = pooled / cnt.clamp(min=1)[:, None]
        zsec_all = self.rho(torch.cat([pooled, self.sec_tcn(xsec)], 1))          # xsec: ns x W x F (one per sector present)
        zsec = zsec_all[sid]; zm = self.mkt(xm).expand(len(zs), -1)
        zw = self.fuse(torch.cat([zs, zsec, zm], 1))
        return self.head_sem(zw), self.head_res(torch.cat([zw, zs], 1)).squeeze(1), zw

class V9Data:
    def __init__(self, pool, test_year, shift=0):
        meta = json.load(open(PAN / "meta.json")); self.days = pd.DatetimeIndex(meta["days"]); self.codes = meta["codes"]; self.sectors = meta["sectors"]
        self.X = np.load(PAN / "stock_X.npy", mmap_mode="r"); self.M = np.load(PAN / "stock_mask.npy", mmap_mode="r")
        self.SP = np.load(PAN / f"sector_{pool}.npy"); self.MK = np.load(PAN / f"market_{pool}.npy")
        self.F, self.Fs, self.Fm = self.X.shape[2], self.SP.shape[2], self.MK.shape[1]
        a = pd.read_parquet(V9 / f"a3oof_{pool}.parquet"); a = a[a["a3oof"].notna()]
        am = json.load(open(V9 / f"a3oof_meta_{pool}.json")); self.F5 = am["F5"]
        didx = {d: i for i, d in enumerate(self.days)}; cidx = {c: i for i, c in enumerate(self.codes)}; sidx = {s: i for i, s in enumerate(self.sectors)}
        a["t"] = a["signal_date"].map(didx); a["ci"] = a["code"].map(cidx); a["si"] = a["l1_bucket"].map(sidx)
        a = a[a["t"].notna() & a["ci"].notna() & a["si"].notna() & (a["t"] >= W - 1)].copy()
        for c in ("t", "ci", "si"): a[c] = a[c].astype(int)
        self.test_start = int(np.searchsorted(self.days, pd.Timestamp(f"{test_year}-01-01"))); self.test_end = int(np.searchsorted(self.days, pd.Timestamp(f"{test_year}-12-31"), side="right")) - 1
        self.ycols = [f"f{k}_{c}" for k in (1, 2, 3, 4) for c in XS8]
        a["r"] = a["innov_real"] - a["a3oof"]
        tr = a[(a["t"] + 20 < self.test_start - 20) & a["r"].notna()].copy()
        te = a[(a["t"] >= self.test_start) & (a["t"] <= self.test_end)].copy()
        assert tr["t"].max() + 20 < self.test_start - 20, "embargo violated"
        # A_k ridge projections on train fold (per horizon): future X (8) ~ current X (8)
        from sklearn.linear_model import Ridge
        self.Ak = {}
        Xcur = tr[XS8].fillna(0.5).to_numpy()
        for k in (1, 2, 3, 4):
            Y = tr[[f"f{k}_{c}" for c in XS8]].to_numpy(); ok = np.isfinite(Y).all(1)
            self.Ak[k] = Ridge(1.0).fit(Xcur[ok], Y[ok])
        def sem_targets(df):
            Xc = df[XS8].fillna(0.5).to_numpy(); out = np.full((len(df), 32), np.nan, np.float32)
            for k in (1, 2, 3, 4):
                Y = df[[f"f{k}_{c}" for c in XS8]].to_numpy(); out[:, (k - 1) * 8:k * 8] = Y - self.Ak[k].predict(Xc)
            # demean within (date x sector)
            g = pd.DataFrame(out); g["key"] = list(zip(df["t"], df["si"])); out = (g.groupby("key")[list(range(32))].transform(lambda s: s - s.mean())).to_numpy(np.float32)
            return out
        tr = tr.sort_values(["code", "t"]).reset_index(drop=True)          # fixed order BEFORE targets (twin-safe)
        tr_sem = sem_targets(tr); self.sem_sd = np.nanstd(tr_sem, 0) + 1e-6; self.r_sd = tr["r"].std() + 1e-6
        if shift:    # time-shuffle twin: circularly shift targets by `shift` anchors within train window, per code
            starts = tr.groupby("code").indices
            shifted_r = np.empty(len(tr)); shifted_sem = np.empty_like(tr_sem)
            for code, idx in starts.items():
                rr = tr["r"].to_numpy()[idx]; ss = tr_sem[idx]
                k_ = int(shift % len(idx)) if len(idx) > 2 * shift + 5 else max(5, len(idx) // 2)   # short histories: half-length shift (>= 5 anchors)
                shifted_r[idx] = np.roll(rr, k_); shifted_sem[idx] = np.roll(ss, k_, axis=0)
            tr["r"] = shifted_r; tr_sem = shifted_sem
        self.tr, self.te = tr.reset_index(drop=True), te.reset_index(drop=True); self.tr_sem = tr_sem; self.te_sem = sem_targets(te) if len(te) else np.zeros((0, 32), np.float32)
        # scalers on train cells
        rng = np.random.default_rng(0); sel = rng.choice(len(tr), min(len(tr), 40000), replace=False)
        cells = np.asarray(self.X[tr["t"].to_numpy()[sel][:, None] - np.arange(0, W, 6)[None, :], tr["ci"].to_numpy()[sel][:, None], :]).reshape(-1, self.F)
        self.q01, self.q99, self.med = np.nanpercentile(cells, 1, 0), np.nanpercentile(cells, 99, 0), np.nanmedian(cells, 0)
        self.iqr = np.maximum.reduce([np.nanpercentile(cells, 75, 0) - np.nanpercentile(cells, 25, 0), (self.q99 - self.q01) / 4, np.full(self.F, 1e-3)])
        tend = int(tr["t"].max()) + 20
        sp = self.SP[:tend].reshape(-1, self.Fs); self.sq01, self.sq99, self.smed = np.nanpercentile(sp, 1, 0), np.nanpercentile(sp, 99, 0), np.nanmedian(sp, 0)
        self.siqr = np.maximum.reduce([np.nanpercentile(sp, 75, 0) - np.nanpercentile(sp, 25, 0), (self.sq99 - self.sq01) / 4, np.full(self.Fs, 1e-3)])
        mk = self.MK[:tend]; self.mq01, self.mq99, self.mmed = np.nanpercentile(mk, 1, 0), np.nanpercentile(mk, 99, 0), np.nanmedian(mk, 0)
        self.miqr = np.maximum.reduce([np.nanpercentile(mk, 75, 0) - np.nanpercentile(mk, 25, 0), (self.mq99 - self.mq01) / 4, np.full(self.Fm, 1e-3)])
        self.ar = np.arange(-W + 1, 1)
    def _sc(self, x, q01, q99, med, iqr):
        x = np.clip(x, np.nan_to_num(q01, nan=-1e9), np.nan_to_num(q99, nan=1e9)); x = (x - np.nan_to_num(med)) / np.nan_to_num(iqr, nan=1.0); return np.clip(np.nan_to_num(x), -10, 10)
    def batch(self, df, sem):
        t0 = int(df["t"].iloc[0]); win = t0 + self.ar; C = df["ci"].to_numpy()
        xs_raw = np.asarray(self.X[win[:, None], C[None, :], :], dtype=np.float32).transpose(1, 0, 2)          # N x W x F
        ms = np.asarray(self.M[win[:, None], C[None, :], :], dtype=np.float32).transpose(1, 0, 2)
        xs = self._sc(xs_raw, self.q01, self.q99, self.med, self.iqr)
        xw = np.concatenate([xs, ms], -1).astype(np.float32)
        xms = np.concatenate([np.nanmean(np.where(ms[:, -k:] > 0, xs[:, -k:], np.nan), axis=1) for k in (5, 10, 20, 60)], 1); xms = np.nan_to_num(xms).astype(np.float32)
        xf5 = np.nan_to_num(df[self.F5].to_numpy(np.float32), nan=0.5)
        sids = df["si"].to_numpy(); uniq, inv = np.unique(sids, return_inverse=True)
        sp = np.asarray(self.SP[win[:, None], uniq[None, :], :], dtype=np.float32).transpose(1, 0, 2)
        xsec = np.concatenate([self._sc(sp, self.sq01, self.sq99, self.smed, self.siqr), np.isfinite(sp).astype(np.float32)], -1).astype(np.float32)
        mk = np.asarray(self.MK[win], dtype=np.float32); xm = np.concatenate([self._sc(mk, self.mq01, self.mq99, self.mmed, self.miqr), np.isfinite(mk).astype(np.float32)], -1)[None].astype(np.float32)
        y_sem = (sem / self.sem_sd).astype(np.float32); y_r = (df["r"].to_numpy() / self.r_sd).astype(np.float32)
        return xw, xms, xf5, xsec, xm, inv.astype(np.int64), y_sem, y_r

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True); ap.add_argument("--year", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=int, default=0); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--arm", default="R3", choices=["R0", "R1", "R2", "R3", "R4"]); a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    D = V9Data(a.pool, a.year, a.shift); tag = f"{a.arm}_{a.pool}_{a.year}_s{a.seed}" + (f"_shift{a.shift}" if a.shift else "")
    ARM = a.arm; arm_rng = np.random.default_rng(1000 + a.seed)
    net = ResidNet(D.F, len(D.F5), D.Fs, D.Fm).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    anchors = np.sort(D.tr["t"].unique()); cut = int(len(anchors) * 0.9); va_anch = anchors[cut:]; tr_anch = anchors[:max(1, cut - 4)]     # 4-anchor (20 td) purge
    groups = {t: np.where(D.tr["t"].to_numpy() == t)[0] for t in anchors}
    log(f"{tag}: train rows {len(D.tr):,} anchors {len(tr_anch)} (+{len(va_anch)} val), test rows {len(D.te):,}, embargo {D.test_start - (D.tr['t'].max()+20)} d")
    def apply_arm(xw, xms, xf5, xsec, sid):
        if ARM == "R0": xw = np.zeros_like(xw); xms = np.zeros_like(xms)                       # F5-only
        if ARM == "R1": xf5 = np.zeros_like(xf5)                                               # raw-only
        if ARM == "R2": perm = arm_rng.permutation(xw.shape[1]); xw = xw[:, perm, :]            # raw with time order destroyed
        if ARM == "R4": xsec = np.zeros((1,) + xsec.shape[1:], dtype=xsec.dtype); sid = np.zeros_like(sid)   # no sector layer (single dummy sector, zero panel)
        return xw, xms, xf5, xsec, sid
    def step(idx, train):
        df = D.tr.iloc[idx]; xw, xms, xf5, xsec, xm, sid, ys, yr = D.batch(df, D.tr_sem[idx]); xw, xms, xf5, xsec, sid = apply_arm(xw, xms, xf5, xsec, sid)
        T = lambda z: torch.tensor(z, device=dev)
        ps, pr, _ = net(T(xw), T(xms), T(xf5), T(xsec), T(xm), T(sid))
        ys_t = T(ys); m = torch.isfinite(ys_t); ls = ((ps - torch.nan_to_num(ys_t)) ** 2)[m].mean() if m.any() else ps.sum() * 0
        yr_t = T(yr); mr = torch.isfinite(yr_t); lr = ((pr - torch.nan_to_num(yr_t)) ** 2)[mr].mean()
        return lr + 0.5 * ls, lr.item()
    best, bad, hist, rng = 1e9, 0, [], np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        net.train(); tl = []
        for t in rng.permutation(tr_anch):
            loss, lr_ = step(groups[t], True); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); tl.append(lr_)
        net.eval(); vl = []
        with torch.no_grad():
            for t in va_anch: vl.append(step(groups[t], False)[1])
        v = float(np.mean(vl)); hist.append({"epoch": ep, "train_res": float(np.mean(tl)), "val_res": v}); log(f"{tag} ep{ep} train_res {np.mean(tl):.4f} val_res {v:.4f}")
        if v < best - 1e-5: best, bad = v, 0; torch.save(net.state_dict(), V11 / "models" / f"resid_{tag}.pt")
        else:
            bad += 1
            if bad >= 5: break
    net.load_state_dict(torch.load(V11 / "models" / f"resid_{tag}.pt", map_location=dev)); net.eval(); outs = []
    with torch.no_grad():
        for t in np.sort(D.te["t"].unique()):
            idx = np.where(D.te["t"].to_numpy() == t)[0]; df = D.te.iloc[idx]; xw, xms, xf5, xsec, xm, sid, ys, yr = D.batch(df, D.te_sem[idx]); xw, xms, xf5, xsec, sid = apply_arm(xw, xms, xf5, xsec, sid)
            T = lambda z: torch.tensor(z, device=dev); ps, pr, zw = net(T(xw), T(xms), T(xf5), T(xsec), T(xm), T(sid))
            o = df[["signal_date", "code", "l1_bucket", "innov_real", "a3oof", "comp0", "cur", "x8_risk"]].copy(); o["r_hat"] = pr.cpu().numpy() * D.r_sd
            zz = zw.cpu().numpy()
            for j in range(32): o[f"z{j}"] = zz[:, j]
            sem = ps.cpu().numpy() * D.sem_sd
            for j, c in enumerate(D.ycols): o[f"sem_{c}"] = sem[:, j]; o[f"semreal_{c}"] = D.te_sem[idx][:, j]
            outs.append(o)
    pd.concat(outs).to_parquet(V11 / "preds" / f"pred_{tag}.parquet", index=False)
    json.dump({"tag": tag, "best_val_res": best, "epochs": len(hist), "hist": hist, "train_rows": int(len(D.tr)), "r_sd": float(D.r_sd), "rf_days": 63}, open(V11 / "models" / f"resid_{tag}.json", "w"), indent=1)
    log(f"{tag} done best val {best:.4f}")
    return 0
if __name__ == "__main__":
    sys.exit(main())

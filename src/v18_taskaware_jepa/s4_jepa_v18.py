#!/usr/bin/env python
"""V18 P3/P4 — equal-budget JEPA pretraining for 2x2 cells (D: raw|+d1 channels; T: std|value-aware).
usage: s4_jepa_v18.py POOL YEAR CELL [--shift N]   CELL in D0T0|D0T1|D1T0|D1T1
Identical to V8 recipe (losses 0.6/0.25/0.15 pred + 0.10 var + 0.01 cov + 0.10 hier, EMA .996, mask .30,
AdamW 1e-3/1e-4, bs 512, clip 5) except frozen equal budget: seed 0, 60k/epoch subsample, <=25 epochs, patience 4.
T1 adds L_value (beta=0.5) on predicted ps_20 via head g: BCE(TP-first)+BCE(RISK-first)+pinball q10/50/90(E5)
+MSE(MFE20,MAE20,event_day/20), labels from universe_labels (train window only, embargo already guarantees)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
sys.path.insert(0, str(ROOT / "src/shared_jepa"))
from jepa_model import HierEncoder, Predictor, variance_loss, covariance_loss
from s2_jepa_train import Data, HS, mask_block
V18 = ROOT / "data/v18_taskaware_jepa"; MOD = V18 / "models"; LAT = V18 / "latents"; MOD.mkdir(exist_ok=True); LAT.mkdir(exist_ok=True)
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def extend_d1(D):
    X2 = np.load(V18 / "stock_X2.npy")  # days x codes x 10
    Xf = np.concatenate([np.asarray(D.X, np.float32), X2], axis=2); MKf = np.concatenate([np.asarray(D.MK, np.float32), np.isfinite(X2).astype(np.float32)], axis=2)
    D.X, D.MK, D.F = Xf, MKf, Xf.shape[2]
    rng = np.random.default_rng(0); sel = rng.choice(len(D.trT), min(len(D.trT), 60000), replace=False)
    cells = Xf[D.trT[sel][:, None] - np.arange(0, 60, 6)[None, :], D.trC[sel][:, None], :].reshape(-1, D.F)
    D.q01 = np.nanpercentile(cells, 1, 0); D.q99 = np.nanpercentile(cells, 99, 0); D.med = np.nanmedian(cells, 0)
    D.iqr = np.maximum.reduce([np.nanpercentile(cells, 75, 0) - np.nanpercentile(cells, 25, 0), (D.q99 - D.q01) / 4, np.full(D.F, 1e-3)])
    return D
def main():
    pool, year, cell = sys.argv[1], int(sys.argv[2]), sys.argv[3]; shift = int(sys.argv[sys.argv.index("--shift") + 1]) if "--shift" in sys.argv else 0
    d1, t1 = cell[1] == "1", cell[3] == "1"; rnd = "R" in cell; tag = f"{cell}_{pool}_{year}" + (f"_shift{shift}" if shift else "")
    if (LAT / f"latents4_{tag}.npz").exists(): log(f"{tag}: exists"); return
    torch.manual_seed(0); rng = np.random.default_rng(0); dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    D = Data(pool, year, shift_targets=shift)
    if d1: D = extend_d1(D)
    lbmap = {}
    if t1:
        U = pd.read_parquet(ROOT / f"data/v13_safe_challenger/universe_labels_{pool}.parquet"); U["signal_date"] = pd.to_datetime(U["signal_date"])
        didx = {d: i for i, d in enumerate(D.days)}; cidx = {c: i for i, c in enumerate(D.codes)}
        for r in U[U["avail_days"] >= 20].itertuples():
            if r.signal_date in didx and r.code in cidx and r.event in ("TP_FIRST", "RISK_FIRST", "NONE"):
                lbmap[(didx[r.signal_date], cidx[r.code])] = (1.0 if r.event == "TP_FIRST" else 0.0, 1.0 if r.event == "RISK_FIRST" else 0.0, r.e5_ret, r.mfe20, r.mae20, min(r.event_day, 20) / 20.0)
    enc = HierEncoder(2 * D.F, 2 * D.Fs, 2 * D.Fm).to(dev); pred = Predictor().to(dev); tgt = HierEncoder(2 * D.F, 2 * D.Fs, 2 * D.Fm).to(dev); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    hier_A = nn.Linear(32, 16).to(dev); hier_B = nn.Linear(16, 8).to(dev); g = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 8)).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(hier_A.parameters()) + list(hier_B.parameters()) + list(g.parameters()), lr=1e-3, weight_decay=1e-4)
    n = len(D.trT); order = np.argsort(D.trT, kind="stable"); cut = int(n * 0.9); tr_idx, va_idx = order[:cut], order[cut:]; BS = 512
    def build_pool_table(enc_, T, C):
        tab, cnt = {}, {}
        with torch.no_grad():
            for i in range(0, len(T), 2048):
                xs, _, _, sid, _ = D.batch(T[i:i + 2048], C[i:i + 2048]); z = enc_.encode_stock(torch.tensor(xs, device=dev)).cpu().numpy()
                for k in range(len(z)):
                    key = (int(T[i + k]), int(sid[k])); tab[key] = tab.get(key, 0) + z[k]; cnt[key] = cnt.get(key, 0) + 1
        return {k: v / cnt[k] for k, v in tab.items()}
    lk = lambda tab, T, sid: np.stack([tab.get((int(t), int(s)), np.zeros(32, np.float32)) for t, s in zip(T, sid)]).astype(np.float32)
    def smean(tab, T):
        out = {}
        for t in set(T.tolist()):
            zs_ = [v for (tt, s), v in tab.items() if tt == int(t)]; out[int(t)] = np.mean(zs_, 0) if zs_ else np.zeros(32, np.float32)
        return np.stack([out[int(t)] for t in T]).astype(np.float32)
    def floss(idx, train=True):
        T, C = D.trT[idx], D.trC[idx]; xs, xsec, xm, sid, _ = D.batch(T, C)
        if train: xs = mask_block(xs, rng)
        mp = lk(ptab, T, sid)
        zs, zsec, zm, zw = enc(torch.tensor(xs, device=dev), torch.tensor(xsec, device=dev), torch.tensor(xm, device=dev), torch.tensor(mp, device=dev))
        Ls = Lsec = Lm = 0.0; Vs = 1e-6; ps20 = None
        for hi, h in enumerate(HS):
            xs_t, xsec_t, xm_t, sid_t, tt = D.batch(T, C, offset=h)
            with torch.no_grad(): ts, tsec, tm, _ = tgt(torch.tensor(xs_t, device=dev), torch.tensor(xsec_t, device=dev), torch.tensor(xm_t, device=dev), torch.tensor(lk(ptab, tt, sid_t), device=dev))
            ps, psec, pm = pred(zw, torch.full((len(T),), hi, device=dev, dtype=torch.long))
            if h == 20: ps20 = ps
            Ls = Ls + ((ps - ts) ** 2).mean() / 4; Lsec = Lsec + ((psec - tsec) ** 2).mean() / 4; Lm = Lm + ((pm - tm) ** 2).mean() / 4; Vs = Vs + ts.var(0).mean().item() / 4
        Lpred = 0.60 * Ls + 0.25 * Lsec + 0.15 * Lm; Lrel = Lpred.item() / Vs
        L = Lpred + 0.10 * variance_loss(zw) + 0.01 * covariance_loss(zw) + 0.10 * (((zsec - hier_A(torch.tensor(mp, device=dev))) ** 2).mean() + ((zm - hier_B(hier_A(torch.tensor(smean(ptab, T), device=dev)))) ** 2).mean())
        if t1:
            lb = [lbmap.get((int(t), int(c))) for t, c in zip(T, C)]; okl = np.array([b is not None for b in lb])
            if okl.sum() >= 32:
                Y = torch.tensor(np.array([b for b in lb if b is not None], np.float32), device=dev); O = g(ps20[torch.tensor(okl, device=dev)])
                bce = nn.functional.binary_cross_entropy_with_logits
                Lv = bce(O[:, 0], Y[:, 0]) + bce(O[:, 1], Y[:, 1])
                for qi, q in enumerate((0.1, 0.5, 0.9)):
                    e = Y[:, 2] - O[:, 2 + qi]; Lv = Lv + torch.maximum(q * e, (q - 1) * e).mean()
                Lv = Lv + ((O[:, 5] - Y[:, 3]) ** 2).mean() + ((O[:, 6] - Y[:, 4]) ** 2).mean() + ((O[:, 7] - Y[:, 5]) ** 2).mean()
                L = L + 0.5 * Lv
        return L, Lrel
    best, bad = 1e9, 0
    if rnd:  # random frozen-encoder control: save init, no training
        torch.save({"enc": enc.state_dict(), "tgt": tgt.state_dict(), "pred": pred.state_dict()}, MOD / f"jepa4_{tag}.pt")
    for ep in range(0 if rnd else 25):
        sub = rng.choice(tr_idx, min(60000, len(tr_idx)), replace=False); alli = np.concatenate([sub, va_idx])
        ptab = build_pool_table(tgt, D.trT[alli], D.trC[alli])
        for h in HS: ptab.update({k: v for k, v in build_pool_table(tgt, D.trT[alli] + h, D.trC[alli]).items() if k not in ptab})
        enc.train(); perm = rng.permutation(sub)
        for i in range(0, len(perm), BS):
            L, _ = floss(perm[i:i + BS]); opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt.step()
            with torch.no_grad():
                for pt, pe in zip(tgt.parameters(), enc.parameters()): pt.mul_(0.996).add_(pe.detach(), alpha=0.004)
        enc.eval(); vr = []
        with torch.no_grad():
            for i in range(0, len(va_idx), BS): vr.append(floss(va_idx[i:i + BS], train=False)[1])
        v = float(np.mean(vr)); log(f"{tag} ep{ep} val_rel {v:.4f}")
        if v < best - 1e-5: best, bad = v, 0; torch.save({"enc": enc.state_dict(), "tgt": tgt.state_dict(), "pred": pred.state_dict()}, MOD / f"jepa4_{tag}.pt")
        else:
            bad += 1
            if bad >= 4: break
    ck = torch.load(MOD / f"jepa4_{tag}.pt", map_location=dev); enc.load_state_dict(ck["enc"]); pred.load_state_dict(ck["pred"]); enc.eval()
    T, C = D.teT, D.teC; ptab = build_pool_table(enc, T, C); outs = {"t": [], "code": [], "zw": [], "zs": [], "zsec": [], "zm": [], "ps_20": []}
    with torch.no_grad():
        for i in range(0, len(T), 1024):
            Tb, Cb = T[i:i + 1024], C[i:i + 1024]; xs, xsec, xm, sid, _ = D.batch(Tb, Cb)
            zs, zsec, zm, zw = enc(torch.tensor(xs, device=dev), torch.tensor(xsec, device=dev), torch.tensor(xm, device=dev), torch.tensor(lk(ptab, Tb, sid), device=dev))
            ps, _, _ = pred(zw, torch.full((len(Tb),), 3, device=dev, dtype=torch.long))
            outs["t"].append(Tb); outs["code"].append(Cb)
            for k, v_ in (("zw", zw), ("zs", zs), ("zsec", zsec), ("zm", zm), ("ps_20", ps)): outs[k].append(v_.cpu().numpy())
    np.savez_compressed(LAT / f"latents4_{tag}.npz", **{k: np.concatenate(v) for k, v in outs.items()}, days=np.array([str(d.date()) for d in D.days]), codes=np.array(D.codes), test_start=D.test_start, test_end=D.test_end)
    log(f"{tag}: done best {best:.4f}, latents {len(T):,}")
if __name__ == "__main__": main()

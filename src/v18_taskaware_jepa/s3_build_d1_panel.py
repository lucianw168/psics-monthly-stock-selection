#!/usr/bin/env python
"""V18 P2 — D1 extra daily channels panel (chips/LHB/limit-up ecology), aligned to V8 panel days x codes.
Channels (s5a recipe, PIT): winner, winner_d5, cost_width, cost50_d20, lhb_r5, lhb_r20 (slog/amt20),
lianban, zhaban_5d, first_board_5d, ever_limit_10d. NaN where unknown (chips), event channels 0-filled.
Writes data/v18_taskaware_jepa/stock_X2.npy + meta_d1.json"""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); PAN = ROOT / "data/hierarchical_latent_jepa_wm_v8/panels"; V5 = ROOT / "data/hsp_wm_v5"; OUT = ROOT / "data/v18_taskaware_jepa"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def slog(x): return np.sign(x) * np.log1p(np.abs(x))
def main():
    meta = json.load(open(PAN / "meta.json")); days = pd.DatetimeIndex(meta["days"]); codes = meta["codes"]
    ign = pd.read_parquet(V5 / "ignition_stock_day.parquet"); ign["signal_date"] = pd.to_datetime(ign["signal_date"]); ign = ign.sort_values(["code", "signal_date"])
    gi = ign.groupby("code", sort=False)
    ign["zhaban_5d"] = gi["zhaban"].transform(lambda s: s.astype(float).rolling(5, 1).sum())
    ign["first_board_5d"] = gi["first_board"].transform(lambda s: s.astype(float).rolling(5, 1).sum())
    lhb = pd.read_parquet(V5 / "lhb_stock_day.parquet"); lhb["signal_date"] = pd.to_datetime(lhb["signal_date"])
    base = ign[["code", "signal_date"]].merge(lhb[["code", "signal_date", "lhb_net"]], on=["code", "signal_date"], how="left"); base["lhb_net"] = base["lhb_net"].fillna(0.0)
    gb = base.groupby("code", sort=False)
    base["lhb_net_5d"] = gb["lhb_net"].transform(lambda s: s.rolling(5, 1).sum()); base["lhb_net_20d"] = gb["lhb_net"].transform(lambda s: s.rolling(20, 1).sum())
    sd = pd.read_parquet(ROOT / "data/hsp_wm_v4/stock_day_v4.parquet", columns=["code", "signal_date", "amt20"]); sd["signal_date"] = pd.to_datetime(sd["signal_date"])
    base = base.merge(sd, on=["code", "signal_date"], how="left")
    base["lhb_r5"] = slog(base["lhb_net_5d"] / base["amt20"].replace(0, np.nan)).fillna(0.0); base["lhb_r20"] = slog(base["lhb_net_20d"] / base["amt20"].replace(0, np.nan)).fillna(0.0)
    cq = pd.read_parquet(V5 / "raw_tushare/cyq_perf_2019_2025.parquet"); cq["signal_date"] = pd.to_datetime(cq["trade_date"], format="%Y%m%d")
    cq["code"] = cq["ts_code"].map(lambda c: ("sh" if c.endswith("SH") else "sz") + c[:6]); cq = cq.sort_values(["code", "signal_date"]); gq = cq.groupby("code", sort=False)
    cq["winner"] = cq["winner_rate"] / 100.0; cq["winner_d5"] = cq["winner"] - gq["winner"].shift(5)
    cq["cost50_d20"] = cq["cost_50pct"] / gq["cost_50pct"].shift(20) - 1; cq["cost_width"] = (cq["cost_85pct"] - cq["cost_15pct"]) / cq["cost_50pct"].replace(0, np.nan)
    CH = ["winner", "winner_d5", "cost_width", "cost50_d20", "lhb_r5", "lhb_r20", "lianban", "zhaban_5d", "first_board_5d", "ever_limit_10d"]
    frames = {"winner": cq, "winner_d5": cq, "cost_width": cq, "cost50_d20": cq, "lhb_r5": base, "lhb_r20": base, "lianban": ign, "zhaban_5d": ign, "first_board_5d": ign, "ever_limit_10d": ign}
    cidx = {c: i for i, c in enumerate(codes)}; X2 = np.full((len(days), len(codes), len(CH)), np.nan, np.float32)
    for k, ch in enumerate(CH):
        f = frames[ch]; piv = f.pivot_table(index="signal_date", columns="code", values=ch).reindex(days)
        cols = [c for c in piv.columns if c in cidx]; X2[:, [cidx[c] for c in cols], k] = piv[cols].to_numpy(np.float32)
        if ch in ("lianban", "zhaban_5d", "first_board_5d", "ever_limit_10d", "lhb_r5", "lhb_r20"): X2[:, :, k] = np.nan_to_num(X2[:, :, k], nan=0.0)  # no-event = 0 (s5a convention)
        log(f"{ch}: cov {np.isfinite(X2[:, :, k]).mean():.3f}")
    np.save(OUT / "stock_X2.npy", X2); json.dump({"channels": CH, "shape": list(X2.shape), "note": "aligned to panels/meta.json days x codes; chips NaN where unknown, event/LHB channels 0-filled"}, open(OUT / "meta_d1.json", "w"), indent=1)
    log(f"wrote stock_X2.npy {X2.shape}")
if __name__ == "__main__": main()

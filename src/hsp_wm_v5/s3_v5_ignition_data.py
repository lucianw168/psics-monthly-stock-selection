#!/usr/bin/env python
"""V5 P2.5 — ignition/innovation perception data (the missing 打板 layer).

A. LIMIT ECOLOGY from local panel (FULL 2019-2025, uniform):
   per (code,day): lianban (consecutive limit-up days), first_board flag,
   zhaban (touched limit intraday but closed below = opened board),
   days_since_lu; per (sector,day): limit_up count, max lianban, zhaban_rate,
   first_board_count; per (pool,day): same aggregates.
B. LOCAL LHB daily detail (龙虎榜每日明细 CSVs 2019-2025) -> per (code,day):
   lhb_net_buy (net of listed seats), lhb_appearance flag; per sector/day
   counts.
Outputs: data/hsp_wm_v5/ignition_stock_day.parquet,
         ignition_sector_day.parquet, lhb_stock_day.parquet."""
from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
OUT = ROOT / "data/hsp_wm_v4"
V5 = ROOT / "data/hsp_wm_v5"
LHB_DIR = Path(os.environ.get("PSICS_LHB_DIR", ROOT / "data_external/lhb_daily"))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    dep = pd.read_parquet(OUT / "execution_day_v4.parquet",
                          columns=["code", "signal_date", "raw_high",
                                   "raw_close", "limit_band",
                                   "locked_up_STRICT", "amount"])
    dep["signal_date"] = pd.to_datetime(dep["signal_date"])
    dep = dep.sort_values(["code", "signal_date"]).reset_index(drop=True)
    g = dep.groupby("code", sort=False)
    prev_cl0 = g["raw_close"].shift(1)
    lim_px0 = prev_cl0 * (1 + dep["limit_band"].fillna(0.10))
    lu = (dep["raw_close"] >= lim_px0 * 0.998) & dep["raw_close"].notna() \
        & prev_cl0.notna()          # limit-up CLOSE (broader than locked)
    dep["locked_seal"] = dep["locked_up_STRICT"].fillna(0).astype(bool)
    # consecutive limit-up run length (lianban)
    grp_break = (~lu).groupby(dep["code"]).cumsum()
    dep["lianban"] = lu.groupby([dep["code"], grp_break]).cumsum()
    dep["first_board"] = (dep["lianban"] == 1) & lu
    # zhaban: intraday touched limit price but not locked at close
    touched = dep["raw_high"] >= lim_px0 * 0.998
    dep["zhaban"] = touched & (~lu) & dep["raw_high"].notna() \
        & prev_cl0.notna()
    dep["ever_limit_10d"] = g["locked_up_STRICT"].transform(
        lambda s: s.fillna(0).rolling(10, 1).max())
    stock = dep[["code", "signal_date", "lianban", "first_board", "zhaban",
                 "ever_limit_10d", "locked_seal"]].copy()
    stock["lianban"] = stock["lianban"].astype(float)
    stock.to_parquet(V5 / "ignition_stock_day.parquet", index=False)
    log(f"ignition_stock_day: {len(stock):,} rows | limit-up days "
        f"{int(lu.sum()):,} | zhaban days {int(dep['zhaban'].sum()):,}")

    # sector/day aggregates on official membership
    grid = pd.read_parquet(OUT / "membership_v4_r2.parquet",
                           columns=["code", "signal_date", "l1_bucket",
                                    "member_905_official",
                                    "member_1000_official"])
    grid["signal_date"] = pd.to_datetime(grid["signal_date"])
    dd = stock.merge(grid, on=["code", "signal_date"], how="inner")
    rows = []
    for p in ("905", "1000"):
        d = dd[dd[f"member_{p}_official"]]
        a = d.groupby(["signal_date", "l1_bucket"]).agg(
            sec_limitup_n=("lianban", lambda s: int((s >= 1).sum())),
            sec_max_lianban=("lianban", "max"),
            sec_first_board=("first_board", "sum"),
            sec_zhaban=("zhaban", "sum")).reset_index()
        a["sec_zhaban_rate"] = a["sec_zhaban"] / (
            a["sec_zhaban"] + a["sec_limitup_n"]).replace(0, np.nan)
        a["pool"] = p
        rows.append(a)
    pd.concat(rows, ignore_index=True).to_parquet(
        V5 / "ignition_sector_day.parquet", index=False)
    log("ignition_sector_day written")

    # local LHB detail 2019-2025
    frames = []
    for mdir in sorted(glob.glob(str(LHB_DIR / "20*"))):
        ym = Path(mdir).name
        if not ("2019" <= ym[:4] <= "2025"):
            continue
        for f in sorted(glob.glob(mdir + "/*.csv")):
            try:
                df = pd.read_csv(f, dtype=str)
            except Exception:
                continue
            frames.append(df)
    if frames:
        L = pd.concat(frames, ignore_index=True)
        cols = {c: c for c in L.columns}
        code_col = next((c for c in L.columns if "代码" in c), None)
        date_col = next((c for c in L.columns if "日期" in c or "date" in
                         c.lower()), None)
        net_col = next((c for c in L.columns if "净买" in c or "净额" in c),
                       None)
        if code_col and date_col:
            L2 = pd.DataFrame()
            raw_code = L[code_col].astype(str).str.extract(
                r"(\d{6})")[0]
            pref = np.where(raw_code.str.startswith(("6", "9")), "sh", "sz")
            L2["code"] = pref + raw_code
            L2["signal_date"] = pd.to_datetime(L[date_col], errors="coerce")
            if net_col:
                L2["lhb_net"] = pd.to_numeric(
                    L[net_col].astype(str).str.replace(",", ""),
                    errors="coerce")
            else:
                L2["lhb_net"] = np.nan
            L2 = L2.dropna(subset=["signal_date"])
            agg = L2.groupby(["code", "signal_date"]).agg(
                lhb_net=("lhb_net", "sum"),
                lhb_records=("code", "size")).reset_index()
            agg.to_parquet(V5 / "lhb_stock_day.parquet", index=False)
            log(f"lhb_stock_day: {len(agg):,} rows from {len(frames)} files "
                f"| cols detected: code={code_col} date={date_col} "
                f"net={net_col}")
        else:
            log(f"LHB column detection failed: {list(L.columns)[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

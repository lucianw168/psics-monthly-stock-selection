#!/usr/bin/env python
"""V5 one-time tushare acquisition #2 (user re-authorized API use):
cyq_perf (筹码分布: cost percentiles + winner_rate) 2019-2025 for the union
of official members of both pools. Cached to data/hsp_wm_v5/raw_tushare/,
provenance + sha recorded. Never re-fetched by experiments."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
RAW = ROOT / "data/hsp_wm_v5/raw_tushare"
RAW.mkdir(parents=True, exist_ok=True)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    import tushare as ts
    tok = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("Set TUSHARE_TOKEN in the environment; never commit it.")
    pro = ts.pro_api(tok)
    grid = pd.read_parquet(ROOT / "data/hsp_wm_v4/membership_v4_r2.parquet",
                           columns=["code", "member_905_official",
                                    "member_1000_official"])
    codes = sorted(set(grid[grid["member_905_official"]
                            | grid["member_1000_official"]]["code"]))
    def to_ts(c):
        return c[2:] + (".SH" if c.startswith("sh") else ".SZ")
    done, fails = 0, []
    out = RAW / "cyq_perf_2019_2025.parquet"
    part = RAW / "cyq_parts"
    part.mkdir(exist_ok=True)
    have = {p.stem for p in part.glob("*.parquet")}
    for c in codes:
        if c in have:
            done += 1
            continue
        for attempt in range(3):
            try:
                df = pro.cyq_perf(ts_code=to_ts(c), start_date="20190101",
                                  end_date="20251231")
                if df is not None and len(df):
                    df.to_parquet(part / f"{c}.parquet", index=False)
                done += 1
                break
            except Exception as e:
                if attempt == 2:
                    fails.append((c, str(e)[:60]))
                time.sleep(20 * (attempt + 1))
        time.sleep(0.31)
        if done % 200 == 0:
            log(f"{done}/{len(codes)}")
    frames = [pd.read_parquet(p) for p in sorted(part.glob("*.parquet"))]
    allq = pd.concat(frames, ignore_index=True)
    allq.to_parquet(out, index=False)
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    json.dump({"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime()),
               "api": "cyq_perf", "codes": len(codes), "rows": len(allq),
               "fails": fails[:20], "n_fails": len(fails), "sha256": h},
              open(RAW / "cyq_provenance.json", "w"), indent=1)
    log(f"cyq done: {len(allq):,} rows, fails {len(fails)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

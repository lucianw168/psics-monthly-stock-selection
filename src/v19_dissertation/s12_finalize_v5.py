#!/usr/bin/env python3
"""V5 P0/P8 finalisation: SICS null p-values, claims ledger, reproducibility manifest, word count, final audit."""
import glob, hashlib, json, re, subprocess, time
from pathlib import Path
import numpy as np
import os
ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve(); D = ROOT / "data/v5_submission"; R = ROOT / "reports/v19_dissertation"; OUTDIR = ROOT / "论文交付_给教授/UCL提交版_英文_v5"; OUTDIR.mkdir(exist_ok=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()
def main():
    # 1) null p-values
    out = {}
    for pool in ("1000", "905"):
        real = json.load(open(D / f"sics_real_{pool}.json"))["SICS_REAL"]
        ts, cs = [], []
        for f in sorted(glob.glob(str(D / f"sics_batch_{pool}_*.json"))):
            arms = json.load(open(f))
            for a, r in arms.items():
                if a.startswith("N"): ts.append(r["terminal"]); cs.append(r["calmar"])
        ts, cs = np.array(ts), np.array(cs)
        out[pool] = {"n_null": int(len(ts)), "real_terminal": real["terminal"], "real_calmar": real["calmar"],
                     "null_median_terminal": round(float(np.median(ts)), 4), "null_q95_terminal": round(float(np.quantile(ts, .95)), 4),
                     "p_terminal": round(float((np.sum(ts >= real["terminal"]) + 1) / (len(ts) + 1)), 3),
                     "p_calmar": round(float((np.sum(cs >= real["calmar"]) + 1) / (len(cs) + 1)), 3),
                     "identity": "REAL twin picks bit-identical (set+order) to product; engine terminal exact (asserted in s11)"}
        print(pool, {k: v for k, v in out[pool].items() if k not in ("identity",)})
    json.dump(out, open(R / "P19_SICS_NULL.json", "w"), indent=1)
    # 2) word count (Introduction..Conclusions, excl tables/captions/eqs/refs/appendix) from PDF text
    F = ROOT / "data/v19_dissertation/Huang_TszFung_Dissertation_UCL_2026.pdf"
    npages = int(subprocess.run(["pdfinfo", str(F)], capture_output=True, text=True).stdout.split("Pages:")[1].split()[0])
    txt = []
    for p in range(1, npages + 1):
        txt.append(subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(F), "-"], capture_output=True, text=True).stdout)
    full = "\n".join(txt)
    ii = full.find("1. Introduction", full.find("List of Tables")); ri = full.rfind("References")
    body = full[ii:ri]
    body = re.sub(r"Figure \d+\..*", "", body); body = re.sub(r"Table \d+\..*", "", body)
    words = len(re.findall(r"[A-Za-z][A-Za-z\-']*", body))
    counts = {"pdf_pages": npages, "body_words_intro_to_conclusions_excl_captions": words, "figures": 4, "tables_main": 4, "tables_appendix": 2, "equations": 4}
    print(counts)
    # 3) claims ledger
    M = json.load(open(R / "P19_FINAL_METRICS.json")); F18 = json.load(open(ROOT / "reports/v18_taskaware_jepa/P18_ISONULL_FORMAL.json"))
    ledger = {"claims": [
        {"claim": "SICS CSI1000 terminal 3.4426 vs TR index 1.2568; active CI(mo) [0.736,2.395] excludes zero", "source": "reports/v19_dissertation/P19_FINAL_METRICS.json"},
        {"claim": "SICS CSI500 terminal 1.6964 vs TR index 1.2606; active CI(mo) [-0.375,1.254] spans zero", "source": "P19_FINAL_METRICS.json"},
        {"claim": "Learning-free transparent variant 3.2251/1.9477; SICS-transparent increment CI spans zero both pools (+0.095 [-0.267,0.501] / -0.242 [-0.619,0.141])", "source": "P19_FINAL_METRICS.json"},
        {"claim": f"SICS label-permutation on current specification: p_terminal {out['1000']['p_terminal']}/{out['905']['p_terminal']} (1000/905), REAL twin bit-identical", "source": "reports/v19_dissertation/P19_SICS_NULL.json"},
        {"claim": "Latent增量 matched-row paired null: CSI500 +0.161 p=0.005 (raw; Bonferroni x6 ~0.03), CSI1000 -0.223 p=0.98; pool difference +0.384 p=0.005", "source": "reports/v18_taskaware_jepa/P18_ISONULL_FORMAL.json"},
        {"claim": "Random-encoder unmatched sensitivity: +0.083 p=0.035 (CSI500); representation-learning attribution unresolved", "source": "P18_ISONULL_FORMAL.json:905_D0R0_control"},
        {"claim": "Exposure-matched TR twin 1.5048/1.4175 (mdd -33.7%/-33.4%)", "source": "P19_FINAL_METRICS.json:EXPOSURE_TWIN_TR"},
    ], "counts": counts}
    json.dump(ledger, open(OUTDIR / "claims_ledger_v5.json", "w"), indent=1, ensure_ascii=False)
    # 4) reproducibility manifest
    files = {}
    for pat in ("src/v19_dissertation/*.js", "src/v19_dissertation/*.py", "reports/v19_dissertation/*.json", "data/v5_submission/sics_real_*.json"):
        for f in glob.glob(str(ROOT / pat)): files[str(Path(f).relative_to(ROOT))] = sha(f)[:16]
    json.dump({"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": files}, open(OUTDIR / "reproducibility_manifest_v5.json", "w"), indent=1)
    print("finalize artifacts written")
if __name__ == "__main__": main()

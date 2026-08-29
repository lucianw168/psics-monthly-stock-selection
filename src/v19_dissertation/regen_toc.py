#!/usr/bin/env python3
import json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
D = str(ROOT / "data/v19_dissertation")
heads = json.loads((Path(__file__).with_name("headings.json")).read_text(encoding="utf-8"))
pdf = sys.argv[1] if len(sys.argv) > 1 else f"{D}/Huang_TszFung_Dissertation_UCL_2026_v6.pdf"
npages = int(subprocess.run(["pdfinfo", pdf], capture_output=True, text=True, check=True).stdout.split("Pages:")[1].split()[0])
pages = []
for p in range(1, npages + 1):
    t = subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), pdf, "-"], capture_output=True, text=True, check=True).stdout
    pages.append(re.sub(r"\s+", " ", t))
start = next(p for p in range(1, npages + 1) if "List of Tables" in pages[p - 1]) + 1  # first content page after lists
h1, h2, cur, missing = {}, {}, start, []
for h in heads:
    key = re.sub(r"\s+", " ", h["t"])[:38]
    found = next((p for p in range(cur, npages + 1) if key in pages[p - 1]), None)
    if not found: missing.append(h["t"]); continue
    cur = found; logical = found - 1
    if h["lvl"] == 1: h1[h["t"]] = logical
    else: h2[f"{h['t'][0]}{len(h2)}"] = [h["t"], logical]
figs, tabs = {}, {}
for lbl, store, nums in (("Figure", figs, list(range(1, 5))),
                          ("Table", tabs, ["1a", "1b"] + list(range(2, 8)) + [f"B{i}" for i in range(1, 10)])):
    for num in nums:
        key = f"{lbl} {num}."
        found = next((p for p in range(start, npages + 1) if key in pages[p - 1]), None)
        if found: store[str(num)] = found - 1
json.dump({"h1": h1, "h2": h2, "figs": figs, "tabs": tabs}, open(f"{D}/toc_pages.json", "w"), indent=1)
print("start page", start, "missing:", missing); print({k: v for k, v in h1.items()})

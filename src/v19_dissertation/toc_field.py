#!/usr/bin/env python3
"""Wrap the static ToC lines in a real Word TOC field (begin/instr/separate ... cached lines ... end),
so Word can auto-update while the PDF shows the correct cached entries."""
import re, shutil, subprocess, sys, zipfile, os
from pathlib import Path

ROOT = Path(os.environ.get("PSICS_ROOT", Path(__file__).resolve().parents[2])).resolve()
D = str(ROOT / "data/v19_dissertation"); F = f"{D}/Huang_TszFung_Dissertation_UCL_2026.docx"
tmp = f"{D}/_tocwork"; shutil.rmtree(tmp, ignore_errors=True)
with zipfile.ZipFile(F) as z: z.extractall(tmp)
p = f"{tmp}/word/document.xml"; x = open(p, encoding="utf-8").read()
i = x.find(">Table of Contents<")
assert i > 0
# end of the heading paragraph
hp_end = x.find("</w:p>", i) + len("</w:p>")
RPR = '<w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/><w:sz w:val="22"/></w:rPr>'
begin = ('<w:p><w:r>%s<w:fldChar w:fldCharType="begin"/></w:r>'
         '<w:r>%s<w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
         '<w:r>%s<w:fldChar w:fldCharType="separate"/></w:r></w:p>') % (RPR, RPR, RPR)
# find the ToC-terminating page break after hp_end
br = x.find('<w:br w:type="page"/>', hp_end)
bp_start = x.rfind("<w:p>", hp_end, br)
if bp_start == -1: bp_start = x.rfind("<w:p ", hp_end, br)
end = '<w:p><w:r>%s<w:fldChar w:fldCharType="end"/></w:r></w:p>' % RPR
x = x[:hp_end] + begin + x[hp_end:bp_start] + end + x[bp_start:]
open(p, "w", encoding="utf-8").write(x)
out = F
os.remove(out)
subprocess.run(["zip", "-Xrq", out, "."], cwd=tmp, check=True)
shutil.rmtree(tmp)
print("TOC field injected")

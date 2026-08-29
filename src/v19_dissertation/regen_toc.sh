#!/bin/zsh
cd "${PSICS_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}/data/v19_dissertation"
rm -f toc_scan.pdf; cp Huang_TszFung_Dissertation_UCL_2026.pdf toc_scan.pdf 2>/dev/null

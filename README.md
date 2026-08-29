# PSICS Monthly Stock Selection — dissertation reproducibility package

This repository accompanies the MSc dissertation **“Monthly Stock Selection in the China Securities Index 500 and 1000: A Predictive State-Innovation Core–Satellite Strategy with an Exploratory World-Model Extension.”**

It is a code-and-evidence release for the final selected specification. It is **not** a public preregistration, a live-trading product, or a claim that the wider development history has been corrected for multiple testing.

## What is released

- the final PSICS strategy and daily execution code snapshot;
- the causal-audit and exploratory joint-embedding (JEPA-style) code snapshots;
- dissertation-building source code;
- selected aggregate JSON verdicts and publication figures;
- information-timing and data-vintage risk sensitivities for feature lags,
  constituent-snapshot collisions, corporate-action factors and official-index
  comparisons;
- the frozen strategy configuration, data dictionary, input hashes and exact software versions.

Raw or row-level market data, model files, API credentials, trade logs, governance memory, and the dissertation DOCX/PDF are deliberately excluded. The data are subject to third-party licences or research-sharing restrictions. See [DATA_ACCESS.md](DATA_ACCESS.md).

## Headline scope

The release separates three questions:

1. How did the **complete** twenty-stock historical interface perform against CSI 500 and CSI 1000 total-return buy-and-hold?
2. Did predicted state innovation add value over transparent rules controlling the same six satellite positions?
3. Did the exploratory trained representation add value over hand-crafted states and random encoders?

The aggregate artifacts document strong historical performance of the complete interface, especially in the CSI 1000. They do not establish that all economic performance is caused by machine learning. The component-matched comparisons and inferential limitations are reported with the results rather than hidden.

## Final reported evidence

The dissertation's primary public comparison is the complete PSICS interface
against the unmodified official close total-return index in each universe. Over
the 2021--2025 evaluation interval, the final corrected accounting reports:

| Universe | PSICS terminal / CAGR / MDD | Official total-return index terminal / CAGR / MDD |
|---|---|---|
| CSI 1000 | 3.443 / 28.6% / -16.7% | 1.257 / 4.8% / -45.6% |
| CSI 500 | 1.696 / 11.3% / -28.3% | 1.261 / 4.8% / -39.6% |

These are historical whole-interface results. Fourteen of twenty positions are
chosen by a transparent low-volatility core and only six satellite positions
use predicted innovation. Component-matched transparent satellite controls do
not establish a statistically confirmed machine-learning economic increment.
The 199-replicate full-retrain label permutation supports label informativeness
in the CSI 1000 at the finite Monte Carlo floor (add-one estimate 0.005) and
fails in the CSI 500; it does not correct for the wider development history.

The strongest joint timing/vintage stress test simultaneously delays explanatory
features by one trading day, uses the preceding constituent snapshot on the
fourteen collision decisions, substitutes a current-vintage effective-date
industry history, and rebuilds factor-dependent inputs with a forward-recursive
factor. It terminates at 2.592/1.768 in the CSI 1000/CSI 500. This sensitivity
does not reconstruct missing announcement timestamps or historical vendor
vintages and is not described as strict point-in-time certification.

The headline benchmark in the final dissertation is the unmodified official
close total-return index. It is not observed at the strategy's next-open fill
instant. A next-open timing series is therefore retained only as an engineered
sensitivity, while an official-index/cash portfolio at the strategy's lagged
observed equity exposure is reported as an endogenous accounting comparator,
not as a separately implementable benchmark.

## Information-time and vintage boundary

The local research archive does not contain historical publication timestamps
and immutable vendor vintages for every constituent, industry and corporate-
action record. Vendor `trade_date` is retained as a current-vintage snapshot
date, while SW2021 `in_date`/`out_date` are treated as current-vintage effective
intervals. Neither proves what was publicly knowable at every historical signal
time. The supplied
feature-lag, collision-exclusion and forward-factor experiments are stress
tests of those assumptions; they do not certify strict announcement-time PIT.

## Repository map

```text
configs/                 frozen final specification
docs/                    data dictionary and reproducibility protocol
figures/                 aggregate publication figures
results/                 selected aggregate JSON/Markdown artifacts
src/hsp_wm_v5/           PSICS state-innovation strategy snapshot
src/v11_causal_audit/    corrected daily engine and causal diagnostics
src/v18_taskaware_jepa/  exploratory predictive-state representation tests
src/shared_jepa/          shared encoder/training definitions
src/v19_dissertation/    dissertation metric and document builders
tools/                   release verification utilities
```

See [RESULT_STATUS.md](RESULT_STATUS.md) for the authority order among the
historical aggregate files and [docs/PUBLIC_PROVENANCE.md](docs/PUBLIC_PROVENANCE.md)
for the distinction between archived-run hashes and public-normalised source.

## Quick verification without licensed data

Python 3.14 is the recorded environment. Create an isolated environment and install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python tools/verify_release.py
```

The verification utility checks the release hashes, parses every JSON artifact, compiles the Python source and runs JavaScript syntax checks when Node.js is available.

It also rejects user-home absolute paths, common credential signatures,
row-level/model/document file types, symlinks and files larger than 5 MB.

## Authorised-workspace reconstruction

1. Obtain the datasets described in [DATA_ACCESS.md](DATA_ACCESS.md).
2. Recreate the relative paths in [docs/UPSTREAM_INPUT_HASHES.csv](docs/UPSTREAM_INPUT_HASHES.csv), or set `PSICS_ROOT` to a compatible research workspace.
3. Set credentials and external directories only through environment variables:

```bash
export PSICS_ROOT=/path/to/research-workspace
export TUSHARE_TOKEN='your-token'               # acquisition only
export PSICS_LHB_DIR=/path/to/lhb_daily
export PSICS_DAILY_BASIC_DIR=/path/to/daily_basic
```

4. Follow [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). The package cannot
   legally redistribute the inputs and is not a turn-key data-acquisition
   system, so reconstruction requires both authorised data and compatible
   upstream panels.

## Dissertation build

The Word builder uses the aggregate result files in `results/` and figures in `figures/`:

```bash
cd src/v19_dissertation
npm ci
export PSICS_ROOT="$(cd ../.. && pwd)"
export PSICS_UCL_BANNER=/path/to/authorised/ucl_banner.png
node main.js revision
```

The official UCL cover asset is not redistributed. The DOCX is written to `build/` and is ignored by Git. PDF conversion and visual verification require LibreOffice/Word and Poppler; see the reproducibility guide. The repository intentionally contains the builder, not a submitted dissertation copy.

## Citation

Use [CITATION.cff](CITATION.cff). When a GitHub release is available, cite the immutable release tag and commit rather than a moving branch.

## Copyright and data notice

Copyright © 2026 Tsz Fung Huang. All rights reserved. The public repository is provided for academic inspection, citation and reproducibility review; publication does not itself grant permission to reuse or redistribute the code. No rights are granted here for Tushare, China Securities Index, professor-supplied, UCL-branded or other third-party data/assets. This repository contains no trading recommendation.

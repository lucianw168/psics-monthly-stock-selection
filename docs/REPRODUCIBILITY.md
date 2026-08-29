# Reproducibility protocol

## Evidence level

This is a **computational audit package for a final selected specification**. It supports inspection of code, configuration, aggregate artifacts and hashes. A full raw-data rerun additionally requires licensed inputs not distributed here. The study was developed iteratively and was not publicly preregistered; the supplied intervals are conditional on the final specification.

## Recorded environment

- macOS on Apple Silicon
- Python 3.14.3
- Node.js 22.22.1 and npm 10.9.4
- pinned Python packages in `requirements-lock.txt`
- Node dependencies in `src/v19_dissertation/package-lock.json`

## Integrity check

Run from the repository root:

```bash
python tools/verify_release.py
```

The check must report: no missing release file, no checksum mismatch, valid JSON, successful Python compilation, and successful `node --check` when Node is installed.

It also rejects user-home absolute paths, private-key/token signatures, forbidden row-level/model/document file types, symlinks and files larger than 5 MB. The scanner deliberately permits the literal environment-variable name `TUSHARE_TOKEN` and the non-secret placeholder in `.env.example`; never replace that placeholder in a tracked file.

## Upstream layout

Set `PSICS_ROOT` to a compatible workspace containing `data/`, `reports/` and
the released `src/` layout or the original research `scripts/` layout. Recreate
the relative filenames in `UPSTREAM_INPUT_HASHES.csv`. An authorised
collaborator can compare hashes with:

```bash
cd "$PSICS_ROOT"
shasum -a 256 data/hsp_wm_v4/membership_v4_r2.parquet
```

Hash equality proves file identity, not point-in-time validity. Membership announcement timestamps and factor vintages require independent vendor records.

The dissertation-stage aggregate named
`results/v19_dissertation/P21_PIT_ROBUSTNESS.json` records one-/two-day feature
lags, constituent-snapshot exclusions, official-close and exposure-matched
comparators, and forward pre-close-factor sensitivities. “PIT” in the historical
filename denotes the risk being examined; it is not a certification of strict
announcement-time PIT. The file is aggregate evidence, not row-level data and
not a substitute for the unavailable vendor-vintage archive.

## Stage order

The historical scripts are snapshots rather than a polished workflow package. Their dependency order is:

1. `src/hsp_wm_v5/`: construct event/holder-cost features, information ladders, state-innovation predictions, portfolio selections and the dual-universe verdict.
2. `src/v11_causal_audit/`: rebuild corrected panels, replay the daily engine, estimate oracle/information maps and action-value diagnostics.
3. `src/shared_jepa/` and `src/v18_taskaware_jepa/`: train/infer the hierarchical joint-embedding representation, run breakpoint/2×2 controls, fixed-interface read-outs and paired full-retrain permutations.
4. `src/v19_dissertation/`: aggregate final metrics, make figures and build the dissertation.

The P21 helpers in `src/v19_dissertation/` implement the final information-lag,
constituent-snapshot, official-benchmark, corporate-action-factor,
current-vintage effective-industry, no-sector-gate and joint conservative
sensitivities. Their public outputs are aggregate JSON only. Provider snapshots
and the row-level rebuilt panels remain outside this repository. The joint arm
is a stress test that combines conservative conventions; it is not evidence
that the unavailable historical announcement and revision vintages have been
reconstructed.

The SW2021 helper separately audits a current-vintage effective-date response.
It records interval coverage and a deterministic overlap rule; it does not
establish historical announcement availability, and the audit alone is not a
strategy rerun under reconstructed industries.

Scripts default to the repository root but can operate in a compatible external workspace via `PSICS_ROOT`. `PSICS_PYTHON` selects a child-process interpreter. Acquisition is intentionally separate from experimentation.

The public P21 scripts resolve dependencies from either `scripts/` (archived
workspace) or `src/` (this release). The canonical-panel construction stage is
not redistributed because it is coupled to licensed raw data and sealed
holdout-management code; provide an authorised copy through
`PSICS_CANONICAL_SCRIPT`. Without it and the intermediate panels, the P21 chain
is inspectable but not turn-key runnable. Archived-run and public-normalised
source hashes are deliberately kept separate in the provenance documents.

## Determinism and statistical controls

- walk-forward refits use resolved labels only and apply purge/embargo rules;
- selected tree models average three recorded seeds;
- paired nulls refit the same machine after within-date/industry label permutation;
- 199 permutations imply a minimum add-one Monte Carlo estimate of 0.005;
- block-bootstrap sensitivity is reported for 3, 6 and 12 months where artifacts are available;
- no claim of family-wise error control is made for the full development history.

## Dissertation rebuild

Install Node dependencies in `src/v19_dissertation`, set `PSICS_UCL_BANNER` to an authorised copy of the official cover asset, and run `node main.js revision`. The generated DOCX goes to `build/`. Update the table of contents in Word after final pagination and visually inspect the PDF page by page.

## Known non-turn-key dependencies

Some scripts require intermediate panels whose upstream acquisition code or licensed source is not redistributable. Several historical result families are supplied only as aggregate JSON. The package therefore distinguishes **artifact verification** (fully available here) from **raw-data reconstruction** (credentialed and vendor-dependent). A successful `verify_release.py` run proves package integrity and source syntax; it does not prove the empirical claims or reconstruct the licensed data.

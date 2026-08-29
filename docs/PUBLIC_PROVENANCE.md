# Archived-to-public provenance

The empirical run occurred in a private licensed-data workspace. Aggregate P21
verdicts preserve hashes of the exact archived scripts and non-redistributed
inputs used there. Before publication, source copies were normalised in a
separate white-listed directory:

- private user-home roots became `PSICS_ROOT` and other environment variables;
- imports accept the public `src/` layout as well as the archived `scripts/`
  layout;
- the upstream canonical-panel builder, raw and row-level data, security lists,
  trade/pick tables, model files, institutional assets and credentials were not
  redistributed;
- membership-change security lists were redacted from public aggregate JSON,
  while counts, dates, set-change flags and hashes remain;
- the numerical aggregate values were not recomputed or edited by these public-
  packaging transformations.

`docs/PUBLIC_SOURCE_HASHES.csv` hashes the normalised public code. The
`reproducibility` object in `P21_PIT_ROBUSTNESS.json` hashes the archived code.
The difference is deliberate and disclosed, not a claim that the public files
are byte-identical to the private run.

Full raw-data reconstruction additionally requires the authorised inputs listed
in `DATA_ACCESS.md`, compatible upstream intermediate panels, and the external
canonical-panel builder supplied through `PSICS_CANONICAL_SCRIPT`. The release
therefore supports source inspection, aggregate-evidence verification and exact
file-identity checking for authorised collaborators; it does not provide a
turn-key reconstruction from public data.

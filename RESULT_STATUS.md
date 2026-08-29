# Result status

## Authoritative dissertation-stage evidence

`results/v19_dissertation/P21_PIT_ROBUSTNESS.json` is the aggregate authority
for the final information-time, benchmark, corporate-action, industry and joint
stress tests. `P21_DEVIATIONS.jsonl` records confirmed corrections. The P21
files contain aggregate values and hashes only; security identifiers in
membership-change diagnostics have been redacted while their counts and set-
change indicators are retained.

The primary reported strategy is the corrected T0 PSICS specification. The old
199-replicate label-permutation distribution transfers only to this arm because
its feature matrix, state target and selected positions are exactly matched to
the archived reference. It is **not** transferred to lagged, factor-rebuilt,
industry-rebuilt, no-gate or joint sensitivities.

## Historical/supporting evidence

P19 and P20 files, older figures and the V5/V11/V18 folders document supporting
or superseded development-stage analyses. They remain for traceability and must
not override P21 where scopes overlap. Historical filenames containing `PIT`
describe the risk audited; they do not certify strict point-in-time validity.

## Public-release transformations

The public source copies replace private absolute roots with environment
variables and resolve modules under `src/` rather than the archived `scripts/`
layout. Consequently, archived script hashes embedded in the aggregate verdict
are expected to differ from the public-normalised copies. See
`docs/PUBLIC_PROVENANCE.md` and `docs/PUBLIC_SOURCE_HASHES.csv`.

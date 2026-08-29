# Publication safety scan

Scan date: 2026-08-29

## Scope

The scan covers every file in this white-listed release directory. It does not assess the surrounding research workspace, which is intentionally outside the release.

## Results

- No GitHub personal-access token pattern, AWS key pattern, OpenAI-style secret pattern, private-key header or long bearer token was found.
- No user-home absolute path remains in the release.
- Credentialed acquisition/audit scripts read `TUSHARE_TOKEN` only from the process environment; no credential value or credential file is included.
- External licensed directories are parameterised through `PSICS_ROOT`, `PSICS_LHB_DIR` and `PSICS_DAILY_BASIC_DIR`.
- No Parquet, Arrow, pickle, model/checkpoint, log, memory, governance, DOCX, PDF, archive or raw-data file is present.
- Security-level membership-change lists and manual audit examples were removed
  from the aggregate JSON; counts, dates, set-change flags and hashes remain.
  The verifier rejects exchange-qualified security identifiers anywhere in the
  release.
- No file exceeds 5 MB. The directory is approximately 5.1 MB; the largest files are publication PNGs and aggregate result JSONs.
- Python abstract-syntax parsing and JavaScript syntax checking passed for every released source file.
- `npm audit` reports zero known vulnerabilities for the locked dissertation-builder dependencies.
- A clean `npm ci` followed by the DOCX build completed successfully when an authorised external UCL banner was supplied. Generated `node_modules/` and `build/` artifacts were deleted after the test.

## Residual publication considerations

- Aggregate results may disclose derived research findings but not row-level observations.
- Third-party data and branded assets remain excluded. The repository itself is published under an all-rights-reserved notice; no licence to copy, modify or redistribute its code is granted by publication.
- The historical scripts are research snapshots and require licensed intermediate inputs for a full rerun; this is disclosed prominently rather than represented as turn-key raw reproduction.

On this basis, the directory is suitable for a **public code-and-aggregate-evidence repository**, subject to the author's final review of dissertation-specific wording and institutional AI-disclosure policy.

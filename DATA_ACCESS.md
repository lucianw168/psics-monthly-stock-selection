# Data access, licences and information timing

## Why the data are not in this repository

The research uses licensed/vendor data and professor-supplied research data. Redistribution rights were not established, so this release provides code, schemas, hashes and aggregate results only. Users must obtain equivalent data under their own licences.

## Sources and required access

| Data family | Source used | Typical contents | Redistribution |
|---|---|---|---|
| CSI 500/1000 membership and weights | Tushare/CSI-derived interface | constituent code, weight and vendor snapshot `trade_date`; announcement timestamp not archived | not included |
| Raw daily market data | licensed local archive/Tushare | raw OHLC, volume, amount, suspension and price-limit fields | not included |
| Adjustment factors | AKShare/Sina current-vintage extract, independently compared with Baostock returns | daily cumulative `hfq` (post-adjusted) factor | not included |
| Official pre-close sensitivity input | Baostock unadjusted daily response; Tushare `daily.pre_close` for unresolved pairs | day-level pre-close used in the forward-recursive factor; retrieved from a current response, not a vintage archive | not included |
| Order-size money flow | professor-supplied/local archive | small/medium/large/extra-large inflow and outflow | not included |
| Dragon–Tiger List | exchange disclosures via local archive | stock-day abnormal-trading net amounts and appearances | not included |
| Holder-cost distribution | Tushare `cyq_perf` | winner rate and cost percentiles | not included |
| Sector classification | local licensed mapping plus a current-vintage Tushare SW2021 interval audit | stock-to-Shenwan-L1 mapping and vendor `in_date`/`out_date`; historical announcements/vintages not archived | not included |
| CSI total-return series | China Securities Index/licensed interface | daily official close total-return index | not included |

## Availability conventions used by the code snapshot

These are research assumptions that must be checked against the user's own vendor timestamps:

- Daily OHLC, volume and money-flow values are treated by the primary
  specification as available after the relevant market close and are acted on
  no earlier than the next fillable open. The archive does not retain a row-
  level publication timestamp for every input.
- Exchange abnormal-trading disclosures and holder-cost observations are also
  used under an after-close availability convention. Where the actual
  publication timestamp is unavailable, the one-/two-trading-day joint lag is
  a sensitivity rather than proof that the primary timestamp is correct.
- Membership snapshots are applied from the vendor `trade_date`. The local
  archive did not preserve a separate announcement timestamp or historical API
  vintage. Conditional exclusions of collision months test sensitivity only;
  they do not create a continuous counterfactual portfolio or reconstruct the
  missing announcement-time information set.
- The archived adjustment factor was retrieved on 14 July 2026 through
  AKShare/Sina. It is a current-vintage cumulative `hfq` adjustment
  snapshot, not evidence of what a vendor displayed on every historical date.
  Raw exchange opens and limit/suspension flags govern fillability; a
  factor-normalised price/share unit is used for return continuity and cash/NAV
  accounting. The forward-recursion sensitivity constructs one continuous
  factor per security as `F(t) = F(t-1) * raw_close(t-1) /
  official_pre_close(t)`, without resetting at arbitrary source-segment
  boundaries, and reruns both the frozen ledger and the price-derived feature
  pipeline. The `pre_close` values are themselves retrieved from a current
  Baostock/Tushare response; the recursion prevents future corporate actions
  entering earlier arithmetic but does not create a historical vendor-vintage
  archive.
- The SW2021 interval audit freezes the provider response at the documented
  query time and resolves active intervals using `in_date`/`out_date`. These are
  current-vintage effective-date records. The audit has no historical
  announcement timestamp, cannot detect later corrections to old intervals,
  and by itself does not rerun or validate the sector gate. A conservative
  sensitivity uses the prior trading day's resolved class and retains
  uncovered securities in `UNKNOWN`; it must not be called strict PIT.
- The official close total-return index is the primary public benchmark. Any
  next-open total-return series is an engineered timing proxy, not an official
  investable open index. The exposure-matched index/cash twin uses the
  strategy's lagged realised equity share and is an accounting comparator, not
  an independent trading rule. These benchmark series are used for ex-post
  evaluation and are not inputs to stock selection.
- Published endpoint update times are service conventions, not row-level
  historical timestamps. None of these sensitivities certifies every source's
  historical vintage.

The final dissertation reports these assumptions; they should not be interpreted as a guarantee of point-in-time validity for a different data vendor.

## Credentials

Never put credentials in source files. Credentialed acquisition and audit
scripts read `TUSHARE_TOKEN` only from the process environment. External local
paths are configured through `PSICS_LHB_DIR`, `PSICS_DAILY_BASIC_DIR` and
`PSICS_ROOT`.

## Integrity

Hashes of the non-redistributed upstream files used in the archived run are listed in `docs/UPSTREAM_INPUT_HASHES.csv`. They verify exact identity for an authorised recipient who already has the files; they do not grant data access.

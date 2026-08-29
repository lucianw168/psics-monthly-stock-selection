# Data dictionary

The exact column sets evolve across stages. This document describes the stable semantic contracts used by the released scripts.

## Core panels

| Object | Grain | Required semantic fields |
|---|---|---|
| membership | stock × trading day | `code`, `signal_date`, CSI-500/CSI-1000 member flags and optional index weight expanded from a current-vintage vendor snapshot; the separate announcement timestamp is not present |
| execution day | stock × trading day | raw OHLC, current-vintage adjustment factor or factor-normalised valuation prices, suspension, price-limit band, locked-limit flags, amount and source/coverage metadata |
| stock state | stock × weekly anchor | eight semantic state scores, missingness masks, pool and industry identifiers |
| sector state | industry × weekly anchor × pool | current-vintage effective-date industry identifier (or `UNKNOWN`), trend, acceleration, breadth, ignition/accumulation share, diffusion, crowding, overheat and downside-risk states |
| market state | weekly anchor × pool | trend, breadth, price-limit diffusion, volatility, drawdown, liquidity and dispersion states |
| label panel | stock × weekly anchor × horizon | H5/H10/H20 returns, relative returns, MFE, MAE, barrier-first status, censoring/fillability and state innovation |

## F5 perception blocks

The released model consumes a 71-column engineered feature set grouped as:

1. eight stock semantic states: relative strength, accumulation, ignition, expansion, overheating, distribution, liquidity and path risk;
2. price/volume/order-flow levels, ranks, slopes and acceleration over 5/10/20/60-day windows;
3. price-limit ecology: first boards, consecutive boards, sealed boards and failed-board frequency;
4. Dragon–Tiger List net flow, appearances and recency;
5. holder-cost distribution: winner rate, percentile-band width, price-to-cost location and cost migration;
6. sector and market context plus explicit missingness masks.

Continuous variables are transformed to within-date cross-sectional ranks before model fitting. Missingness indicators must be preserved; silent row dropping changes the investable universe.

## Representation panels

| Field family | Meaning |
|---|---|
| observed stock embedding | temporal-convolutional encoding of a 60-day stock window |
| sector embedding | pooled member encoding plus sector sequence context |
| market embedding | pool-level sequence context |
| predicted future stock latent | one-step prediction for +5/+10/+15/+20 trading-day horizons |
| task-aware outputs | auxiliary barrier probability, return quantiles and excursion/event-time estimates |

## Portfolio and ledger outputs

| Field | Meaning |
|---|---|
| `signal_date` | month-end information cut-off |
| `trade_date` | next eligible execution date |
| `code` | exchange-qualified security identifier |
| `role` | low-volatility core, model satellite or deterministic fallback |
| `target_weight` | intended portfolio weight before fillability constraints |
| `cash`, `shares`, `nav` | daily accounting state in a factor-normalised unit; raw exchange opens determine fillability and are retained in the trade ledger |
| `exit_reason` | profit target, monthly rebalance or terminal liquidation |

The primary book holds 20 names: 14 transparent low-volatility core positions and six satellite positions. The sector gate admits four industries; the profit target is a close-confirmed +10%, sold at the next fillable open. No stop-loss is implemented in the final primary specification.

The adjusted-unit convention is algebraically intended to preserve raw-open
economic notionals across corporate actions; it is not a claim that a
back-adjusted historical price was directly tradable. The engine does not model
round lots, market impact or intraday slippage beyond the stated transaction
cost and fillability rules.

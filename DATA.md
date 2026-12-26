# Data: UK tender bid counts, Find a Tender OCDS

Pulled 23 December 2026. Source: Open Contracting Data Registry, publication 41
(Find a Tender Service), yearly JSONL archives,
`data.open-contracting.org/en/publication/41/download?name=<year>.jsonl.gz`,
Open Government Licence v3.0. Files kept in `bulk/` (2021-2026, 229 MB gzipped).

## What the corpus contains

223,865 compiled releases, 2021-01 to 2026-12. Each record is a compiled release:
one row per procurement, carrying the tender block, the award block and (when the
buyer published it) a `bids.statistics` block.

| Year | Releases | Lot rows built | Lot rows with a bid count |
|---|---|---|---|
| 2021 | 21,587 | 19,617 | 17,004 |
| 2022 | 24,359 | 21,842 | 19,262 |
| 2023 | 23,886 | 22,112 | 19,233 |
| 2024 | 25,569 | 25,108 | 22,229 |
| 2025 | 50,088 | 43,554 | 21,678 |
| 2026 | 78,376 | 71,606 | 28,705 |

**128,111 labelled lots from 94,003 distinct procurements.** 62.8% of lot rows that
carry an award also carry a bid count. (The research note's 90.5% figure came from
a sample of recent award-stage API releases; across the full six years and the
compiled records it is 62.8%, and that is the number to quote.)

## The label

`bid_count` = `bids.statistics[measure='bids'].value`, matched to its lot through
`relatedLot`. 128,039 of the 128,111 labels are lot-level; 72 are tender-level and
belong to single-lot procurements.

- median 3, p75 7, p90 15, p95 21, p99 46, p99.9 245
- 0.27% of lots report more than 100 bids; 0.009% more than 1,000
- 10 lots report impossible values (up to 10,000,000 bids) - data errors, to be
  dropped under an explicit rule in the feature build, not silently clipped
- single-bid share by year: 28.7%, 31.5%, 25.1%, 30.6%, 35.3%, 31.3%

## Regime and method mix (why the model needs a flag)

- legal basis: `CELEX:32014L0024` (the 2015 regulations) 119,953 rows;
  `UKPGA:2023/54` (Procurement Act 2023, live from 24 Feb 2025) 79,087 rows
- procedure: open 99,831, limited 42,703, direct 31,370, selective 19,873
- category: services 109,226, goods 27,992, works 13,107
- a value is published in only 32.9% of lot rows, and missingness is not random

## Files

- `build_labels.py` - streams the archives, writes `labels.parquet`
- `labels.parquet` - one row per lot: identifiers, tender fields, award fields, `bid_count`
- `inspect_bulk.py` - structure and coverage counts (kept for reproducibility)

## Known gaps

- The 2026 archive is a registry snapshot; releases updated after the snapshot are
  missing. The live API carries a two-minute rate limit, so the last weeks are
  topped up separately before any model is fitted.
- `bids.statistics` is buyer-reported. A buyer can under-report, and the bid count
  for a framework call-off is not the same quantity as for an open procedure.
- Compiled releases reflect the state at compilation, so a tender field can in
  principle have been edited after the deadline. The leakage audit compares a
  sample against the tender-stage API release for the same procurement.

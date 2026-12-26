# Feature table and leakage audit

`features.py` builds `features.parquet`: 128,100 labelled lots, 31 features, split
temporally. Every feature below is marked with the OCDS field it comes from and why it
existed before the bid deadline. Award-stage fields are not in the feature set.

| Feature | Source field | Known at publication? | Why |
|---|---|---|---|
| `cpv2`, `cpv3`, `cpv5`, `has_cpv` | `tender.classification.id`, `tender.lots[].classification.id` | yes | part of the notice itself |
| `category` | `tender.mainProcurementCategory` | yes | notice field |
| `method` | `tender.procurementMethod` | yes | notice field |
| `regime_pa2023` | `tender.legalBasis` | yes | notice field; flags the 24 Feb 2025 regime change |
| `value`, `log_value`, `value_missing` | `tender.lots[].value.amount`, `tender.value.amount` | yes when published (32.9% of lots) | notice field; missingness is itself informative and is flagged, not imputed |
| `n_lots` | `tender.lots` | yes | notice structure |
| `n_items` | `tender.lots[].items` | yes | notice structure; may be amended before deadline, see caveat below |
| `n_docs` | `tender.documents` | yes | count only; documents are published with the notice |
| `desc_len`, `title_len` | `tender.description`, `tender.title` | yes | text length, not content |
| `tender_days` | `tender.tenderPeriod.startDate` / `endDate` | yes | the deadline window is published |
| `month`, `quarter` | `release.date` | yes | calendar |
| `buyer_id`, `buyer_freq` | `buyer.id` | yes | notice field; frequency is over the whole corpus and is not target-derived |
| `buyer_hist_median`, `cpv_hist_median` | computed from **training window only** | yes | target encoding restricted to rows before the split cut, so no test-period information enters |
| `kw_*` | keyword match on `tender.title` + `tender.classification.description` | yes | text of the notice |
| **excluded** | `awards[]`, `bids.statistics`, `tender.status`, supplier names | no | post-award; the label and the analysis only |

## Split

Temporal, computed before any target encoding:

| Split | Rows | Dates |
|---|---|---|
| train | 87,806 | 2021-01-01 to 2025-06-27 |
| valid | 17,780 | 2025-06-30 to 2026-03-30 |
| test | 22,514 | 2026-03-31 to 2026-12-17 |

`test_rows_after_train_cut = 0`: no test row predates the training cut. Lots of one
procurement stay in one split because the split is by release date and a procurement's
lots share a release; this is asserted in the CI test.

## Outlier rule

11 lots (0.009%) report more than 1,000 bids, up to 10,000,000. They are dropped, not
clipped, and the count is printed by `features.py`. They are buyer data-entry errors or
framework supplier lists, and leaving them in makes the deviance meaningless.

## Caveat the leakage audit still owes

Compiled releases reflect the state at compilation. `n_items`, `n_docs` and the
description could in principle have been amended after the deadline. The audit step
compares a sample of 200 procurements against their tender-stage API release and drops
any feature that differs. That check is not yet run; until it is, treat those three
columns as provisional.

## A train/serve skew that was caught and removed

Compiled releases carry no publication date: the release `date` is the last update, which for
an award-stage record is usually the award date (the median gap between `tenderPeriod.endDate`
and the release date is minus 121 days). So a "deadline window" feature cannot be computed on
the historical corpus at all: it came out as -1 for every row.

The forward log scores tender-stage notices, where the release date *is* the publication date,
so the same feature would have been meaningful and varying at serving time while being constant
in training. That is a train/serve skew, and the model would have had no basis for using it.
`tender_days` is therefore dropped from the feature set rather than trusted. Removing it moved
the later-window error by 0.0014, which confirms it was carrying nothing.

The temporal split is likewise by last-update date, not by publication date. For award records
that is close to the award date, so the split is still strictly later in time; the label and the
split do not depend on the publication date being known.

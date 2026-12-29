# How crowded will this UK tender be?

A forecast of the number of bids a UK public tender will attract, made from the notice
alone at the moment it is published. Built on Find a Tender OCDS data under the Open
Government Licence v3.0.

## Why this target

A win-probability model cannot be built from this data: UK award notices name the winner
only, with no losing bidders (Contracts Finder publishes no bidder list at all; Find a
Tender publishes a bid count, not a bidder list). What *is* published, in 62.8% of
award-bearing lots, is how many bids each lot drew. That is the label.

The question a supplier actually faces at publication is not "will I win" but "is this a
two-bidder job or a forty-bidder job", because that decides whether the effort is worth it.

## Results on a strictly later window (2026-03-31 to 2026-12-17, 22,514 lots)

| Model | MAE of log1p(bids) | Poisson deviance |
|---|---|---|
| global median | 0.7096 | 22.565 |
| buyer history median | 0.6589 | 21.662 |
| CPV-category median | 0.6294 | 22.428 |
| BidDue-style keyword heuristic | 0.6298 | 22.428 |
| LightGBM, Poisson objective | 0.6421 | **14.825** |
| **LightGBM, quantile 0.5 (shipped, history frozen at the cut)** | **0.4937** | **16.284** |

- 21.6% lower error than the strongest of these baselines (0.4937 against 0.6294), measured the
  way the shipped forecaster runs. An earlier README said 0.4520; that number used history the
  forecaster never had, so it is retired. `RESULTS.md` shows both numbers and why the worse one
  is the honest one.
- On the population a supplier actually bids on, open and selective procedures, the model is
  weaker than the headline: MAE of log-bids 0.6166 against 0.7329 for the best baseline, a 15.9%
  gain. The headline is pulled down by limited-procedure notices, where it scores 0.1837.
- the low-competition flag, measured on both populations, because the difference matters:

  | Population | Lots | Base rate, 2 bids or fewer | Flagged decile | Top 5% by P(single), exactly one |
  |---|---|---|---|---|
  | all procedures | 22,514 | 40.3% | 94.3% | 93.2% |
  | open and selective only | 16,114 | 22.6% | **43.1%** | 31.6% |

  The 94.3% headline is real but it is mostly selecting limited-procedure notices, which the
  forward log never contains. On the notices a supplier actually sees, the flag raises the odds
  of a two-bidder job from 22.6% to 43.1%. That is a useful lift, and it is not 94%.
- P(single bid): Brier 0.1068 against 0.2107 for the base rate; ten-bin reliability curve in
  `reliability_test.csv`, worst bin off by 0.069.
- 10-90 prediction interval: 69.7% coverage on validation, 66.8% on the later window, against a
  nominal 80. Under-covered, and stated rather than patched.

## What is honest to say about it

- The error is not uniform, and the reason is not the one I first assumed. CPV is missing from
  54% of later-window notices, but a text imputer recovers the category from the title with 97%
  top-1 accuracy, and adding it back changes the forecast by 0.002. The real split is procedure
  type: limited and direct awards score 0.16 to 0.22 MAE, open competitions 0.55. The model is
  accurate where procurement is formulaic and uncertain where competition is genuinely open.
  `RESULTS.md` has the correction and the numbers.
- 11 lots report more than 1,000 bids (up to 10,000,000). They are dropped under a stated rule.
- The forward log is new: it earns its keep over the coming weeks, not today.

## Reproduce

```
python3 build_labels.py      # streams the registry archives into labels.parquet
python3 features.py          # leakage-audited features and the temporal split
python3 features_history.py  # expanding, strictly-past history features
python3 train_final.py       # fits the shipped quantile models and the classifier
python3 intervals.py         # interval coverage and the reliability curve
python3 slices.py            # writes SLICES.md
python3 forecast.py --ocid ocds-h6vhtk-07d8fb
```

`FEATURES.md` is the leakage audit: every column mapped to its OCDS field with the reason it
existed before the deadline. `DATA.md` is the corpus and its coverage. `RESULTS.md` is the
full results log, including the things that did not work.

## Forward prediction log

`forward_log.py` scores live notices and writes a timestamped record with a SHA-256 sidecar,
so a forecast cannot be edited after the award. `grade_log.py` fills in the actual bid count
once the award is published and reports error on graded rows only.


## What is in this repository, and what is not

Committed: every script, the documents (README, DATA, FEATURES, RESULTS, SLICES, PLAN), the
tests, the forward-log forecasts with their hashes, the reliability table, `metrics.json` with
the headline numbers, and a 5,000-row sample of each derived table in `data_samples/` so the
pipeline can be smoke-tested without a download.

Not committed, and why: the full derived tables (`labels.parquet` 16 MB,
`features.parquet` 6 MB, `features_hist.parquet` 8 MB), the fitted models (26 MB), and the raw
registry archives (229 MB). None of them is a source; all of them are rebuilt from the public
registry by the scripts below, in about four minutes plus the download.

```
python3 build_labels.py      # streams the OGL registry archives into labels.parquet
python3 features.py          # leakage-audited features and the temporal split
python3 features_history.py  # expanding, strictly-past history features
python3 train_final.py       # fits the shipped quantile models and the classifier
python3 intervals.py         # interval coverage and the reliability curve
python3 slices.py            # writes SLICES.md
python3 -m unittest discover -s tests -v
```

`metrics.json` records the numbers those runs produced, with the date, so a reader can compare
their rebuild against it rather than against a memory of a blog post.

## Limits

- **The decision flag is much weaker on the notices a supplier sees.** Measured above: 43.1% of
  flagged open and selective lots drew two bids or fewer, against a 22.6% base rate. The 94.3%
  figure is dominated by limited-procedure notices, which never appear in the forward log.
- **The interval is under-covered**: 66.8% of later-window counts fall inside a nominal 80%
  interval. It is wider than before (9.2 bids at the median) and still too narrow.
- **The shipped history table is stale by design.** It is frozen at the cut (June 2025), which is
  what makes the evaluation honest, but by the corpus end it is eighteen months old. Refreshing
  it at each run would probably recover part of the 0.04 difference between 0.4937 and the
  expanding-history 0.4520. That has not been measured, so it is not claimed.
- **The forward log now names its model.** Rows carry `model`, `model_sha256`, `history_mode` and
  a schema number. The two December 23 runs predate that and cannot be attributed to a model
  file; the December 29 run can. Grading should use schema 2 rows only.
- **No model file is committed**, so `forecast.py` and `grade_log.py` need `train_final.py` run
  first. That is a four-minute rebuild, not a download.

## Data, licence and attribution

Contains public sector information licensed under the **Open Government Licence v3.0**, from
the Find a Tender Service and the Open Contracting Data Registry (publication 41). The OGL
permits commercial and non-commercial reuse with attribution; this section is that attribution.

The code is MIT licensed, see `LICENSE`.

Bid counts are buyer-reported and are published by the buyer, not by this project. The model
forecasts them; it does not create or correct them.

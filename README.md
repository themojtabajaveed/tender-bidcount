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
| **LightGBM, quantile 0.5 (shipped)** | **0.4520** | 18.9 |

- 28% lower error than the strongest of these baselines (0.4520 against 0.6294). This is a
  hold-out score, not a live forecast score; see Limits.
- of the lots it flags as low-competition (bottom 10% by predicted median), **95.2% actually
  drew two bids or fewer**, against a base rate of 40.3%. Most flagged lots are
  limited-procedure notices, which the forward log does not contain; see Limits. The top 5%
  by P(single bid) drew exactly one bid 98.5% of the time.
- P(single bid): Brier 0.0970 against 0.2107 for the base rate; ten-bin reliability curve in
  `reliability_test.csv`, worst bin off by 0.035.
- 10-90 prediction interval: 81.0% coverage on validation, 73.9% on the later window. It is
  under-covered where the data changed, and that is stated rather than patched.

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

- The 0.4520 is not a live forecast score. On the later window, the expanding history in
  `features_history.py` includes the bid counts of earlier later-window lots, while
  `forecast.py` and `forward_log.py` only get the history that `train_final.py` saves from the
  training rows. A live-comparable figure needs the later window rescored with history frozen
  at the cut, the way `forecast.py` sees it.
- The 95.2% low-competition figure mostly selects limited-procedure notices, where the model
  predicts a median of one bid (`SLICES.md`). The forward log, which holds the notices a
  supplier would actually see, has 123 open, 42 selective and 12 unknown lots and no limited
  ones. The figure also comes from `evaluate_decisions.py`, which fits its own model without
  the history features, not the shipped one. How the flag does on open and selective notices
  is not measured yet.
- The two forward-log runs in `forecasts/`, both from 23 Dec 2026, score the same 176 lots
  with the same inputs, and the median forecast differs on 166 of them, yet both are labelled
  `median-quantile0.5 v1`. `forward_log.py` loads `models/median.txt` while `forecast.py`
  loads `models/q50.txt`, and neither model is committed, so the label alone does not say
  which model scored a row. Grading these runs needs one median model and its file hash
  written into every row.

## Data, licence and attribution

Contains public sector information licensed under the **Open Government Licence v3.0**, from
the Find a Tender Service and the Open Contracting Data Registry (publication 41). The OGL
permits commercial and non-commercial reuse with attribution; this section is that attribution.

The code is MIT licensed, see `LICENSE`.

Bid counts are buyer-reported and are published by the buyer, not by this project. The model
forecasts them; it does not create or correct them.

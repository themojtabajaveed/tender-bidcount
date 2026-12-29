# Results: baselines and a first count model

Scored on the later window only. `mae_log` is mean absolute error on log1p(bids);
`poisson_dev` is the Poisson deviance, which is dominated by the heavy tail.

## MAE on log-bids (lower is better)

| Model | valid | test |
|---|---|---|
| global median | 0.7031 | 0.7096 |
| buyer history median | 0.5604 | 0.6589 |
| CPV history median | **0.5428** | **0.6294** |
| keyword heuristic | 0.5431 | 0.6298 |
| LightGBM Poisson | 0.5829 | 0.6421 |
| **LightGBM quantile-0.5 on log target** | **0.4693** | **0.5621** |

## Poisson deviance (lower is better)

| Model | valid | test |
|---|---|---|
| global median | 19.201 | 22.565 |
| buyer history median | 16.880 | 21.662 |
| CPV history median | 17.122 | 22.428 |
| LightGBM Poisson | **10.790** | **14.825** |
| LightGBM quantile-0.5 on log target | 14.298 | 19.029 |

## Reading it honestly

The first model (Poisson objective) wins on deviance by a wide margin (14.8 against
22.4 for the best baseline) and loses on MAE of log-bids (0.642 against 0.629 for the
CPV-category median). That is not a rounding error: a median-oriented metric weights
every lot equally, and the category median is hard to beat there.

So the second model targets the median directly (quantile 0.5 on the log target).
It beats every baseline on MAE of log-bids: 0.4693 against 0.5428 on validation and
0.5621 against 0.6294 on the later window, a 10.7 percent improvement. It gives up
deviance in exchange (19.0 against 14.8), which is expected: the quantile objective
does not chase the tail.

Both are kept. The median model answers "how big is the field, typically", the Poisson
model answers "how much mass is in the tail", and P(single bid) comes from the
classifier. A single number would hide that trade-off.

Still owed for this milestone: top-decile precision on low-competition lots (the
decision-relevant metric), the reliability curve, and the slice report.

## Calibration for P(single bid)

| Split | Brier (model) | Brier (base rate) | Actual rate | Mean predicted |
|---|---|---|---|---|
| valid | 0.1151 | 0.2251 | 0.301 | 0.341 |
| test | 0.1188 | 0.2107 | 0.301 | 0.300 |

The probability model beats the base rate by a wide margin and its mean prediction
lands on the actual rate. A reliability curve is still owed.

## Top features

`cpv5` (667 splits), `buyer_hist_median` (388), `buyer_freq` (384), `value` (384),
`desc_len` (369), `cpv3` (358), `month` (323). Buyer identity and category detail carry
most of the signal, which matches the domain: the same buyer running the same kind of
competition draws a similar field every time.

## The finding that changes the feature set: CPV disappears in the later window

CPV (the category code) is missing from 0.3% of training rows, 30.9% of validation rows
and **54.1% of the later window**, and it is missing everywhere in the record: no
classification on the tender, none on the lots, none on the items. This is a data-quality
change in Find a Tender releases after the Procurement Act, not an extraction bug
(checked on 64,296 records in the 2026 archive).

Consequences, measured:

| Feature set (median objective) | valid MAE-log | test MAE-log | test, CPV present | test, CPV absent |
|---|---|---|---|---|
| all numeric features including CPV | 0.4693 | 0.5621 | - | - |
| numeric without CPV | 0.5021 | 0.6030 | 0.4845 | 0.7037 |
| numeric without CPV + TF-IDF on title and description | 0.5061 | 0.6063 | 0.4906 | 0.7045 |

Text does not recover what CPV carries: TF-IDF on the title and description changed the
later-window error by +0.003, inside noise. On rows without CPV the error is 0.70, against
0.48 where CPV is present.

That is the honest state of the model and it matters for the product: after February 2025
a forecast that leans on category codes will be blind on half the notices. Next moves, in
order: buyer-identity and buyer-history features made stronger (they are the only signal
that survives the change), a title-embedding feature tried in place of TF-IDF, and an
explicit "CPV absent" mode reported as its own slice rather than averaged away.

## Adding strictly-past history features (buyer and CPV3)

Every history feature is computed with an expanding window over rows with an earlier
release date, so no future information enters training or test.

| Median model | valid MAE-log | test MAE-log | test deviance | test CPV present | test CPV absent |
|---|---|---|---|---|---|
| before history features | 0.4693 | 0.5621 | 19.029 | 0.4845 | 0.7037 |
| with expanding buyer + CPV history | 0.4659 | 0.5599 | 18.135 | 0.3905 | 0.7037 |

Where CPV exists the error drops from 0.48 to 0.39, which is a real gain. Where CPV is
absent nothing moves: 0.7037 either way. Buyer history and category history are not a
substitute for the category code on those rows. That is the open problem, and it is
stated as the model's main limitation rather than tuned around.


## Final shipped models: intervals and calibration

Refit on everything before the test window (train plus validation, 105,586 lots), then
scored once on the later window.

| Metric | Validation | Later window |
|---|---|---|
| median model, MAE of log-bids | 0.3590 | **0.4520** |
| 10-90 interval coverage (target 0.80) | 0.809 | 0.738 |
| median interval width, bids | 7.1 | 8.8 |

The later window is under-covered: 73.8 percent of actual counts fall inside a nominal
80 percent interval. The interval is honest about the model's uncertainty on the training
period and too narrow on the period that changed regime and lost CPV. Reported, not
patched with a fudge factor.

Calibration of P(single bid) on the later window: Brier 0.0968, mean absolute gap between
predicted and observed rate across ten bins 0.017, worst bin 0.034. The full curve is in
`reliability_test.csv`.

Against the strongest baseline (CPV-category median, 0.6294 MAE of log-bids), the shipped
median model improves error by 28 percent on the later window.

## Serving

`forecast.py --ocid ocds-h6vhtk-07d8fb` fetches the live notice, featurises it with the
same code as the corpus, and returns the median, the 10-90 interval and P(single bid) for
every lot. One API call, under two seconds, offline model.


## Dropped feature: deadline window

`tender_days` is constant (-1) in the historical corpus because compiled releases carry no
publication date, and it varies at serving time because the forward log uses tender-stage
notices. That is a train/serve skew, so it is dropped. Cost of dropping it: 0.0014 of MAE on
the later window, i.e. it was carrying nothing.


## The decision metric the product actually needs

On the later window, base rates: 40.3% of lots drew two bids or fewer, 30.2% drew exactly one.

| Selection | Lots | Drew <=2 bids | Drew exactly 1 | Lift over base rate |
|---|---|---|---|---|
| bottom 5% by predicted median | 1,813 | 94.0% | 91.5% | 2.3x |
| bottom 10% by predicted median | 2,267 | 95.2% | 93.2% | 2.4x |
| bottom 20% by predicted median | 4,503 | 93.6% | 90.8% | 2.3x |
| top 5% by P(single bid) | 1,126 | - | 98.5% | - |

That is the number a bidder acts on: when the model says a lot will draw two bids or fewer,
it is right 95 times in 100, against a base rate of 40. It is also the honest way to state the
model's value, because the median prediction alone (3 bids) is not what changes a decision.

## Correction: CPV missingness is a marker, not the cause

Earlier in this file I wrote that the missing category code was the model's main limitation.
That was wrong, and the experiment that disproved it is worth keeping.

A text-to-category imputer (TF-IDF on title and description, linear classifier) predicts the
CPV division from the notice text with **97.0% top-1 and 99.0% top-3 accuracy** on the rows
where the code exists. So the code is almost fully recoverable from text. Feeding the imputed
code back in as a feature moved the later-window error from 0.4336 to 0.4314, and the
CPV-absent slice from 0.5391 to 0.5348. Nothing. The code was never the constraint.

What the slice actually contains:

| Group | n | MAE | median actual bids | median predicted |
|---|---|---|---|---|
| CPV present, no value published | 7,206 | **0.218** | 1 | 1.0 |
| CPV present, value published | 3,129 | 0.594 | 5 | 3.8 |
| CPV absent | 12,179 | 0.554 | 5 | 4.7 |

By procedure, the pattern is the same with or without CPV: open procedures score 0.545 with
CPV and 0.573 without; limited procedures score 0.161 with CPV and 0.308 without. Direct and
limited awards publish a category code and little else; open competitions publish documents and
value and often no code, and their field size genuinely varies more.

So the honest statement is: **the model is accurate where procurement is formulaic and uncertain
where competition is open, and that is a property of the data, not a defect the model can be
trained out of.** CPV missingness is a proxy for procedure type, which is already a feature.

Also disproved in the same pass: training only inside the post-Procurement-Act regime (from
24 Feb 2025) instead of on all history made things slightly worse, 0.4453 against 0.4366 overall
and 0.5507 against 0.5451 on the absent slice. More data beat regime purity.

## The production number: history frozen at the cut

Everything above measured the model with **expanding** history features: a row sees every earlier
row, including earlier rows inside the test window. The shipped forecaster does not do that. It
carries a static history table built on the training period (`models/history.pkl`), so at serving
time a buyer's history is frozen at the cut. Training on expanding features and serving frozen
ones is a mismatch, and the 0.4520 headline was measured on the wrong side of it.

Fixed properly: `make_frozen_features.py` replaces every history column with the static
train-only lookup, `train_final.py` retrains on that table, and training, evaluation and serving
now see identical semantics. `experiment_frozen_history.py` keeps the two intermediate numbers.

| Model, later window | MAE of log-bids | Poisson deviance |
|---|---|---|
| expanding history (what was published before) | 0.4520 | 18.9 |
| shipped model, frozen history (mismatched) | 0.5505 | 18.4 |
| **frozen-trained, frozen-served (production)** | **0.4937** | **16.284** |

Against the strongest baseline (CPV-category median, 0.6294) the production model is still
21.6 percent better, not 28 percent. The 0.4520 number was real for the model it described, but
it was not the model the forecaster runs, so it is retired from the README.

Costs of the honest version, all measured:

| Metric | Expanding (old headline) | Frozen (production) |
|---|---|---|
| MAE of log-bids, later window | 0.4520 | 0.4937 |
| 10-90 interval coverage, test | 0.738 | **0.668** |
| median interval width, bids | 8.7 | 9.2 |
| Brier for P(single bid) | 0.0970 | **0.1068** |
| worst reliability bin | 0.034 | 0.069 |
| flagged low-competition decile drew <=2 bids | 0.952 | 0.943 |
| top 5% by P(single) drew exactly one | 0.985 | 0.932 |

The interval now covers 66.8 percent against a nominal 80, so it is more under-covered than
before and says so. Calibration is still well ahead of the base rate (Brier 0.1068 against
0.2107) and the decision claim survives almost intact: 94.3 percent of flagged lots drew two
bids or fewer, against a 40.3 percent base rate.

One known, unmeasured gap remains: the shipped history table stops at the cut (June 2025), so by
the corpus end it is about eighteen months stale. Refreshing it at each run would recover some of
the 0.04 difference, but that improvement has not been measured, so it is not claimed. The next
honest step is to score a run with the table refreshed to the run date and report that number
separately.

## Who the flag actually selects, and the population that matters

The 94.3% low-competition figure is real, and it is also mostly a statement about limited-procedure
notices, which never appear in the forward log. Split by population, with the shipped model on the
frozen-history table:

| Population | Lots | MAE of log-bids | Base rate, <=2 bids | Flagged decile | Top 5% by P(single), exactly one |
|---|---|---|---|---|---|
| all procedures | 22,514 | 0.4937 | 40.3% | 94.3% | 93.2% |
| open and selective | 16,114 | 0.6166 | 22.6% | **43.1%** | 31.6% |
| limited | 6,388 | 0.1837 | 84.7% | - | - |

Baselines on the open-and-selective population, same rows: CPV-category median 0.7329, global
median 0.7431, buyer-history median 0.7524. So the model is 15.9% better than the best baseline
there, not 21.6%, and the flag takes a two-bidder job from a 22.6% base rate to 43.1%.

That is the number to put in front of a supplier, and it is the one that should have been in the
README from the start. The all-procedure figures stay, labelled, because deleting them would hide
that the model is very good at the formulaic half of UK procurement.

## The forward log now names its model

The two 23 December runs were labelled `median-quantile0.5 v1` while `forward_log.py` loaded
`models/median.txt` and `forecast.py` loaded `models/q50.txt`, and neither file was committed, so
the label did not identify what scored a row. Fixed: `forward_log.py` loads `models/q50.txt`, the
same file `forecast.py` serves, and every row now carries `model`, `model_sha256`,
`history_mode: frozen_at_2025-06-30` and `schema: 2`. The 29 December run is the first with that
schema; grading should use schema 2 rows only.

# Where the model fails

Shipped median model, later window only (22514 lots). MAE is on log1p(bids).

Read this with one correction: the split that matters is procedure type, not CPV
availability. Open procedures score about 0.55 whether or not the category code is
present; limited and direct awards score 0.16 to 0.22. A text imputer recovers the
missing category with 97% top-1 accuracy and changes the forecast by 0.002, so the
code was never the constraint. RESULTS.md has the experiment.

Where this should not be used: any open competition where the bid is expensive to
prepare and the interval is wide. The 10-90 interval is 8.7 bids wide at the median,
which is honest but not decision-grade for a single lot; the model is decision-grade
only for the low-competition flag, where 95.2 percent of flagged lots drew two bids
or fewer against a 40.3 percent base rate.

## CPV availability

| cpv_absent   |     n |   mae |   actual_median |   predicted_median |
|:-------------|------:|------:|----------------:|-------------------:|
| True         | 12179 | 0.554 |               5 |              4.705 |
| False        | 10335 | 0.332 |               1 |              1.381 |

## Procedure

| method    |     n |   mae |   actual_median |   predicted_median |
|:----------|------:|------:|----------------:|-------------------:|
| open      | 13604 | 0.567 |               5 |              4.69  |
| selective |  2510 | 0.544 |               4 |              4.068 |
| limited   |  6388 | 0.171 |               1 |              1.003 |

## Regime

|   regime_pa2023 |     n |   mae |   actual_median |   predicted_median |
|----------------:|------:|------:|----------------:|-------------------:|
|               1 | 12212 | 0.555 |               5 |              4.702 |
|               0 | 10302 | 0.33  |               1 |              1.369 |

## Category

| category   |     n |   mae |   actual_median |   predicted_median |
|:-----------|------:|------:|----------------:|-------------------:|
| works      |  2629 | 0.489 |               6 |              5.163 |
| services   | 15319 | 0.454 |               3 |              3.799 |
| goods      |  4090 | 0.434 |               3 |              3.807 |
| unknown    |   476 | 0.342 |               3 |              3.023 |

## Value band

| value_band   |     n |   mae |   actual_median |   predicted_median |
|:-------------|------:|------:|----------------:|-------------------:|
| >10m         |  2746 | 0.652 |               7 |              6.19  |
| 1m-10m       |  3606 | 0.563 |               5 |              4.46  |
| 100k-1m      |  4453 | 0.51  |               4 |              4.119 |
| <10k         |   163 | 0.509 |               4 |              3.954 |
| 10k-100k     |  1175 | 0.495 |               5 |              4.12  |
| missing      | 10089 | 0.309 |               1 |              1.331 |

## Deadline window

| tender_len   |     n |   mae |   actual_median |   predicted_median |
|:-------------|------:|------:|----------------:|-------------------:|
| >9w          |   198 | 0.654 |               4 |              3.612 |
| none         | 22244 | 0.45  |               3 |              3.864 |

## CPV division (worst first, n>=300)

| cpv2s   |     n |   mae |   actual_median |   predicted_median |
|:--------|------:|------:|----------------:|-------------------:|
| ??      | 12179 | 0.554 |               5 |              4.705 |
| 71      |   422 | 0.521 |               2 |              1.676 |
| 60      |   473 | 0.497 |               9 |              8.952 |
| 79      |   599 | 0.471 |               2 |              2.136 |
| 33      |   543 | 0.467 |               5 |              4.667 |
| 45      |   943 | 0.463 |               4 |              3.31  |
| 50      |   389 | 0.426 |               2 |              2.928 |
| 72      |   731 | 0.206 |               1 |              1.014 |
| 85      |  3534 | 0.177 |               1 |              1     |
| 48      |   434 | 0.144 |               1 |              1.002 |


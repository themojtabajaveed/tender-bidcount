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
| True         | 12179 | 0.614 |               5 |              4.185 |
| False        | 10335 | 0.352 |               1 |              1.431 |

## Procedure

| method    |     n |   mae |   actual_median |   predicted_median |
|:----------|------:|------:|----------------:|-------------------:|
| open      | 13604 | 0.624 |               5 |              4.199 |
| selective |  2510 | 0.575 |               4 |              4.057 |
| limited   |  6388 | 0.184 |               1 |              1.002 |

## Regime

|   regime_pa2023 |     n |   mae |   actual_median |   predicted_median |
|----------------:|------:|------:|----------------:|-------------------:|
|               1 | 12212 | 0.614 |               5 |              4.185 |
|               0 | 10302 | 0.351 |               1 |              1.417 |

## Category

| category   |     n |   mae |   actual_median |   predicted_median |
|:-----------|------:|------:|----------------:|-------------------:|
| works      |  2629 | 0.543 |               6 |              5.03  |
| services   | 15319 | 0.491 |               3 |              3.961 |
| goods      |  4090 | 0.49  |               3 |              4.008 |
| unknown    |   476 | 0.348 |               3 |              3.008 |

## Value band

| value_band   |     n |   mae |   actual_median |   predicted_median |
|:-------------|------:|------:|----------------:|-------------------:|
| >10m         |  2746 | 0.74  |               7 |              4.953 |
| 1m-10m       |  3606 | 0.603 |               5 |              4.273 |
| <10k         |   163 | 0.554 |               4 |              3.989 |
| 10k-100k     |  1175 | 0.553 |               5 |              4.009 |
| 100k-1m      |  4453 | 0.532 |               4 |              4.046 |
| missing      | 10089 | 0.342 |               1 |              1.404 |

## Deadline window

| tender_len   |     n |   mae |   actual_median |   predicted_median |
|:-------------|------:|------:|----------------:|-------------------:|
| >9w          |   198 | 0.674 |               4 |              3.946 |
| none         | 22244 | 0.492 |               3 |              4.001 |

## CPV division (worst first, n>=300)

| cpv2s   |     n |   mae |   actual_median |   predicted_median |
|:--------|------:|------:|----------------:|-------------------:|
| ??      | 12179 | 0.614 |               5 |              4.185 |
| 71      |   422 | 0.554 |               2 |              1.693 |
| 79      |   599 | 0.515 |               2 |              2.044 |
| 60      |   473 | 0.506 |               9 |              6.835 |
| 45      |   943 | 0.502 |               4 |              3.875 |
| 33      |   543 | 0.467 |               5 |              4.791 |
| 50      |   389 | 0.455 |               2 |              3.071 |
| 72      |   731 | 0.221 |               1 |              1.005 |
| 85      |  3534 | 0.191 |               1 |              1     |
| 48      |   434 | 0.169 |               1 |              1.001 |


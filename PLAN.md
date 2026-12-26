# Plan: how crowded will this UK tender be, forecast at publication

A win-probability model is not buildable on this data: UK award notices name the winner
only. Bid counts are published, so the target is the size of the field.

## What "industry level" means here, concretely

1. Compared against baselines that are hard to beat: the buyer's own historical median,
   the CPV-category median, and BidDue's keyword logic - not against nothing.
2. A temporal split with the test window strictly after training, lots of one procurement
   kept together, and a test in CI that fails if any test row predates the cut.
3. Calibration, not just a point score: P(single bid) with a reliability curve and a Brier
   score against the base rate, plus an interval on the count.
4. Serving with measured numbers: a CLI/API that takes a notice ID and returns the forecast
   and interval, offline from the stored corpus, with latency stated.
5. A leakage audit as an artefact: every feature marked "known at publication" with the
   field path that proves it, and a slice report naming where the model fails.
6. A public forward-prediction log: forecasts timestamped before the deadline, graded after
   the award. Almost no junior portfolio has one, and it is the cheapest proof of deployment.

## First five milestones, and the number that proves each

| # | Milestone | Proving number |
|---|---|---|
| M1 | Corpus and label table from Find a Tender OCDS | 128,111 labelled lots from 94,003 procurements, coverage 62.8%, per-year table - **done, commit ca824f6** |
| M2 | Leakage-proof feature table and temporal split | Every column marked known-at-publication; test window strictly later; a CI test that fails on any pre-cut test row; procurement-grouped |
| M3 | Baselines: global median, buyer median, CPV median, BidDue keyword score | MAE on log-bids and Poisson deviance for each, on the later window |
| M4 | LightGBM count model plus calibration | Beats every baseline on the later window, or the report says it does not and why; Brier score below the base rate; reliability curve |
| M5 | Forward log and serving | First timestamped forecasts exist before their deadlines; top-decile precision ("of the lots flagged low-competition, X% drew 2 or fewer bids"); CLI returns a forecast and interval for a notice ID |

## Known traps this plan must handle

- Missingness is not random: a value is published in only 32.9% of lots.
- The regime changed on 24 February 2025 (Procurement Act 2023); a regime flag is required.
- 10 lots report impossible bid counts (up to 10,000,000); an explicit drop rule, not silent clipping.
- Compiled releases reflect post-award state; the leakage audit compares a sample against
  the tender-stage API release for the same procurement.

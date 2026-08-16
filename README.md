# Hybrid Dollar Spot Forecasting Model

A two-stage, seasonally-switching machine learning pipeline for forecasting dollar spot
(*Clarireedia* spp.) outbreaks on turfgrass, trained on 2011–2020 weather and disease-foci
data, validated on 2016, and tested out-of-sample on 2017.

## Overview

Dollar spot severity is driven by two different regimes over a season: early in the year,
disease progression is autocorrelated (today's foci count predicts tomorrow's), while later
in the season weather alone tends to explain outbreaks and past foci history becomes less
informative. Rather than fit one model across both regimes, this pipeline **detects the
regime transition per plot per year** and routes predictions to a model trained for that
regime.

The pipeline outputs two predictions per day, per cultivar-susceptibility group:

1. **Stage 1 — will an outbreak occur at all?** (binary classification gate)
2. **Stage 2 — how severe / how fast is it changing?** (regression on foci slope), produced
   by whichever of two specialized regressors is currently active

## Architecture

```
                         ┌─────────────────────────┐
                         │   Raw weather + foci     │
                         │   time series (per plot)  │
                         └───────────┬───────────────┘
                                     │
                         ┌───────────▼───────────────┐
                         │  Season chunking + gap      │
                         │  detection (>14d gap = new   │
                         │  chunk), linear interpolation │
                         └───────────┬───────────────┘
                                     │
                         ┌───────────▼───────────────┐
                         │  Feature engineering:        │
                         │  3d/7d rolling weather,       │
                         │  foci lags/rolls/diffs,       │
                         │  AT_range, susceptibility     │
                         │  one-hot                      │
                         └───────────┬───────────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              │                                              │
   ┌──────────▼───────────┐                    ┌─────────────▼──────────────┐
   │   STAGE 1 (gate)       │                    │  Smith-Kerns switch date     │
   │   RandomForest         │                    │  detector (per susc./year):  │
   │   classifier, weather   │                    │  logistic RH/AT risk model,  │
   │   only → P(outbreak)    │                    │  5-day rolling window,       │
   │   thresholded (~0.30)   │                    │  fires at psk >= 20          │
   └──────────┬───────────┘                    └─────────────┬──────────────┘
              │                                              │
              │                        ┌─────────────────────┴─────────────────────┐
              │                        │                                           │
              │           ┌────────────▼────────────┐              ┌───────────────▼───────────────┐
              │           │  STAGE 2 — EARLY (recursive)│              │  STAGE 2 — LATE (non-recursive)  │
              │           │  Before SK spike            │              │  After SK spike                  │
              │           │  darts XGBModel/LightGBM     │              │  darts XGBModel/LightGBM          │
              │           │  weather rolling covariates   │              │  weather rolling covariates        │
              │           │  + foci-history covariates    │              │  + slope-lag momentum only         │
              │           │  (Foci_roll, foci_slope_lag,   │              │  (cold-start augmented: first        │
              │           │   Foci_growth, ...)             │              │   30d / first-half zeroed to force  │
              │           │  → predicted foci_slope         │              │   the model off foci history)        │
              │           └────────────┬────────────┘              └───────────────┬───────────────┘
              │                        │                                           │
              │                        └─────────────────────┬─────────────────────┘
              │                                              │
              └──────────────────────┬───────────────────────┘
                                     │
                         ┌───────────▼───────────────┐
                         │  Gated combination:           │
                         │  Stage 2 slope prediction      │
                         │  zeroed out wherever Stage 1    │
                         │  says "no outbreak"              │
                         └───────────┬───────────────┘
                                     │
                         ┌───────────▼───────────────┐
                         │  Per-susceptibility &          │
                         │  combined metrics, predictions  │
                         │  CSV, JSON summary               │
                         └───────────────────────────────┘
```

### Stage 1 — Outbreak gate

- **Model:** `sklearn.RandomForestClassifier`
- **Features:** current-day weather (`maxAT`, `meanAT`, `minAT`, `meanRH`, `meanDP`,
  `meanRF`, `AT_range`), 3-day-lagged rolling weather, susceptibility one-hot.
- **Target:** `Foci > 0` (binary).
- **Threshold selection:** tuned on the 2016 validation year to satisfy minimum
  recall (≥0.80) and precision (≥0.50) constraints, capped at 0.55, floored at 0.20.
- **2017 test performance:** ROC-AUC 0.987, average precision 0.979, threshold 0.296
  → precision 0.878 / recall 0.968 / F1 0.921.

### Regime switching — Smith-Kerns risk detector

A classic **Smith-Kerns logistic risk model** (`logit = -11.4041 + 0.0894·RH₅ + 0.1932·AT₅`,
5-day rolling means of relative humidity and air temperature) is computed per
susceptibility group per year. The first date each season where `P(risk) ≥ 20%` is recorded
as that group's **switch date**. Days before the switch date are routed to the *early*
(recursive) Stage 2 model; days at/after are routed to the *late* (non-recursive) model. If
the S-K signal never fires in a season, the whole season is treated as early/recursive.

This is a domain-informed alternative to a fixed calendar cutoff — the switch adapts to
actual weather-driven risk onset rather than assuming, e.g., that early season always ends
on August 1st.

### Stage 2 — Early (recursive, foci-aware)

- **Models:** `darts` `XGBModel` and `LightGBMModel` (gradient-boosted regressors adapted
  to sequential/covariate time-series input).
- **Target:** `foci_slope` (day-over-day rate of change in outbreak foci count).
- **Past covariates:** 3d/7d rolling weather + full foci-history feature set
  (`foci_slope_lag1-3`, `foci_slope_roll3/7`, `Foci_diff1/3`, `Foci_roll3/7`,
  `Foci_growth_roll3/7`, `AT_range_roll3/7`) + susceptibility one-hot.
- **Future covariates:** raw weather columns (known in advance / forecastable).
- Used while disease is actively autocorrelated — i.e., before the S-K risk spike.

### Stage 2 — Late (non-recursive, weather-only)

- Same model family, but **excludes** foci-history features, keeping only
  `foci_slope_lag1-3` for short-term momentum plus rolling weather.
- **Cold-start augmentation:** to prevent the late model from implicitly leaning on
  foci-history leakage at chunk boundaries, foci-derived columns are explicitly zeroed for
  the first 30 days of each late segment (and a second copy zeroes the first half of the
  segment entirely) before training, forcing the model to rely on weather signal alone.
- Used after the S-K risk spike, when outbreak severity is assumed to be driven primarily
  by current weather conditions rather than disease momentum.

### Combination / gating

Final foci-slope predictions are **hard-gated** by Stage 1: if the classifier predicts no
outbreak on a given day, the regression output for that day is zeroed regardless of what
Stage 2 predicts. This keeps false-positive severity predictions from surfacing on days the
model believes are disease-free.

## Data pipeline details

- **Chunking:** time series are split into contiguous "season chunks" per susceptibility
  group, breaking on any gap > 14 days (season boundaries / missing data). Chunks shorter
  than `TARGET_LAGS + COV_LAGS + 5` days are dropped.
- **Interpolation:** numeric columns are linearly interpolated within a chunk (limit 3
  days), then forward/back-filled; non-numeric columns are forward/back-filled.
- **Outlier filtering:** `foci_slope` values outside the 5th–95th percentile (computed on
  non-test-year, non-zero-foci rows per susceptibility group) are dropped before training.
- **Boundary artifact correction:** the first `foci_slope` value in every chunk is reset to
  0 to prevent day-over-day diffs computed across a chunk boundary (i.e., against an
  unrelated prior season) from leaking into engineered lag/rolling features.
- **Susceptibility groups:** cultivars are mapped to `Highly` / `Moderately` / `Resistant`
  dollar spot susceptibility tiers and encoded as one-hot features used by every stage.

## Train / validation / test split

| Split | Year(s) |
|---|---|
| Train | all years except 2016 and 2017 |
| Validation | 2016 (used for Stage 1 threshold tuning) |
| Test | 2017 (held out, reported metrics) |

## Note

This repository contains the architecture writeup only. The implementation, trained model
bundles, and underlying dataset are private pending manuscript publication.

## Known limitation

The evaluation measures 1-day-ahead prediction skill given perfect historical context up to
that day — it is optimistic relative to true multi-step / recursive deployment, where the
model would need to forecast several days ahead using its own prior predictions rather than
ground truth.

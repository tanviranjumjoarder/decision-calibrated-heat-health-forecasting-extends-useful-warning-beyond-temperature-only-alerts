# F4 — Baseline Contract & Rigor SOP (GB pilot)

Produced with the **research-baseline-builder**, **statistical-power**, and **scikit-learn**
skills. This is the defensible-first-experiment contract that every model must honour.

## Scientific question
Do extreme-heat health burden and electricity-grid stress in GB share forecastable
structure such that a *shared* model, calibrated and honestly evaluated, adds value over
the siloed status quo — and how much of the apparent skill survives an honest test?

## Input–output contract
| Role | Definition |
|---|---|
| **Sample unit** | one **day** (England / GB), warm season Jun–Sep for the alert task |
| **Inputs (known at t)** | HadCET temp (mean/min/max) + lags 1/2/3/7, cumulative heat (3/7d), heatwave flag, seasonal harmonics (sin/cos doy). *No same-day target, no post-outcome variable.* |
| **Outputs** | health: `health_red` (top-decile warm-season ED excess, classification); grid: **`nd_peak` / `grid_surplus` (continuous regression)** + rare `grid_red` overlay; joint: calibrated P(health-red ∧ grid-red) |
| **Grouping/time** | strictly temporal; forecast **t+L**, L ∈ {1,3,7} d |
| **Missing** | ERA5 humidity, HadUK-Grid regional, ONS weekly mortality, IMD — documented, add for full study |

## Data task & framework
Mixed **time-series forecasting**: classification (health red-day probability) + regression
(grid demand/margin). Baseline ladder → foundation-model encoder (Phase 3).

## Split rule & leakage guardrails (N9)
- **Past→future temporal split + embargo** (≥ lead + 7 d). Verified: train.max < test.min.
- Preprocessing inside a leakage-safe `Pipeline` (impute/scale **fit on train only**).
- No random split (days share season/source); no ID/filename features; no future info.
- **Frozen protocol**: tune-once, then evaluate (Noise-Atlas discipline).

## Baseline ladder (built, Phase 2 / 2b)
1. **sanity** — climatology (base rate), persistence, seasonal-naive.
2. **interpretable** — logistic (health) / Ridge (grid), the HHA-like heat-state rule.
3. **strong classical** — HistGradientBoosting.
4. **foundation** — pretrained TSFM shared encoder (Phase 3, N6) — only now justified.

## Small-sample limits (statistical-power, Phase 2c) — MUST be stated in the paper
- Correlation **MDE**: n=137 → |r|≥0.24; n=233 → 0.18. Observed within-summer coupling
  r=+0.21 (p=.015) is **detected but near the power boundary** → needs multi-year/region.
- Rare-event rates: grid_red 3/70, 95% CI **[0.9%, 12%]** → single-fold binary alerts
  are not distinguishable from chance.
- Real baseline AUPRC CIs are wide (e.g. health L=1: 0.82, CI **[0.56, 1.00]**).

## Consequent design rules (locked)
- **Primary evidence = continuous targets + coupling correlations**, not single-fold
  rare-binary AUPRC.
- **Rolling-origin / blocked CV** to pool test events; **always report CIs**.
- Long-history backbone (2009+) and Paper-2 multi-region are **power necessities**.

## Confirmed findings that shape the model
- Health burden is strongly heat-predictable, **horizon-dependent** (heat-rule great at
  L=1, collapses by L=7; ML holds) → N14, sharpens N12.
- GB grid is winter-peaking; **within-summer** heat→demand coupling is real (adj r=+0.21).
- Health ↔ grid stress are **near-independent** at event level (τ≈0) → joint value is a
  shared encoder, not co-occurrence; joint alert uses independence combiner as baseline.

## Before stronger modeling — confirm
ERA5 humidity/UTCI added (better heat index); ONS weekly mortality + IMD wired for the
long-history backbone + equity; rolling-origin CV harness in place.

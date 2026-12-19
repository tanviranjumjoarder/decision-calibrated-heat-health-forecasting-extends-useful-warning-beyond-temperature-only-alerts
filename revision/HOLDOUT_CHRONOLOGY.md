# 2026 hold-out: chronology, what was seen, and deviations from the frozen protocol

This note accompanies `HOLDOUT_PROTOCOL.md`, which is kept exactly as committed. The hold-out was not
completely unseen, and some secondary analyses were changed after it had been scored. Both points are set
out here.

## Chronology (all times from the repository history and the `.meta.json` files)

| Date and time | Event |
|---|---|
| 12 Jul 2026, 22:09 (+06:00), commit `d20b553` | Development snapshot `results/f4_daily_panel.csv` committed; last ED date 28 Jun 2026 |
| before 3 Dec 2026, 22:53 (−05:00) | One API request checked how far the 2026 ED series extended. It displayed the counts for 16–27 Sep 2026 (12 days, every value 0 or 1). No other hold-out value was seen |
| 3 Dec 2026, 22:53:53 (−05:00) = 4 Dec 2026, 03:53:53 UTC, commit `3fb4b9f5dc8b272be7ea2283c6631212ec61e385` | `HOLDOUT_PROTOCOL.md` and the scoring script `r10_holdout_2026.py` committed |
| 4 Dec 2026, 03:54:03–03:54:28 UTC | Hold-out ED counts, expected counts and HadCET downloaded (`data/holdout_2026/*.meta.json`) |
| 4 Dec 2026 onwards | Models fitted and the hold-out scored by `r10_holdout_2026.py` |

**Information cutoff and fitting time.** "Frozen on 29 June 2026" in earlier drafts meant the *information
cutoff*, not the time of fitting. The models use only the development snapshot: training outcomes dated on or
before 22 June 2026 (29 June minus the 7-day publication delay) and a threshold from the warm-season excess
dated on or before 22 June 2026. They are fitted by deterministic code (seed 42) each time `r10_holdout_2026.py`
runs, after the hold-out data were downloaded, but the fit reads no hold-out value. Rerunning the script
reproduces the same fitted models.

**What was seen.** The 12 displayed late-season counts (target days 16–27 Sep 2026) were all 0 or 1. None of
them is a red day under the frozen threshold (5.8 attendances). A sensitivity analysis that drops every
forecast whose target day falls on 16–27 Sep 2026 is in `results_revision/R10_holdout_excl_seen_sensitivity.csv`.
The readings of the pre-specified primary contrasts do not change. Among the secondary contrasts, the 1-day contrast with the seasonality-only alert changes from inconclusive (lower limit 0.000) to supported.

## Deviations after the hold-out was scored

All of the following concern **secondary** contrasts. The three pre-specified primary contrasts (proposed minus
lagged Tmax, minus seasonality only, minus alert every day, 7-day lead) and their models are unchanged.

1. **Archived forecasts re-specified.** The protocol named "Open-Meteo Previous Runs" forecasts mapped to
   HadCET. The original series did not state the model and used all valid hours of the target day. After
   review, forecasts were re-derived from the archived hourly ECMWF IFS 0.25° series with a model identifier.
   For each target day only valid hours up to 17:00 local time are used, so every value comes from a run
   initialised no later than 17:00 on the issue day (`forecasts.py`). The HadCET map was refitted on
   3 Feb–6 Jul 2024, still before the first forecast origin. This is a fixed-lead retrospective approximation,
   not a reconstruction of the forecasts available at each issue time.
2. **Forecast comparators added.** Seasonality, GAM-style and DLNM-style models given the same archived
   forecast features were added after scoring.
3. **Sensitivity added.** The exclusion of target days 16–27 Sep 2026 (above) was added after scoring.
4. **Matched comparator added after review.** A forecast-augmented model with the 15 temperature predictors and
   no seasonal harmonics ("All temperature + archived forecast") was added after an independent review, so that
   the contribution of seasonal timing can be separated from that of the other temperature predictors. It is a
   post hoc secondary contrast; it was also added to the development analysis (`r3_mechanism.py`).

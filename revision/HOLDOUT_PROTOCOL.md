# Frozen protocol: untouched 2026 hold-out (R10)

Written and committed before any UKHSA emergency-department (ED) value dated on or after
29 June 2026 was downloaded for analysis. Before freezing, one API request checked how far the
2026 series extends. It printed the ED counts for 16 to 27 September 2026, all 0 or 1. No other
hold-out value was seen.

**Hold-out.** Forecast origins t from 29 June 2026, the day after the last ED date in the analysis
snapshot. Both t and t+L must fall in June to September 2026, and t+L must be on or before the
last published ED date.

**Frozen models.** Every model is fitted once, on the analysis snapshot only. Two quantities are
fixed at the information available on 29 June 2026 under the 7-day publication delay:
- training outcomes are those dated on or before 22 June 2026;
- the red-day threshold is the 90th percentile of warm-season ED excess dated on or before
  22 June 2026.

Features, calibration (sigmoid, 3-fold, within training), hyperparameter grids and
p_t = 0.10 are identical to R1. No model is refitted during the hold-out.

**Comparators.**
- Temperature-only alerts: lagged Tmax; Tmax + cumulative heat; all temperature features.
- Seasonality-only alert.
- GAM-style, DLNM-style and tuned gradient-boosting models.
- Deterministic rules: Tmax ≥ 25 °C, Tmax ≥ 27 °C and the heatwave flag.
- Alert every day and never alert.
- Proposed and temperature-only models augmented with archived numerical forecasts (Open-Meteo
  Previous Runs API, mapped to HadCET with a map fitted before July 2024).

**Primary contrasts (lead 7 days).** Net benefit at p_t = 0.10 of:
1. proposed minus the lagged-Tmax alert;
2. proposed minus the seasonality-only alert;
3. proposed minus alert every day.

All other contrasts and leads are secondary.

**Uncertainty.** A moving-block bootstrap (14-day blocks inside the single hold-out season,
2,000 replicates).

**Reading rule.** Each contrast is read as follows:
- *Supported:* the 95% interval of the difference is entirely above zero.
- *Contradicted:* the interval is entirely below zero.
- *Inconclusive:* the interval includes zero.
- *Uninformative:* the lead has fewer than 5 hold-out events.

**Reporting.** All results are reported whatever their direction.

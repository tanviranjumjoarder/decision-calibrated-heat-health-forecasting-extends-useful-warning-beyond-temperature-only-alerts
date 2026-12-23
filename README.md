# Seasonal timing, forecast temperature and the decision value of heat–health alerts

Code and data for the article "Seasonal timing, forecast temperature and the decision value of heat–health
alerts: a retrospective temporal evaluation in England with a Spanish comparison" (manuscript
SFTR-D-26-05615, revised December 2026).

## What the study does

We ask how much of the apparent value of a multivariable heat–health alert survives when the evaluation only
uses what was known at each forecast origin, and when the alert is compared with the strongest simple
alternatives.

The alert is a logistic regression with sigmoid recalibration. Its predictors are recent temperature,
cumulative heat and the time of year. We compare it with temperature-only alerts, a seasonality-only alert,
statistical and machine-learning benchmarks, and alerts that receive archived numerical weather forecasts.

Two case studies are analysed with the same protocol:

- England: daily heat-related emergency department (ED) attendances, 233 warm-season days from July 2024 to
  June 2026, plus a later 2026 season (29 June to 27 September 2026) scored with models whose training
  information ends on 29 June 2026.
- Spain: weekly all-cause mortality, test summers 2017 to 2025.

In every fold, the event threshold, preprocessing, coefficients, hyperparameters and calibration are
estimated only from outcomes that would have been published before the forecast origin (7 days in England, 1 week in
Spain). Historical release dates of the health data were not archived, so these delays are stated
assumptions, and the design is a retrospective temporal evaluation rather than a prospective one.

## Authors

Tanvir Anjum Joarder (corresponding author, ussash93@gmail.com), Department of Computer Science and
Engineering, Rajshahi University of Engineering & Technology, Rajshahi-6204, Bangladesh.

Md. Sadman Anjum Joarder, Department of Mechanical Engineering, Rajshahi University of Engineering &
Technology, Rajshahi-6204, Bangladesh.

## What is in the repository

| Path | Contents |
|---|---|
| `revision/` | All code behind the article. `common.py` holds the shared protocol, `models.py` the comparator models and `forecasts.py` the archived weather forecasts. Eleven analysis scripts (`r1_main.py` to `r11_robustness.py`), `make_figures.py`, `run_all.sh` and `verify_manifest.py`. `HOLDOUT_PROTOCOL.md` is the hold-out protocol as committed; `HOLDOUT_CHRONOLOGY.md` records what happened around it. |
| `data/MANIFEST.csv` | Every input file read by the code, with its role, source, retrieval date and SHA-256 hash. |
| `data/`, `results/` | Dated input snapshots listed in the manifest. The other files in these folders are outputs of the original submission. |
| `results_revision/` | Every result table of the article, the out-of-fold predictions with fold identifiers, and the tuning, calibration and fit logs. |
| `figures_revision/` | Every figure of the article and the graphical abstract. |
| `manuscript/` | Source of the article, including its Appendix A (`manuscript_src.txt`, `refs.py`), and `build_docx.py`, which builds the Word files. |
| `legacy/` | Code, notebook and manuscript of the original submission. Kept for transparency. Not needed to reproduce the article. |
| `data_sources.md` | The open data sources and how they were retrieved. |
| `LICENSE` | MIT licence for the code. The data keep their own open licences. |

## How to reproduce the article

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-revision.txt
bash revision/run_all.sh
```

`run_all.sh` first checks every input against `data/MANIFEST.csv`. It then runs the scripts in the table
below, in order, and redraws every figure. Everything runs on a CPU from the local snapshots. The only
network access is the first download of the Chronos-Bolt weights in `r4_tsfm.py`. Those weights are pinned
to Hugging Face commit hashes in the script, the loaded snapshot is checked against the pin, and the result
is recorded in `results_revision/R4_model_revisions.csv`. All random seeds are 42. A full run takes about
15 minutes on a laptop.

| Script | What it does | Outputs in `results_revision/` | Where in the article |
|---|---|---|---|
| `common.py` | Data loading, information-set rules, expanding-window folds, origin-specific thresholds, calibration, metrics, calendar block bootstrap | (shared code) | Sections 2.3 to 2.7 |
| `r1_main.py` | Primary analysis: all models and benchmarks, purged inner tuning (every inner split is logged in `R1_inner_split_log.csv`), effect of calibration, decision curves, reproduction of the original protocol | `R1_*.csv` | Tables 3, 5 to 7; Figs. 3 to 6 |
| `r2_sensitivity.py` | Publication delay, calibration method, number of folds, gap, event definition, raw counts, decision threshold | `R2_*.csv` | Section 3.7; Fig. 10 |
| `r3_mechanism.py` | Seasonality, acclimatisation proxy, archived ECMWF forecasts given to five models and (post hoc) to the 15 temperature predictors without seasonality, oracle and synthetic forecasts; out-of-fold predictions in `R3_oof_predictions.csv` | `R3_*.csv` | Section 3.4; Table 9; Fig. 7 |
| `r4_tsfm.py` | Frozen Chronos-Bolt grid (size, context, pooling, PCA) and zero-shot forecasts, paired tests | `R4_*.csv` | Section 3.8; Table 13; Fig. 11 |
| `r5_dependence.py` | Health–grid dependence, surrogate tests, copula scenarios, grid skill | `R5_*.csv` | Section 3.9; Table 14; Fig. 12 |
| `r6_spain.py` | Spain under the same protocol, three samples, mortality publication delay of 1 to 4 weeks | `R6_*.csv` | Sections 3.1, 3.6; Tables 4, 11, A7; Fig. 9 |
| `r7_humidity.py` | Added value of ERA5 humidity and apparent temperature | `R7_*.csv` | Section 3.10; Fig. A1a |
| `r8_coefficients.py` | Coefficients of a descriptive final fit, and uncalibrated refits on each outer fold's training pairs (these are not the calibrated sub-models of `r1_main.py`) | `R8_*.csv` | Section 3.4 |
| `r9_classical_benchmarks.py` | Count DLNM, SARIMAX and LSTM benchmarks. Every SARIMAX candidate order is logged in `R9_sarimax_candidates.csv`; only converged fits enter the AIC selection | `R9_*.csv` | Sections 2.6, 3.2; Tables 6, 7 |
| `r10_holdout_2026.py` | Models with a 29 June 2026 information cutoff scored on the rest of the 2026 season, with and without the target days seen before the protocol was committed | `R10_*.csv` | Section 3.5; Tables 10, A6; Fig. 8 |
| `r11_robustness.py` | Bootstrap block length, seasons, leave-one-season-out, episodes, Brier skill against climatology, inner-validation threshold, calibration comparison, tuning fallbacks | `R11_*.csv` | Sections 3.3, 3.7; Tables 8, 12, A2 to A5 |
| `make_figures.py` | All figures and the graphical abstract | `figures_revision/*.png` | Figs. 1 to 12, A1, A2 |

The figure files keep the names they had during the revision. The article's figure numbers map to files
in `figures_revision/` as follows: Fig. 1 `fig01_study_design`, Fig. 2 `fig02_data_flow`,
Fig. 3 `fig03_features_protocol`, Fig. 4 `fig04_benchmarks`, Fig. 5 `fig05_decision_curves`,
Fig. 6 `fig06_calibration`, Fig. 7 `fig09_mechanism`, Fig. 8 `fig14_holdout`, Fig. 9 `fig07_spain`,
Fig. 10 `fig08_validation_sensitivity`, Fig. 11 `fig10_foundation_model`, Fig. 12 `fig11_dependence`,
Fig. A1 `fig12_secondary`, Fig. A2 `fig13_multicountry`.

Columns named `AUPRC` in the result files hold average precision (scikit-learn `average_precision_score`),
the step-wise summary of the precision–recall curve. The article calls it average precision (AP).

## What is and is not regenerated from raw data

The primary, sensitivity, forecast, foundation-model, dependence, Spanish and hold-out analyses start from
the dated snapshots in the manifest. Three secondary analyses (regional coupling, deprivation and the
fourteen-country panel; Figs. A1b, A1c and A2 and Table A1 of Appendix A) start from aggregate tables
produced by the original notebook, `legacy/build_full_notebook.py`. The raw regional, ONS and country
downloads behind those tables were not archived, so these analyses cannot be rerun from raw data. They are
reported only in Appendix A.

## The 2026 hold-out

`revision/HOLDOUT_PROTOCOL.md` was committed before any ED value dated on or after 29 June 2026 was
downloaded for analysis. The repository history shows the order. The hold-out files in `data/holdout_2026/`
carry their retrieval time and hash in `.meta.json` files and in the manifest. `revision/HOLDOUT_CHRONOLOGY.md`
gives the timeline, lists the 12 late-season counts that had been displayed before the protocol was committed,
and describes the changes made to secondary contrasts after scoring.

## The archived weather forecasts

`data/openmeteo_previous_runs_ecmwf_ifs025_hourly.csv` holds hourly ECMWF IFS 0.25° 2-m temperature at
fixed leads of 1 to 7 days, retrieved from the Open-Meteo Previous Runs API. Each row carries the valid time
(Europe/London) and the model identifier. For each target day, only the valid hours from 00:00 to 17:00 are
used, so every value comes from a run initialised no later than 17:00 on the issue day. The series is a
fixed-lead approximation built from successive runs; it is not the output of the single run that was
available at each forecast origin. See `revision/forecasts.py`.

The archive we consulted for complete single-initialisation runs (the Open-Meteo Single Runs API) holds the
ECMWF IFS HRES 9 km product from 14 March 2024. For the 0.25° product used here it starts in April 2026, and
ECMWF's own open-data distribution keeps only the most recent 12 runs.

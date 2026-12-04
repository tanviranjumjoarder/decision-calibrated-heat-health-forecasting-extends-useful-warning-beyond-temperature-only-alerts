# Seasonal timing, forecast temperature and the decision value of heat–health alerts

Code and data for the article **"Seasonal timing, forecast temperature and the decision value of heat–health
alerts: a retrospective temporal evaluation in England with a Spanish comparison"** (revision of manuscript
SFTR-D-26-05615, December 2026).

The study compares a sigmoid-recalibrated logistic heat–health alert with temperature-only alerts and
statistical and machine-learning benchmarks, using daily heat-related emergency department (ED) attendances in
England and weekly all-cause mortality in Spain. Event thresholds, preprocessing, coefficients, tuning and
calibration use only outcomes assumed to be published before each forecast origin (7-day delay in England,
1 week in Spain). Historical data-release vintages were not archived, so these delays are stated assumptions,
and the design is a retrospective temporal evaluation. The later 2026 season (29 June – 27 September 2026) is
scored with models trained on information available on 29 June 2026, under a protocol committed before its
outcomes were downloaded (see `revision/HOLDOUT_CHRONOLOGY.md` for what had been seen and what changed after scoring).

## Authors

- **Tanvir Anjum Joarder**¹ — corresponding author (ussash93@gmail.com)
- **Md. Sadman Anjum Joarder**²

¹ Department of Computer Science and Engineering, Rajshahi University of Engineering & Technology, Rajshahi-6204, Bangladesh
² Department of Mechanical Engineering, Rajshahi University of Engineering & Technology, Rajshahi-6204, Bangladesh

## Layout

| Path | Contents |
|---|---|
| `revision/` | All code behind the article: shared protocol (`common.py`), models (`models.py`), archived weather forecasts (`forecasts.py`), eleven analysis scripts, figures, `run_all.sh`, `verify_manifest.py`, the frozen hold-out protocol `HOLDOUT_PROTOCOL.md` and its chronology `HOLDOUT_CHRONOLOGY.md` |
| `data/MANIFEST.csv` | Every input file read by `revision/`, with role, source, retrieval date and SHA-256 hash |
| `data/`, `results/` | Dated input snapshots (listed in the manifest). Other files in these folders are outputs of the original submission |
| `results_revision/` | Every result table of the article, out-of-fold predictions with fold identifiers, and tuning, calibration and fit logs |
| `figures_revision/` | Every figure of the article and the graphical abstract |
| `manuscript/` | Source of the article (`manuscript_src.txt`, `refs.py`) and of the Supplementary material (`supplement_src.txt`), and the script that builds the clean and marked manuscript and the Supplementary material (`build_docx.py`) |
| `legacy/` | Code, notebook and manuscript of the original submission, kept unchanged for transparency. Not needed to reproduce the article; the scripts were written for the repository root and some download live data |
| `data_sources.md` | Description of the open data sources |
| `LICENSE` | MIT licence for the code; data keep their original open licences |

## Reproducing the article

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-revision.txt
bash revision/run_all.sh
```

`run_all.sh` first checks every input against `data/MANIFEST.csv`, then runs the scripts below in order and
redraws all figures. Everything runs on a CPU from the local snapshots; the only network access is the first
download of the pinned Chronos-Bolt weights by `r4_tsfm.py` (revisions in `results_revision/R4_model_revisions.csv`).
All seeds are fixed at 42.

| Script | What it does | Main outputs (`results_revision/`) | Article |
|---|---|---|---|
| `common.py` | Data loading, information-set rules, expanding-window folds, origin-specific thresholds, calibration, metrics, calendar block bootstrap | — | Sections 2.3–2.7 |
| `r1_main.py` | Primary analysis: all models and benchmarks, purged inner tuning, calibration effect, decision curves, reproduction of the original protocol | `R1_*.csv` | Tables 3, 5–7; Figs. 3–6 |
| `r2_sensitivity.py` | Publication delay, calibration method, folds, gap, event definition, raw counts, decision threshold | `R2_*.csv` | Section 3.7; Fig. 10 |
| `r3_mechanism.py` | Seasonality, acclimatisation proxy, archived ECMWF forecasts given to the lagged-Tmax, proposed, seasonality-only, GAM-style and DLNM-style models, oracle and synthetic forecasts | `R3_*.csv` | Section 3.4; Table 9; Fig. 7 |
| `r4_tsfm.py` | Frozen Chronos-Bolt grid (size, context, pooling, PCA) and zero-shot forecasts, paired tests | `R4_*.csv` | Section 3.8; Table 13; Fig. 11 |
| `r5_dependence.py` | Health–grid dependence, surrogate tests, copula scenarios, grid skill | `R5_*.csv` | Section 3.9; Table 14; Fig. 12 |
| `r6_spain.py` | Spain under the same protocol, three samples, mortality publication delay of 1–4 weeks | `R6_*.csv` | Sections 3.1, 3.6; Tables 4, 11, S7; Fig. 9 |
| `r7_humidity.py` | Incremental value of ERA5 humidity and apparent temperature | `R7_*.csv` | Section 3.10; Fig. S1a |
| `r8_coefficients.py` | Coefficients of a descriptive final fit and per-fold coefficients | `R8_*.csv` | Section 3.4 |
| `r9_classical_benchmarks.py` | Count DLNM, SARIMAX and LSTM benchmarks | `R9_*.csv` | Sections 2.6, 3.2; Tables 6–7 |
| `r10_holdout_2026.py` | Frozen models scored on the 2026 hold-out season, with and without the target days seen before the protocol | `R10_*.csv` | Section 3.5; Tables 10, S6; Fig. 8 |
| `r11_robustness.py` | Bootstrap block length, seasons, leave-one-season-out, episodes, Brier skill against climatology, inner-validation threshold, calibration comparison, tuning fallbacks | `R11_*.csv` | Sections 3.3, 3.7; Tables 8, 12, S2–S5 |
| `make_figures.py` | All figures and the graphical abstract | `figures_revision/*.png` | Figs. 1–12, S1–S2 |

Figure files keep the names they had during the revision. Article figure → file in `figures_revision/`:
1 `fig01_study_design`, 2 `fig02_data_flow`, 3 `fig03_features_protocol`, 4 `fig04_benchmarks`,
5 `fig05_decision_curves`, 6 `fig06_calibration`, 7 `fig09_mechanism`, 8 `fig14_holdout`, 9 `fig07_spain`,
10 `fig08_validation_sensitivity`, 11 `fig10_foundation_model`, 12 `fig11_dependence`; Supplementary
S1 `fig12_secondary`, S2 `fig13_multicountry`.

The columns named `AUPRC` in the result files hold average precision (scikit-learn `average_precision_score`),
the step-wise summary of the precision–recall curve; the article calls it average precision (AP).

### What is and is not regenerated from raw data

The primary, sensitivity, forecast, foundation-model, dependence, Spanish and hold-out analyses start from the
dated snapshots in the manifest. The regional, deprivation and fourteen-country analyses (Supplementary
Figs. S1b–c and S2, Table S1) start from aggregate tables produced by the original notebook (`legacy/build_full_notebook.py`), whose
raw regional, ONS and country downloads were not archived. For this reason they are reported only in the
Supplementary material.

### 2026 hold-out

`revision/HOLDOUT_PROTOCOL.md` was committed before any ED value dated on or after 29 June 2026 was downloaded
for analysis (see the repository history). The hold-out files in `data/holdout_2026/` carry their retrieval time
and hash in `.meta.json` files and in the manifest. `revision/HOLDOUT_CHRONOLOGY.md` gives the chronology, the
12 late-season counts displayed before the protocol was committed, and the changes made to secondary contrasts
after scoring.

### Archived weather forecasts

`data/openmeteo_previous_runs_ecmwf_ifs025_hourly.csv` holds hourly ECMWF IFS 0.25° 2-m temperature at fixed
leads of 1–7 days (valid time in Europe/London and the model identifier on every row), retrieved from the
Open-Meteo Previous Runs API. Only valid hours up to 17:00 local time are used, so each value comes from a run
initialised no later than 17:00 on the issue day. The series is a fixed-lead retrospective approximation, not the
output of the single run available at each forecast origin (`revision/forecasts.py`). Complete single-initialisation runs
are openly archived (Open-Meteo Single Runs API) only for the ECMWF IFS HRES 9 km product from 14 March 2024; for the
0.25° product used here they start in April 2026, and ECMWF's open-data distribution keeps only the most recent 12 runs.

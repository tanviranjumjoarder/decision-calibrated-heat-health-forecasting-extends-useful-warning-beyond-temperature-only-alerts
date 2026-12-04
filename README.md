# Decision-calibrated heat–health forecasting

Reproducible code and data for the study **"Decision-calibrated heat–health forecasting extends useful warning beyond temperature-only alerts."**

> **Revision (December 2026, manuscript SFTR-D-26-05615).** All analyses were re-run under a strictly
> prospective protocol in which the red-day threshold, preprocessing, coefficients, hyperparameters and
> Platt calibration are estimated only from data available before each forecast origin. The revised code,
> results and figures are in `revision/`, `results_revision/` and `figures_revision/`; see
> [Revision analyses](#revision-analyses-december-2026) below. The original-submission files are kept
> unchanged for transparency.

An open-data pilot that couples a daily heat-health alert and a grid-stress signal over shared climate drivers for Great Britain, evaluated under a leakage-controlled, embargoed, rolling-origin protocol with decision-curve net benefit, and cross-checked in Spain (eleven summers) and a fourteen-country European panel. A frozen time-series foundation-model encoder is tested fairly against engineered heat features.

## Authors

- **Tanvir Anjum Joarder**¹ — corresponding author (ussash93@gmail.com)
- **Md. Sadman Anjum Joarder**²

¹ Department of Computer Science and Engineering, Rajshahi University of Engineering & Technology, Rajshahi-6204, Bangladesh
² Department of Mechanical Engineering, Rajshahi University of Engineering & Technology, Rajshahi-6204, Bangladesh

## Contents

- `F4_MANUSCRIPT.md`, `F4_manuscript.docx` — the manuscript.
- `F4_full_research.ipynb` — the single self-contained analysis notebook: fetches every dataset live over open licences, fixes a global random seed (42), and regenerates every figure and table, ending with automated assertions on the headline numbers.
- `regen_from_snapshot.py` — offline reproduction: regenerates every result and the affected figures from the committed snapshot in `results/`, with no network access, so the headline numbers can be checked without live feeds.
- `requirements.txt` — pinned package versions behind the reported results.
- `build_*.py`, `phase*.py` — analysis and figure-generation scripts.
- `data/`, `results/` — input snapshots and generated figures and tables.
- `F4_TRIPOD_checklist.md`, `F4_submission_items.md` — TRIPOD+AI reporting checklist and submission items.

## Reproducing the results

The pipeline runs from fully open data (Central England Temperature; National Energy System Operator; UK Health Security Agency; Office for National Statistics; Eurostat; Red Eléctrica de España; Open-Meteo ERA5 — see `data_sources.md`). The specialised model trains on CPU in minutes; the optional Chronos-Bolt encoder also runs on a CPU (a GPU is faster but not required). Versions are pinned in the repository requirements; the global random seed is 42.

## Revision analyses (December 2026)

Install the revision environment (Python 3.12) and run the scripts from the repository root:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-revision.txt
python revision/r1_main.py
```

| Script | What it does | Main outputs (`results_revision/`) | Manuscript |
|---|---|---|---|
| `revision/common.py` | Shared data loading, prospective folds, per-fold threshold, calibration, metrics and bootstraps | — | Sections 2.3–2.7 |
| `revision/r1_main.py` | Primary analysis: all models and benchmarks, inner time-ordered tuning, net benefit, decision curves, original-protocol reproduction | `R1_*.csv` | Tables 3, 5–7; Figs. 3–6 |
| `revision/r2_sensitivity.py` | 17 alternative validation choices | `R2_validation_sensitivity.csv` | Section 3.5; Fig. 8 |
| `revision/r3_mechanism.py` | Seasonality, acclimatisation, perfect and noisy prognosis | `R3_mechanism.csv` | Section 3.6; Fig. 9 |
| `revision/r4_tsfm.py` | Frozen Chronos-Bolt grid (size, context, pooling, PCA) and zero-shot forecasts | `R4_tsfm_sensitivity.csv` | Section 3.7; Table 9; Fig. 10 |
| `revision/r5_dependence.py` | Health–grid dependence with uncertainty, copula sensitivity, grid skill | `R5_*.csv` | Section 3.8; Table 10; Fig. 11 |
| `revision/r6_spain.py` | Spain case study under the same protocol (incl. out-of-fold predictions for decision curves and calibration); descriptive uncertainty | `R6_*.csv` | Sections 3.1, 3.4; Tables 4, 8; Fig. 7 |
| `revision/r7_humidity.py` | Incremental value of ERA5 humidity / apparent temperature | `R7_humidity_incremental.csv` | Section 3.9; Fig. 12a |
| `revision/r8_coefficients.py` | Standardised coefficients of the final logistic model | `R8_coefficients.csv` | Section 3.6 |
| `revision/r9_classical_benchmarks.py` | Full count-based DLNM (negative binomial), SARIMAX and LSTM benchmarks under the same protocol | `R9_*.csv` | Sections 2.6, 3.2; Tables 5–7 |
| `revision/make_figures.py` | All revised figures and the graphical abstract | `figures_revision/*.png` | Figs. 1–13 |

`data/era5_humidity_cet.csv` caches the ERA5 series so `r7_humidity.py` runs offline. The Chronos-Bolt
and LSTM experiments run on a CPU.

## Access

For questions or access to the reproduction snapshot, contact the corresponding author.

# Decision-calibrated heat–health forecasting

Reproducible code and data for the study **"Decision-calibrated heat–health forecasting extends useful warning beyond temperature-only alerts."**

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

The pipeline runs from fully open data (Central England Temperature; National Energy System Operator; UK Health Security Agency; Office for National Statistics; Eurostat; Red Eléctrica de España; Open-Meteo ERA5 — see `data_sources.md`). The specialised model trains on CPU in minutes; the optional Chronos-Bolt encoder needs a single GPU. Versions are pinned in the repository requirements; the global random seed is 42.

## Access

For questions or access to the reproduction snapshot, contact the corresponding author.

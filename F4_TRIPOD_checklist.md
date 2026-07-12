# TRIPOD+AI reporting checklist — Coupled heat–health–power early warning

Mapping of TRIPOD (Transparent Reporting of a multivariable prediction model, 2015; +AI extension, 2024) items to the manuscript `F4_MANUSCRIPT.md`. "Section" refers to that manuscript. This study reports model **development with internal validation** (Great Britain) and **independent evaluation in a second setting** (Spain).

| # | TRIPOD+AI item | Reported? | Where |
|---|---|---|---|
| 1 | Title identifies it as a prediction-model study | Yes | Title |
| 2 | Abstract: objective, data, methods, results, conclusions | Yes | Abstract |
| 3a | Background and rationale | Yes | §1 |
| 3b | Objectives / hypotheses | Yes | §1 (four hypotheses) |
| 4a | Source of data (design) | Yes | §2.2, Table 1 |
| 4b | Study dates and setting | Yes | §2.2 (panel to 2026; health from 7 Jul 2024) |
| 5a | Eligibility / inclusion (warm season, complete cases) | Yes | §2.2 |
| 5b | Outcome definition (red day) and predictors | Yes | §2.1, §2.3 |
| 6a | Outcome definition and assessment | Yes | §2.1 (excess, top-decile) |
| 6b | Blinding of outcome (n/a; automated surveillance) | Yes | §2.2 |
| 7a | Predictors defined; measured at time *t* (no leakage) | Yes | §2.3 |
| 7b | Predictor assessment blinded to outcome | Yes | §2.3 (no same-day/post-outcome features) |
| 8 | Sample size / a priori power | Yes | §2.2, §2.7 (MDE ≈ 0.21 at n≈180) |
| 9 | Missing data handling (in-fold median imputation) | Yes | §2.4 |
| 10a | Predictor handling / feature engineering | Yes | §2.3 |
| 10b | Model type, building, internal validation | Yes | §2.4–2.5 (logistic head; rolling-origin CV) |
| 10c | Foundation-model comparison (fair test) | Yes | §2.5, §3.2 |
| 10d | Calibration and net-benefit evaluation | Yes | §2.6, §3.1 (ECE, decision curve) |
| 11 | Risk groups / operating threshold | Yes | §2.1, §3.1 (base-rate threshold, operating point) |
| 12 | Development vs evaluation (GB internal; Spain external) | Yes | §2.7, §3.8 |
| 13a | Participants / observation counts and flow | Yes | §2.2 (92,977 → 233 rows, 24 red days); Fig 2 |
| 13b | Predictor / outcome distribution (base rate ≈ 0.10) | Yes | §2.2, §3.1 |
| 14a | Model performance (AUPRC, CI) | Yes | §3.1, Table 2 |
| 14b | Model updating / recalibration | Yes | §2.6 (in-fold sigmoid calibration) |
| 15a | Final model presentation | Yes | §2.3–2.5; released notebook |
| 15b | Model use / example | Yes | §3.1 (operating point: 20/21 vs 6/21 at L7) |
| 16 | Performance measures with uncertainty | Yes | §3.1–3.8 (bootstrap 95% CIs throughout) |
| 17 | Model performance vs comparator | Yes | §3.1 (vs temperature-only), Table 3 |
| 18 | Limitations | Yes | §4 (small n, ecological equity, single family) |
| 19a | Interpretation vs objectives | Yes | §4 (each hypothesis adjudicated) |
| 19b | Generalizability / external evaluation | Yes | §3.8, §4 (Spain concordance) |
| 20 | Clinical/operational implications | Yes | §4 (decision-curve, lead-time) |
| 21 | Supplementary / reproducibility | Yes | §6 (open notebook, 16 outputs, self-checks) |
| 22 | Funding | Pending | §7 (to be completed by authors) |
| AI-1 | Data leakage explicitly addressed | Yes | §2.3–2.4 (embargo, in-fold preprocessing) |
| AI-2 | Fairness / subgroup (deprivation, region) | Yes | §3.6–3.7 |
| AI-3 | Code and data availability | Yes | §6 (public repository, keyless) |
| AI-4 | Compute / model details (frozen encoder, PCA) | Yes | §2.5 |

**Outstanding before submission:** funding, author, and conflict-of-interest fields (§7); these are author-supplied and are the only unchecked items.

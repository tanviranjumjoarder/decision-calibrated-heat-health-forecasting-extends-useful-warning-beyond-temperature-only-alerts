# Decision-calibrated heat–health forecasting extends useful warning beyond temperature-only alerts

**Authors:** Tanvir Anjum Joarder¹, Md. Sadman Anjum Joarder²
**Affiliations:** ¹Department of Computer Science and Engineering, Rajshahi University of Engineering & Technology, Rajshahi-6204, Bangladesh; ²Department of Mechanical Engineering, Rajshahi University of Engineering & Technology, Rajshahi-6204, Bangladesh
**Corresponding author:** Tanvir Anjum Joarder (ussash93@gmail.com)
**Email:** ussash93@gmail.com; sadman.anjum142114@gmail.com
**Running title:** Calibrated heat–health warning at seven days

---

## Abstract

Extreme heat fills emergency departments and stresses electricity grids, yet the warnings for each are built by separate institutions on separate data. Two questions remain untested under leakage-controlled evaluation. Can one calibrated model over shared climate drivers warn further ahead than a temperature-only alert? And does a frozen pretrained time-series foundation encoder help? We linked fully open daily data for Great Britain (Central England Temperature, grid demand and operating margin, UKHSA heat-illness surveillance) and forecast a top-decile health-burden alert at one-, three-, and seven-day leads under rolling-origin cross-validation with a seven-day embargo. On this two-summer pilot a calibrated logistic model gained net benefit over a temperature-only logistic alert at three and seven days (+0.092, 95% CI 0.050 to 0.138 at seven days; +0.020 to 0.180 under a moving-block bootstrap), a horizon at which the temperature-only alert fell below the no-alert baseline. A frozen Chronos-Bolt encoder, tested alone, with features, and after dimensionality reduction, never improved on hand-built heat features, because cumulative heat carried 80–87% of the model's importance. Health burden and grid stress were near-independent overall and in the tails (Kendall's τ = −0.001; upper tail dependence ≈ 0.08). A concordance analysis across eleven Spanish summers, using weekly all-cause mortality at coarser resolution, reproduced the heavy tails, heat–mortality coupling, health–grid independence, and humidity null, and heat drove summer mortality in twelve of fourteen European countries. What determined value on this small pilot was honest, decision-focused evaluation, not model scale.

**Keywords:** heat–health early warning; extreme heat; decision-curve analysis; model calibration; time-series foundation models; syndromic surveillance; electricity demand; rolling-origin cross-validation

---

**Graphical abstract.** Shared climate drivers feed two heads (health alert and grid stress), evaluated honestly, giving a foundation-model null, an extended net-beneficial lead time, event-level independence, and concordant findings in Spain and across a fourteen-country European panel (`fig_graphical_abstract.png`).

## 1. Introduction

Heat is the deadliest of the routine weather hazards, and its burden is growing: the summer of 2022 alone brought more than 61,000 heat-related deaths across Europe, over 11,000 in Spain [1], atop a persistent temperature–mortality burden [2], a measurable share now attributed to human-induced warming [3], with deaths continuing through 2023 and 2024 despite adaptation [4,5] and projections for 854 European cities pointing upward [6]. The same heat drives cooling demand and tightens grid operating margins, and because emergency response itself runs on electricity, health burden and grid stress are operationally entangled; compound heat–power failures are a documented risk [7]. Yet heat–health alerts and grid forecasts come from different institutions on different data: the cause is shared, the warning of its consequences is not. The question this paper works on is whether one carefully tested model, built only from free public data, can warn of dangerous heat further ahead than the temperature-only alerts in use today, and whether a large pretrained model does any better.

Warning practice has moved from fixed triggers to impact-based alerting: England launched an impact-based Heat-Health Alert service in 2023 [8], heat is named in the global Early Warnings for All initiative [9], and health-emergency forecasting for heat is now an explicit goal [5]. Neural weather models forecast heatwaves better when trained to emphasise extremes [10], and better forecasts convert into avoided heat deaths [11]. The newest arrivals, pretrained time-series foundation models such as Chronos, TimesFM, Moirai and MOMENT [12,13,14,15], forecast unseen series zero-shot and are proposed as a single backbone for many tasks; whether that helps a small, domain-specific, safety-relevant task is unsettled, and the nearest evidence is cautionary [16].

None of the existing tools closes the gap, for three reasons. The distributed-lag non-linear model estimates exposure–response and lag structure rather than issuing calibrated prospective alerts at operational lead times [17]; threshold alerts work at short leads, but their net benefit further out has not, to our knowledge, been quantified; and machine-learning replacements inherit the leakage, calibration, and decision-evaluation failures documented across applied machine learning [18,19,20,21]. We found no study that evaluates health and grid outcomes jointly on their shared drivers, measures how decision value decays with lead time, tests tail dependence rather than a single correlation, or checks whether its conclusions travel; nor one that tests the frozen-encoder regime proposed for operational reuse fairly against strong domain features in a climate–health decision task.

This study runs that assembly once, end to end, on data anyone can access: an open-data pilot for Great Britain couples a daily heat-health alert and a grid-stress signal over shared climate drivers, with leakage-controlled evaluation, decision value measured at one-, three-, and seven-day leads, a frozen encoder tested under conditions designed to give it every advantage, the outcome explained by attribution, and the findings re-examined in Spain, a hotter country with an eleven-summer record. For agencies weighing a modest calibrated model against a pretrained backbone, the evidence lets that choice rest on measured decision value rather than on the assumption that a larger model must help.

The primary objective is to determine whether a calibrated multivariable model extends net-beneficial heat-health warning beyond a temperature-only alert (a logistic model of the same form fitted to temperature features alone; Section 3.7), and by how many days. Secondary objectives quantify the added value of the frozen foundation-model encoder over engineered heat features, measure the dependence between health burden and grid stress overall and in the extremes, test whether humidity adds information beyond dry-bulb temperature, and check which findings recur in a second country. Four falsifiable hypotheses follow: a calibrated model extends net-beneficial warning lead time beyond a temperature-only alert; the frozen encoder we test does not improve on domain heat features once the comparison is fair; health burden and grid stress share a common cause but do not co-occur, so their event-level dependence is weak; and the patterns recur in an independent, longer, hotter setting rather than being artefacts of one short window.

The contributions follow. We found no prior study that jointly evaluates an openly released model forecasting a health-burden alert and grid stress from shared climate drivers on fully open data, under a leakage-controlled, embargoed, rolling-origin protocol with bootstrap confidence intervals and an a priori power analysis. We add a fair frozen-encoder test showing that the encoder we evaluate does not improve on domain heat features, with the null explained through attribution; decision-curve evidence that the calibrated model stays net-beneficial at a seven-day lead where the temperature-only alert is worse than no alert; and a Spanish concordance check across eleven summers of weekly mortality. Section 2 positions the study, Section 3 describes data and protocol, Section 4 presents results, and Sections 5 and 6 discuss them.

---

## 2. Related work

Three strands of prior work bear on this study, each solid alone and rarely joined: what heat does to health and how it is warned; how far pretrained time-series models can be trusted; and the evaluation and dependence methods a fair test needs. The health toll of heat is well established: multi-country work attributes a large fraction of daily deaths to non-optimal temperature [2], the European summers of 2022 to 2024 added tens of thousands of heat-related deaths even as adaptation blunted part of the rise [1,4,5], projections for hundreds of cities point the same way [6], and a growing share is attributed to human-induced warming [3]. Warning practice, meanwhile, has moved from fixed triggers to impact-based alerting [8,9]. What this literature does not measure is how much decision value a warning retains as the horizon lengthens on drivers shared with the power system, the accuracy-first framing leaving the decision-analytic question open.

Pretrained time-series encoders such as Chronos [12], TimesFM [13], and the later Moirai [14] and MOMENT [15] families forecast unseen series zero-shot and are proposed as a single backbone for many tasks. Whether that promise survives scarce, domain-specific data is unsettled, and the nearest evidence is cautionary: flexible machine-learning models often fail to beat a well-specified logistic regression for clinical outcomes once evaluation is unbiased [16]. We found no fair, frozen-encoder test against hand-built heat features in a climate–health decision task that also explains its outcome; any such test speaks to the encoder and regime evaluated, not to foundation models in general.

Evaluation rigour is the quieter half of the problem. Optimistic evaluation, whether from random rather than temporal splits, uncalibrated probabilities, or a single held-out set, inflates reported skill across machine-learning-based science [18]; calibration decides whether a predicted probability can be acted on [19]; and net benefit from decision-curve analysis ties a model's output to the cost of acting on it [20,21]. These tools are standard alone but rarely assembled in a climate–health early-warning study: our contribution is not the decision curve itself but its application to a calibrated heat-health alert under leakage-controlled, embargoed evaluation and against a temperature-only alert. The distributed-lag non-linear model remains the field-standard benchmark any new heat-health model should meet [17]. Compound weather events that strain health and power together are a documented risk [7]; heavy-tailed severities need extreme-value rather than Gaussian tools [22]; and the dependence between two such hazards is usually reported as a single correlation, though a value near zero does not rule out co-occurrence in the tails, so testing tail dependence directly is the gap we close on the health–grid pair.

---

## 3. Methods

### 3.1 Problem formulation and assumptions

We frame heat-health early warning as supervised forecasting on a small, class-imbalanced, temporally ordered sample. For each warm-season day *t* we predict the binary red-day label *R*<sub>*t*+*L*</sub> at lead *L* ∈ {1, 3, 7} days from a feature vector *x_t* known at *t* (Section 3.4). The grid outcome is continuous regression, not classification, because co-extreme days are too rare to label (one in two years). The primary estimand, fixed before any model was fitted, is the seven-day difference in decision-curve net benefit between the calibrated model and a temperature-only alert (defined in Section 3.7); all other quantities are secondary and read descriptively.

Four assumptions are stated and, where possible, tested: features carry no post-outcome information (enforced by construction and a temporal embargo, Sections 3.4–3.5); the red-day threshold is fixed in advance and used only for labels (Section 3.2); the exposure–response is approximately stationary over the two-summer window (carried into the limitations); and a base rate near 0.10 governs the design, hence pooled out-of-fold predictions, bootstrap intervals, and a second country for power. Figures 1 and 2 give the design and the data flow to the 233-day modelling set.

**Figure 1.** Study data and the leakage-controlled rolling-origin design: open-data pipeline, features known at time *t*, expanding-window cross-validation with a seven-day embargo, decision-relevant evaluation, and a concordance check in Spain (`fig_study_design.png`).

### 3.2 Notation and formal definitions

| Symbol | Meaning |
|---|---|
| *t*, *L* | day index; forecast lead in days, *L ∈ {1, 3, 7}* |
| *y_t*, *b_t* | observed heat-illness ED count; UKHSA expected baseline for day *t* |
| *e_t* | health excess, *y_t − b_t* |
| *R_t* | health red-day label (top-decile warm-season excess) |
| *x_t* | standardised feature vector known at day *t* |
| *p̂_{t+L}* | predicted red-day risk at lead *L* |
| *p_t* | decision threshold, the false-alarm-to-miss cost ratio |
| NB | net benefit (decision-curve analysis) |
| ECE | expected calibration error |
| *ξ*, *σ*, *u* | generalised-Pareto shape, scale, and threshold |
| *τ*, *χ* | Kendall's *τ* (overall concordance); upper tail-dependence coefficient |
| *C* | inverse L2-regularisation strength (= 0.5) |

With *y_t* the observed heat-illness ED count and *b_t* the UKHSA seasonally adjusted expected baseline, the health excess is

  *e_t = y_t − b_t*   (1)

and, over the warm season (June to September), a health red day is the top-decile excess,

  *R_t = 1[ e_t ≥ Q₀.₉(e) ]*   (2)

where *Q₀.₉* is a fixed 90th percentile of warm-season excess, pre-computed once for label definition only and never used to fit a model (sensitivity in Section 4.10). The deployed model is an L2-regularised logistic regression over the standardised feature vector *x_t*,

  *p̂_{t+L} = σ(β₀ + βᵀx_t)*,  with  *σ(z) = 1 / (1 + e^{−z})*   (3)

fitted by minimising the penalised negative log-likelihood *−Σ_t [ R log p̂ + (1 − R) log(1 − p̂) ] + (1 / 2C)‖β‖²* with inverse-regularisation strength *C = 0.5*. Net benefit at a threshold probability *p_t* follows the decision-curve definition [20,21],

  *NB(p_t) = TP/N − (FP/N)·(p_t / (1 − p_t))*   (4)

where *p_t* encodes the cost ratio of a false alarm to a missed event, and *TP*, *FP*, and *N* are the true positives, false positives, and test-set size. Calibration is summarised two ways: the expected calibration error, the bin-weighted mean absolute gap between predicted risk and observed frequency,

  *ECE = Σ_{m=1}^{M} (|B_m| / N) · | acc(B_m) − conf(B_m) |*   (5)

over *M* equal-width probability bins *B_m*, and, following recommended practice [19], the calibration slope *b* and intercept *a* from a logistic recalibration of the predictions,

  *logit P(R = 1) = a + b · logit(p̂)*   (6)

with ideal values *b = 1* and *a = 0*. Upper-tail heaviness of each severity is summarised by the generalised-Pareto shape *ξ* from a peaks-over-threshold fit [22]: for exceedances of a high threshold *u*,

  *P(Z − u ≤ z | Z > u) = 1 − (1 + ξz/σ)^{−1/ξ}*,  *z ≥ 0*   (7)

so that *ξ > 0* denotes a heavy, unbounded tail and *ξ < 0* a bounded one. Joint tail behaviour is summarised by the upper tail-dependence coefficient

  *χ = lim_{q→1} P( F_X(X) > q | F_Y(Y) > q )*   (8)

which equals 0 under asymptotic independence, whereas Kendall's *τ* measures overall rather than tail concordance. Under the near-independence found below, the joint red-day alert is the product of the calibrated marginals, *p̂_joint = p̂_health · p̂_grid*.

### 3.3 Data sources, inclusion and exclusion

Every source is Open Government Licence or a free public API, none needing a credentialed account (Table 1). Temperature is the Met Office Hadley Centre Central England Temperature series; grid stress is the National Surplus, the day-ahead surplus of available generation over forecast peak demand (smaller surplus, greater stress), from the National Energy System Operator, with peak demand secondary; health is daily heat/sunstroke emergency-department attendances and UKHSA expected baselines, national and regional. Figure 2 traces the observation flow.

**Table 1. Data manifest, licences and coverage.** All sources are open; none requires a credentialed account for the results reported here. ED, emergency department; IMD, Index of Multiple Deprivation.

| Domain | Source (licence) | Variables | Resolution and coverage |
|---|---|---|---|
| Temperature | Met Office Hadley Centre CET (OGL) | daily mean and maximum temperature | daily; multi-century |
| Electricity (GB) | NESO historic demand and operating plan (OGL) | national demand, operating margin, peak demand | daily; from 2009 |
| Health (GB) | UKHSA syndromic-surveillance dashboard (OGL) | heat/sunstroke ED attendances and expected baseline, national and regional | daily; from 7 Jul 2024 |
| Equity (GB) | ONS weekly death registrations (OGL) | deaths by IMD decile, England | weekly; 2024–2026 |
| Health (ES + panel) | Eurostat weekly all-cause mortality (open) | national weekly deaths, Spain and 13 further European countries | weekly; 2015–2026 |
| Electricity (ES) | Red Eléctrica de España API (open) | national demand | daily |
| Heat (reanalysis) | ERA5 archive; Open-Meteo ERA5 archive (open, keyless) | apparent temperature, relative humidity, population-weighted and city daily maximum heat | daily |

The binding constraint is temporal coverage: the merged panel spans 92,977 rows, but daily health morbidity begins on 7 July 2024, so the modelling set is the warm seasons of 2024–2026: after restricting to June–September and complete cases, 233 rows remain, 24 of them health red days (base rate near 0.10). Great Britain is thus a two-year pilot, with a second country for power (Section 3.9). The health target is this **daily** morbidity series, not weekly mortality, which enters only the equity (Section 3.9) and Spanish (Section 4.9) analyses; because daily surveillance begins in mid-2024 and the Spanish baseline excludes 2020–2022, pandemic excess mortality contaminates neither.

**Figure 2.** Data provenance and observation flow: how each open source is filtered to the Great Britain modelling set (233 warm-season days, 24 red days) and the Spanish summer series (192 weeks), with the exclusion applied at each step (`fig_data_flow.png`).

### 3.4 Targets, feature engineering and quality control

The health target is the red day defined above: the warm-season days of greatest heat-attributable ED demand, a syndromic surge rather than a direct mortality measure. The grid target is a continuous daily demand-and-margin signal, an extreme-margin binary being too rare for supervised learning. Features known at *t* are lagged mean and maximum temperature and lagged heat-degree at 1, 2, 3 and 7 days; three- and seven-day cumulative heat above 20 °C; a heatwave flag (runs of ≥3 consecutive days with *T*ₘₐₓ ≥ 25 °C); and annual seasonal harmonics (sine and cosine of day of year, representing season without reading it from the outcome). Heat-degree is max(0, *T*ₘₐₓ − 20 °C). The lag set, the 20 °C and 25 °C thresholds, and the accumulation windows were fixed a priori from heat-health domain knowledge, not tuned on the data; no feature uses same-day or post-outcome information. Table 2 defines each feature and Figure 3 places it on the timeline. Missing values are median-imputed and inputs z-standardised, both fit inside the training fold only (Section 3.5); only warm-season days with a complete feature set enter the model.

**Table 2. Feature dictionary.** All features are known at the forecast origin *t*; none uses same-day or post-outcome information. *T*ₘₐₓ is daily maximum temperature.

| Feature | Definition | Rationale |
|---|---|---|
| Lagged mean and maximum temperature | temperature at *t*−1, *t*−2, *t*−3, *t*−7 | recent thermal load |
| Lagged heat-degree | max(0, *T*ₘₐₓ − 20 °C) at lags 1, 2, 3, 7 | nonlinearity above a comfort threshold |
| 3-day cumulative heat | sum of heat-degree over *t*−2…*t* | short-window accumulation (dominant driver) |
| 7-day cumulative heat | sum of heat-degree over *t*−6…*t* | week-scale accumulation |
| Heatwave flag | ≥ 3 consecutive days with *T*ₘₐₓ ≥ 25 °C | spell indicator |
| Seasonal harmonics | sine and cosine of day-of-year | season without reading it from the outcome |

**Figure 3.** Feature-construction timeline: every feature is built only from information available at the forecast origin *t*, with the look-back window shown for the lagged, cumulative-heat, heatwave-flag and seasonal features, and the forecast targets at *t*+1, *t*+3 and *t*+7 (`fig_feature_timeline.png`).

### 3.5 Model, training and leakage-controlled validation

The deployed head is the L2-regularised logistic regression of Equation (3), chosen over a more flexible learner because at 233 rows and 24 events a high-capacity model would overfit [16]; gradient-boosted trees enter only as an interpretability surrogate (Section 3.7), not as a competing predictor, and the class imbalance (base rate ≈ 0.10) is handled by average precision and calibration rather than resampling. Its single hyperparameter *C* = 0.5 and every other choice are fixed a priori; no hyperparameter search was run, so no held-out information is spent on model selection (Table 3).

Evaluation uses five expanding-window, rolling-origin folds: each trains on all warm-season data up to an origin, skips a seven-day embargo, and tests on the block that follows, so training always precedes testing in calendar time (Figure 4). Out-of-fold predictions are pooled before scoring, and every preprocessing step is fit inside the training fold only. Because the modelling set concatenates separate warm seasons, each supervised pair (origin *t* to label at *t*+*L*) is kept only when day *t*+*L* falls exactly *L* calendar days after *t*; a late-summer origin whose *t*+*L* would land in the next year's season is dropped rather than paired with a label from the following summer, so no target is carried across the off-season gap. Discrimination is average precision (AUPRC); uncertainty is percentile bootstrap 95% confidence intervals (2,000–3,000 resamples of the pooled out-of-fold predictions, seed 42), with a 14-day moving-block bootstrap for the primary endpoint whose block length exceeds the sub-weekly autocorrelation of heat episodes, so daily dependence is respected. This addresses the leakage failure modes documented across ML-based science [18].

**Table 3. Model and configuration, all fixed a priori.** No held-out data is spent on model or hyperparameter selection.

| Component | Setting |
|---|---|
| Prediction head | L2-regularised logistic regression |
| Inverse-regularisation strength *C* | 0.5 |
| Missing-data imputation | median, fit within fold |
| Feature scaling | z-standardisation, fit within fold |
| Cross-validation | 5 expanding-window rolling-origin folds |
| Embargo | 7 days |
| Uncertainty | 2,000–3,000 percentile bootstrap resamples; 14-day moving-block bootstrap for the primary endpoint |
| Foundation encoder | Chronos-Bolt, frozen, 14-day window, mean-pooled embedding |
| Embedding compression | PCA to 5 components, within fold (configuration D) |
| Interpretability surrogate | gradient boosting, depth 3, 200 trees, learning rate 0.05 |
| Global random seed | 42 |

**Figure 4.** Expanding-window rolling-origin cross-validation with a seven-day embargo: each fold trains on the past, skips the embargo, and tests on the block that follows; out-of-fold predictions are pooled before scoring and every preprocessing step is fit inside the training window only (`fig_cv_schematic.png`).

### 3.6 Foundation-model fair test

We evaluated Chronos-Bolt [12], widely used and openly available with a documented embedding interface, as a frozen shared encoder; freezing is the operationally realistic setting, since fine-tuning millions of parameters on two summers would itself overfit. The encoder runs strictly zero-shot; only a light head is trained. For each modelling day it receives the true previous fourteen calendar days of each driver from the contiguous daily temperature record, which extends back before each warm season, and returns a fixed mean-pooled embedding, computed once and merged by date; every modelling day therefore has a complete context, and all four inputs share the identical 233-day row set and the same L2-logistic head (*C* = 0.5) on median-imputed, standardised inputs. To give the encoder every chance we compared four inputs on identical rows and folds: features alone (A); the embedding alone (B); embedding plus features (C); and features plus a within-fold five-component PCA of the embedding, removing any dimensionality disadvantage (D) (Figure 5). The decision rule was fixed in advance: an embedding model "adds value" only if its lower confidence bound clears the features-alone point estimate (Figure 6), which mirrors the zero-shot regime proposed for operational reuse [12,13]. Conclusions from this test bind the evaluated frozen encoder and light-head regime, not foundation models in general.

**Figure 5.** Foundation-model fair-test design: the frozen Chronos-Bolt encoder and the engineered features feed four inputs (A–D) on identical rows and folds through the same light L2-logistic head, judged by a decision rule fixed in advance (`fig_fairtest_design.png`).

### 3.7 Calibration, attribution, dependence and evaluation metrics

Table 4 collects the metrics and estimands, keyed to Section 3.2. We attributed the deployed model directly, ranking its standardised coefficients into a temperature-and-heat group versus seasonal and autoregressive terms; SHAP on the gradient-boosting surrogate (Table 3) via TreeExplainer [23] agreed on the ordering. The alert was calibrated within fold by Platt (sigmoid) scaling and evaluated by expected calibration error, calibration slope and intercept [19] (Figure 7a), and decision-curve net benefit against the temperature-only alert and the treat-all and treat-none references [20,21]. The comparator is not a fixed trigger but a logistic model on the lagged maximum-temperature features alone (Table 2), run through the identical pipeline, calibration, folds and operating threshold; fitting it rather than hard-coding a cut-off is conservative: it is the strongest temperature-only alert the data support, so the full model's advantage lower-bounds its gap to a cruder rule. We did not benchmark a literal fixed-degree trigger or England's now impact-based Heat-Health Alert service [8]. For the tails we fitted peaks-over-threshold generalised-Pareto models [22] to the health-excess and grid-stress severities, measured dependence overall (Kendall's *τ*) and in the joint upper tail (*χ*), and formed the joint alert as the product of calibrated marginals. To test humidity we added ERA5 apparent temperature and relative humidity; because apparent temperature already blends temperature, humidity and wind, the test is conservative and its collinearity caveats any null. To probe spatial structure we matched each of nine UKHSA regions to its own daily temperature and re-estimated the within-summer heat-to-ED coupling. No multiplicity correction is applied to the secondary analyses: only the pre-specified seven-day net-benefit endpoint is interpreted confirmatorily, the rest being exploratory checks of consistency rather than additional confirmatory evidence; the fourteen-country panel additionally survives Benjamini–Hochberg control (Section 4.9).

**Table 4. Evaluation metrics and estimands.** The seven-day net-benefit difference is the single confirmatory endpoint; all other quantities are descriptive. RMSE, root-mean-square error.

| Metric | Definition | Role |
|---|---|---|
| AUPRC | area under the precision–recall curve | discrimination |
| Net benefit, Δ NB | Equation (4), model minus temperature-only alert | primary decision value (7-day lead) |
| Expected calibration error | Equation (5) | calibration error |
| Calibration slope and intercept | Equation (6) | calibration shape |
| GPD shape *ξ* | Equation (7) | severity-tail heaviness |
| Kendall *τ*; tail dependence *χ* | Equation (8) | overall and tail dependence |
| Grid skill | 1 − RMSE(model) / RMSE(persistence) | grid predictability |

### 3.8 Grid forecasting, benchmarks and robustness

To characterise the grid side beyond coupling, we forecast next-, three- and seven-day national peak demand from the same features with a linear model under the same protocol, scoring skill as the RMSE reduction over persistence (the current day's value; Figure 7b). As an epidemiological benchmark we compared the health model with a distributed-lag non-linear model [17], a spline cross-basis of temperature over lags 0–7 read out by the same head under the same folds (Figure 7c). Robustness was probed four ways: red-day threshold sensitivity (top 5%, 10%, 15%); a feature-group ablation (temperature lags, then cumulative heat, then seasonality, then the full set); per-fold event counts and discrimination; and the 14-day moving-block bootstrap for the primary endpoint (Figure 17).

### 3.9 Equity, external concordance and statistical power

For equity we related each Index of Multiple Deprivation decile's summer heat-mortality slope to its deprivation rank, using ONS weekly death registrations for England over three summers (2024–2026). For a second country we repeated the core analyses in Spain, a hot-Mediterranean, summer-peaking contrast to winter-peaking Great Britain: weekly all-cause mortality (Eurostat, 2015–2026) with a Serfling-style harmonic-plus-trend expected baseline [24] fitted excluding the 2020–2022 pandemic years, electricity demand from Red Eléctrica de España, and population-weighted ERA5 heat over four cities, all keyless. To test wider generalisation we extended the two transferable health-side claims (heavy tails and heat-driven mortality) to fourteen European countries across Mediterranean, temperate and Nordic climates: for each, a Serfling excess of Eurostat weekly mortality (2015–2024, same pandemic exclusion) paired with weekly mean daily-maximum city temperature from the keyless Open-Meteo ERA5 archive, from which we estimated the summer heat–excess correlation and the generalised-Pareto tail shape (Section 4.9). An a priori power analysis set the minimum detectable effect: at roughly 180 in-season observations the smallest correlation reliably detectable at 80% power is about 0.21, and rare-event operating rates carry wide exact intervals; hence the reliance on pooled cross-validation, continuous targets, confidence intervals, and external comparisons.

### 3.10 Software, reproducibility and ethics

The entire pipeline is one self-contained notebook that fetches all data live over open licences, fixes a global seed (42), writes every table and figure to disk, and ends with automated assertions on the headline numbers; a pinned requirements list records versions. The specialised model trains on CPU in minutes; the optional encoder needs one GPU, whose embedding carries the only, minor, nondeterminism. All data are aggregate, open and non-identifiable, so no ethical approval was required, and reporting follows TRIPOD+AI [25]. Table 5 lists software, hardware and seeds; the full manifest is in the repository (Section 7).

**Table 5. Software, hardware and reproducibility.**

| Item | Detail |
|---|---|
| Language | Python 3 |
| Core libraries | numpy, pandas, scikit-learn, scipy, matplotlib; SHAP; Chronos (optional encoder) |
| Versions | pinned in the repository requirements file |
| Hardware | specialised model: CPU, minutes; optional encoder: single GPU |
| Random seed | 42 (global) |
| Reproducibility | single notebook; live open-data fetch; dated input snapshot for review; automated checks of every headline number |
| Determinism | exact up to the minor GPU nondeterminism of the embedding |

---

## 4. Results

### 4.1 Experimental overview

Every result uses the one protocol of Section 3 (Figures 1 and 4): pooled out-of-fold predictions from five embargoed rolling-origin folds on 233 warm-season days with 24 red days, scored with bootstrap confidence intervals. We report AUPRC, net benefit against the temperature-only alert, and calibration at one-, three- and seven-day leads; the pre-specified primary endpoint is the seven-day net-benefit difference, all else descriptive. The small, imbalanced sample gives wide intervals and unstable per-lead estimates against the 0.10 base rate. We take the four hypotheses in turn, then test them in Spain.

### 4.2 Health-alert discrimination by lead

The engineered health model reached an AUPRC of 0.73 one day ahead, 0.18 at three days, and 0.31 at seven days against a base rate near 0.10. The non-monotonic profile reflects the event count, not the model: with 24 red days across five folds, one early fold carries none and the rest between one and eight, so a single fold can swing a per-lead estimate (Section 4.10, Figure 17). We therefore read the three numbers together with their wide intervals and lean on decision value for the operational claim.

### 4.3 Comparison with epidemiological and foundation-model baselines

Against the field-standard distributed-lag non-linear benchmark, a spline cross-basis of temperature over lags 0–7 read out by the same head under the same folds, the engineered model matched or beat it at every lead (0.73, 0.18, 0.31 versus 0.66, 0.16, 0.15; Figure 7c). The foundation-model contrast was sharper. The encoder's context for each day is the true previous fourteen calendar days of each driver, taken from the contiguous temperature record that extends back before each warm season, so every modelling day has a complete window and the fair test runs on the identical 233-day row set and folds as Section 4.2; the features-alone column of Table 6 therefore reproduces the Section 4.2 values exactly. The embedding alone sat near the base rate, adding it to features did not help, and the PCA variant cleared features at only one of three leads, never meeting the pre-set rule (Table 6, Figure 6). The pretrained representation was redundant in every configuration. This is a fair-test negative rather than a rigged one: the encoder was handed the features, then a combined input, then relieved of its dimensionality handicap, and still added nothing. In this leakage-controlled setting the evaluated frozen encoder did not improve on engineered features. Whether another encoder family [14,15] or a fine-tuned variant behaves differently is left open, and Section 4.6 gives the mechanism.

**Table 6. Foundation-model fair test (health-alert AUPRC, leakage-controlled rolling-origin CV, identical 233-day row set as Section 4.2, base rate ≈ 0.10).** Bootstrap 95% CIs shown for the two decisive models (A, D); B and C as point estimates. The embedding never meets the pre-set decision rule (an embedding model's lower CI bound clearing the features point estimate) at any lead.

| Lead | Features (A) | Embedding only (B) | Embedding + features (C) | PCA-embedding + features (D) |
|---|---|---|---|---|
| 1 day | 0.73 [0.55, 0.88] | 0.16 | 0.22 | 0.46 [0.27, 0.67] |
| 3 days | 0.18 [0.11, 0.32] | 0.12 | 0.13 | 0.22 [0.13, 0.38] |
| 7 days | 0.31 [0.19, 0.49] | 0.19 | 0.22 | 0.28 [0.17, 0.49] |

**Figure 6.** Foundation-model fair test, health-alert AUPRC by lead (pooled out-of-fold), with bootstrap 95% CIs for features-alone (A) and the PCA-embedding-plus-features (D). No embedding configuration clears features-alone at any lead (`fig_fairtest_auprc.png`).

### 4.4 Calibration

A probability is only actionable if it means what it says. Expected calibration error rose with lead, from 0.06 one day ahead to about 0.09 at seven days, the imperfect calibration of a thin sample. Every calibration number in Table 7 describes the deployed alert itself, the pooled out-of-fold predictions after within-fold sigmoid scaling, the same predictions the net-benefit analysis acts on. The calibration slope was closest to the ideal of one at seven days (0.87); at one day the alert was under-confident (slope 1.74, probabilities compressed toward the base rate), and at three days it was weakest (slope 0.32), the lead where discrimination is also lowest, two views of one thin-sample instability (Table 7, Figure 7a). Calibration adequate at the seven-day lead licenses the decision-curve comparison that follows; the modest calibration overall is itself a reminder that on this pilot the value comes from decision analysis rather than from sharp probabilities.

**Table 7. Calibration and net benefit versus a temperature-only alert, by lead.** ECE, expected calibration error; calibration slope and intercept from logistic recalibration (ideal 1 and 0). All three calibration measures are computed on the same pooled out-of-fold predictions of the deployed, sigmoid-calibrated alert that the net-benefit analysis scores. Δ net benefit is the model minus the temperature-only alert at the operating threshold set to each pooled test set's base rate (*p_t* = 0.11–0.12 by lead), with a bootstrap 95% CI; N ≈ 175–190 with 21 red days. The tabulated Δ net benefit is the observed difference; the bootstraps supply intervals only. The seven-day difference also holds under a 14-day moving-block bootstrap of the same predictions (95% CI +0.020 to +0.180), which respects daily autocorrelation.

| Lead | ECE | Cal. slope | Cal. intercept | Δ net benefit (model − temperature-only) | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| 1 day | 0.06 | 1.74 | +0.72 | +0.012 | −0.014 to +0.043 | not significant |
| 3 days | 0.08 | 0.32 | −1.47 | +0.069 | +0.029 to +0.111 | significant |
| 7 days | 0.09 | 0.87 | −0.54 | +0.092 | +0.050 to +0.138 | significant |

**Figure 7.** Model diagnostics: (a) calibration slope and intercept by lead (ideal 1 and 0); (b) grid peak-demand skill against a persistence baseline, at or below zero; (c) the engineered health model against a distributed-lag non-linear benchmark, by lead (`fig_model_diagnostics.png`).

### 4.5 Decision-curve analysis: extending net-beneficial lead time

Decision-curve net benefit asks whether acting on the alert is worth its false alarms, and here the model and the temperature-only alert diverge as the horizon lengthens (Table 7, Figures 8 and 9). We fix the operating threshold at each pooled test set's base rate (*p_t* = 0.11 to 0.12 by lead), the point at which treating every day yields zero net benefit; in cost terms this treats a false alarm as roughly one-seventh to one-eighth as costly as a missed high-burden day, the miss-averse stance a safety application warrants, and the full decision curve (Figure 8) shows the comparison across neighbouring thresholds so the choice is not load-bearing. At one day the two were indistinguishable; by three days the model was significantly ahead; by seven days the gap widened to +0.092 (95% CI +0.050 to +0.138; Table 7), holding under a 14-day moving-block bootstrap, while the temperature-only alert produced negative net benefit, worse than issuing no alert at all. Concretely, over the pooled test set of 175 warm-season days with 21 red days, the model flagged 19 of the 21 at the cost of 64 false alerts; the temperature-only alert caught 5 of 21 and, at the same operating threshold, raised 79 false alerts, more not fewer (per-lead confusion counts are tabulated in the released `phase5_alert_counts.csv`). A temperature-only alert is adequate for next-day warning; a calibrated model carries useful warning out to the week that gives responders time to act. This is the primary, pre-specified result, revisited in Section 4.9.

Two cautions keep this result honest. First, the advantage is not a claim of strong classification. At the seven-day lead the model's discrimination is modest (AUPRC 0.31; Section 4.2) and at three days it is weak (0.18, barely above the 0.11 base rate) with imperfect calibration (Section 4.4); the net-benefit gain arises because the temperature-only alert crosses into negative net benefit near the operating threshold (Figure 8), so the model wins by staying useful where the temperature-only alert becomes actively harmful, not by ranking days far better. This is exactly what decision-curve analysis is designed to expose and discrimination alone would miss. Second, the operating point is deliberately alert-heavy: catching 19 of 21 high-burden days means flagging about half the warm season (83 of 175 days), a false-alarm load that net benefit prices in at the base-rate threshold but that a deploying agency would weigh against responder fatigue when choosing where on the decision curve to sit.

**Figure 8.** Decision curve for the health alert at a seven-day lead: calibrated model versus temperature-only alert versus treat-all and treat-none, plotted against the threshold probability *p_t*. At the base-rate operating point (*p_t* ≈ 0.11) the calibrated model holds positive net benefit while the temperature-only alert does not (`fig_decision_curve_L7.png`).

**Figure 9.** Net-benefit advantage of the calibrated model over the temperature-only alert, by lead, with bootstrap 95% CIs. The advantage is not significant at one day, then grows and is significant at three and seven days (`fig_netbenefit_by_lead.png`).

### 4.6 Attribution and the mechanism of the foundation-model null

Attribution explains both why the model works and why the encoder does not. In the deployed logistic model's standardised coefficients the temperature-and-heat group carried 80% of the importance, dominated by three-day cumulative heat; SHAP on the gradient-boosting surrogate agreed at 87%, so the ranking does not depend on the explainer (Table 8, Figure 10). When most of the health signal is an explicit cumulative-heat transform of the recent temperature history, a general-purpose embedding of that same history has little left to contribute, which is exactly the redundancy Section 4.3 measured. For the grid model the temperature-and-heat group was the largest block at 57%, alongside substantial seasonal and autoregressive structure, consistent with summer grid demand being only weakly heat-driven: the two outcomes share a driver but weight it very differently.

**Table 8. Importance of the temperature-and-heat driver group.** Health attribution is reported for the deployed logistic model (standardised coefficients) and for a gradient-boosting surrogate (SHAP), which agree; the grid model is shown for the surrogate.

| Model | Temperature/heat importance share | Dominant feature |
|---|---|---|
| Health red-day (deployed logistic) | 80% | 3-day cumulative heat |
| Health red-day (GBM surrogate) | 87% | 3-day cumulative heat |
| Grid demand (GBM surrogate) | 57% | heat is the largest block, alongside strong seasonal and autoregressive structure; weak overall predictability |

**Figure 10.** SHAP attribution for the health model, computed on the gradient-boosting surrogate (which agrees with the deployed logistic model's standardised-coefficient ranking), showing the dominance of three-day cumulative heat (`fig_shap_health.png`).

### 4.7 Health–grid dependence and grid predictability

Health burden and grid stress share heat as a cause but not their timing, and their severities even call for different uncertainty treatment: health excess had a heavy upper tail (generalised-Pareto shape +0.58) while grid stress was bounded (−0.45). At the event level the two were near-independent (Kendall's τ = −0.001), with an essentially empty compound-extreme quadrant (Figure 11), and the independence held in the tail, which τ alone cannot establish: χ was about 0.08 at the 90th–95th percentile, close to the asymptotic-independence value of zero. Grid demand showed no detectable within-summer coupling to heat: across twelve warm seasons of demand data (2015–2026, n = 1,361 days), the day-of-week- and trend-adjusted correlation was +0.06 with a 14-day moving-block bootstrap 95% CI of −0.03 to +0.14, where both adjustments are computed within each summer so no smoothing window reaches across the off-season. The climate features likewise did not usefully forecast national peak demand, scoring negative skill against persistence at every lead (−1.76, −0.58, −1.05 at one, three, and seven days; Figure 7b). The grid outcome is therefore a coupling-and-characterisation problem, not a joint forecast: a joint treatment earns its value from a shared view of the common driver and a correctly calibrated simultaneous-risk probability, the product of calibrated marginals under independence. Because the compound sample is tiny, we read the near-zero τ and χ as no detectable dependence rather than proof of none; the far larger Spanish series gives the reading weight (Section 4.9).

**Figure 11.** Joint distribution of daily heat-illness ED excess (health) against grid stress in the warm season, with the two 90th-percentile thresholds; the compound-extreme quadrant is essentially empty (Kendall's *τ* ≈ 0; upper tail-dependence *χ* ≈ 0.08) (`fig_joint_health_grid.png`).

### 4.8 Secondary analyses: humidity, regional exposure, and equity

Adding apparent temperature and relative humidity did not help, moving AUPRC from 0.73 to 0.68 at one day, 0.18 to 0.12 at three days, and 0.31 to 0.32 at seven days, with the three-day change significantly negative and none significantly favouring the humidity model, the seven-day uptick a point estimate whose interval spans zero (Figure 12): in a temperate maritime climate where heat episodes tend to be dry, humidity-adjusted heat stress carries no information beyond dry-bulb cumulative heat. Region-matched exposure revealed wide spatial heterogeneity in the within-summer heat-to-emergency-department coupling, from −0.28 in the North East to +0.21 in the South West, with London near zero (Figure 13); a single national series masks these differences, one reason region-matched inputs should sharpen both accuracy and any equity-focused model. On equity, across ten deprivation deciles with roughly 38 summer weeks each, the association between deprivation rank and heat-mortality slope was not significant (Spearman's ρ = +0.16, p = 0.65; Figure 14), a null best read as no detectable gradient at this power rather than evidence of none. All ten decile slopes were themselves slightly negative, which reflects the coarse weekly and ecological aggregation, in which warm-season deaths are regressed on heat at a resolution where registration timing and short-term mortality displacement blunt the acute signal, rather than any protective effect of heat; the analysis therefore speaks only to the presence or absence of a deprivation gradient, not to the sign or magnitude of the heat–mortality effect itself, for which the daily Great Britain and weekly Spanish analyses are the relevant evidence. The analysis is ecological, and a definitive test needs individual-level mortality stratified by deprivation and age.

**Figure 12.** Incremental value of humidity-based heat stress over dry-bulb temperature, by lead. The test is conservative because apparent temperature already blends temperature with humidity and wind, so the two inputs are collinear (`fig_humidity_incremental.png`).

**Figure 13.** Region-matched within-summer heat-to-emergency-department coupling across nine regions (`fig_regional_coupling.png`).

**Figure 14.** Equity by deprivation decile: heat-mortality slope against IMD decile (`fig_equity_decile.png`).

### 4.9 External concordance: Spain and a fourteen-country panel

Because the Great Britain pilot is short, we asked whether its core patterns recur in an independent, hotter, much longer record. The Spanish series spans 590 weeks from 2015 to 2026, of which 192 fall in summer, roughly eleven summers; its outcome is weekly all-cause mortality rather than daily heat-illness morbidity, so this is concordance across a related outcome at a coarser resolution, not a like-for-like replication (Table 9, Figure 15). Health extremes were again heavy-tailed and heat drove mortality (Table 9): the hottest-decile summer weeks averaged about 850 excess deaths against 74 in cooler weeks, and the largest excess weeks fell on the documented July 2022 heatwave [1]. The coupling is not a pandemic artefact: although the baseline is fitted with 2020–2022 excluded, those summers remain in the correlation sample, and removing them leaves the estimate essentially unchanged (r = +0.30, p = 3 × 10⁻⁴). Health and grid stress were again near-independent, so independence generalises beyond a winter-peaking regime, and humidity again added nothing. The one claim that did not fully transfer was the decision-curve advantage: at weekly resolution the net-benefit gain was small and not significant (+0.001, ns), consistent with an advantage that is a daily, longer-lead effect smoothed away in weekly data. Concordance on four of five claims, in a country chosen for its contrast, is the strongest available answer to the small-sample objection.

**Table 9. Great Britain to Spain concordance.** Great Britain n = 233 daily warm-season days (24 events); Spain n = 192 summer weeks over ~11 summers. This is concordance across a related outcome (daily morbidity vs weekly mortality), not a like-for-like external validation.

| Claim | Great Britain | Spain | Concordant |
|---|---|---|---|
| Health extremes heavy-tailed (GPD shape > 0) | +0.58 | +0.30 | yes |
| Heat drives health | 80–87% of importance | r = +0.29, p = 4 × 10⁻⁵ | yes |
| Health and grid near-independent (\|τ\| < 0.2; χ ≈ 0) | −0.00 | +0.01 | yes |
| Model beats temperature-only alert | +0.092 at 7-day lead (sig.) | +0.001 at weekly lead (ns) | partial |
| Humidity adds no value | null | null | yes |

**Figure 15.** Spain concordance check: weekly heat versus excess mortality, 2015–2026 (`fig_spain_heat_mortality.png`).

To test how far the heat–mortality relationship travels, we extended the two transferable health-side claims to fourteen European countries (Table 10, Figure 16). Heat drove summer mortality in twelve of the fourteen (positive correlation, *p* < 0.05; median *r* = +0.33, ranging from +0.55 in Belgium and +0.50 in Greece to +0.32 in Spain, whose re-computed value is consistent with the +0.29 of the dedicated analysis above, the small difference reflecting the panel's single-city heat series and 2015–2024 window); the two exceptions were Finland (*r* = +0.09) and Norway (*r* = −0.01), cold Nordic systems where summer heat is mild and mortality is winter-dominated. The twelve significant correlations survive a Benjamini–Hochberg false-discovery correction across the fourteen tests unchanged, so the count is not an artefact of multiple comparisons; the two Nordic nulls remain the only non-significant cases. The heat-driven-mortality claim therefore generalises broadly rather than being a feature of Great Britain or Spain alone. The heavy-tail claim did not: at weekly resolution only four of the fourteen (Belgium, Czechia, Italy, Spain) showed a positive generalised-Pareto shape, and the median across countries was slightly bounded (*ξ* ≈ −0.11). Tail heaviness thus appears specific to the outcome and its resolution rather than universal, which is worth stating plainly: the daily Great Britain morbidity tail (*ξ* = +0.58) and the Spanish weekly tail (+0.30 to +0.38) are real but should not be assumed everywhere. This wider panel strengthens the heat-drives-health claim; the health–grid independence and decision-curve results remain a Great Britain and Spain finding, because comparable open daily grid-stress series were not assembled for the full panel.

**Table 10. Multi-country external concordance of the health-side claims.** Summer heat–mortality correlation (weekly Pearson *r*) and generalised-Pareto tail shape *ξ* of weekly mortality excess, from Eurostat all-cause mortality and Open-Meteo ERA5 heat, 2015–2024, pandemic years excluded; *n* ≈ 180 summer weeks per country. "ns" marks *p* ≥ 0.05.

| Country | Heat–mortality *r* | *p* | Heat drives mortality | GPD tail *ξ* | Heavy-tailed |
|---|---|---|---|---|---|
| Belgium | +0.55 | 2 × 10⁻¹⁵ | yes | +0.29 | yes |
| Greece | +0.50 | 9 × 10⁻¹³ | yes | −0.00 | no |
| Italy | +0.48 | 1 × 10⁻¹¹ | yes | +0.16 | yes |
| Germany | +0.46 | 7 × 10⁻¹¹ | yes | −0.74 | no |
| France | +0.39 | 7 × 10⁻⁸ | yes | −0.08 | no |
| Portugal | +0.34 | 2 × 10⁻⁶ | yes | −0.15 | no |
| Czechia | +0.33 | 8 × 10⁻⁶ | yes | +0.44 | yes |
| Spain | +0.32 | 1 × 10⁻⁵ | yes | +0.38 | yes |
| Austria | +0.32 | 1 × 10⁻⁵ | yes | −0.08 | no |
| Netherlands | +0.26 | 4 × 10⁻⁴ | yes | −0.39 | no |
| Sweden | +0.22 | 3 × 10⁻³ | yes | −0.69 | no |
| Poland | +0.22 | 4 × 10⁻³ | yes | −0.36 | no |
| Finland | +0.09 | 0.25 | ns | −0.30 | no |
| Norway | −0.01 | 0.89 | ns | −0.38 | no |

**Figure 16.** Multi-country external concordance: summer heat–mortality correlation by country (weekly Pearson *r*, green where *p* < 0.05, grey where not), with the generalised-Pareto tail shape *ξ* annotated. Heat drives summer mortality in twelve of fourteen countries; the heavy upper tail is not universal (`fig_multicountry.png`).

### 4.10 Robustness and sensitivity

The headline pattern is not an artefact of a single analytical choice (Figure 17). Redefining a red day at the top 5%, 10%, and 15% of warm-season excess left it intact: seven-day AUPRC stayed near 0.25 to 0.32 and the three-day lead remained weakest at every threshold. The ablation located the signal: temperature lags alone reached a one-day AUPRC of 0.50, adding cumulative heat lifted it to 0.62, and adding seasonality to 0.81, after which further features added noise rather than skill at that lead, echoing the attribution. That last comparison is at the one-day lead, where the task is easiest and a compact eight-feature set edges the full one; at the operational three- and seven-day leads the ordering reverses and the full feature set is the best of the four (three-day AUPRC 0.18 versus 0.13 for the temperature-plus-cumulative-plus-season set, seven-day 0.31 versus 0.26). Because the pre-specified primary endpoint lives at seven days, the deployed model is the full set, fixed a priori on that basis rather than tuned to the best one-day score. And the per-fold spread makes the small-sample caveat explicit: the earliest fold carried no red days and the others one to eight, so per-fold discrimination ranged from 0.06 to 0.99 at the one-day lead, which is why we report pooled estimates with wide intervals.

**Figure 17.** (a) Feature-group ablation: a handful of heat features carry most of the discrimination. (b) Per-fold AUPRC by lead: one fold carries no events and the rest between one and eight, so per-lead point estimates are read only with their wide intervals (`fig_ablation_perfold.png`).

### 4.11 Summary of key findings

Five results carry the paper: a calibrated model extends net-beneficial warning to a seven-day lead where a temperature-only alert is worse than no alert; a single frozen pretrained encoder adds nothing over hand-built heat features in any configuration, and attribution explains why; health burden and grid stress share heat as a cause but are near-independent overall and in their extremes, so grid stress is characterised rather than forecast; humidity adds no information beyond dry-bulb heat; and four of the five patterns recur across eleven Spanish summers. Honest, decision-focused evaluation, not model scale, determined value throughout.

---

## 5. Discussion

### 5.1 Principal findings

Could a calibrated model over shared climate drivers warn earlier than a temperature-only alert, and would a single frozen pretrained foundation encoder help? The answer to the first is yes, out to a week; to the second, no, with a mechanism. All four hypotheses met the data, the fourth as an honest partial, and what decided value was the quality of the evaluation, not the size of the model.

### 5.2 The foundation-model null: mechanism and context

A negative result carries weight only if it is hard to explain away, and this one is: the encoder was compared on identical rows and folds, handed the very features it was meant to beat, then relieved of its dimensionality handicap, and still did not clear the pre-set bar. Attribution supplied the reason: when roughly four-fifths of the health signal is an explicit cumulative-heat transform of the recent temperature history, a general-purpose embedding of that history largely re-encodes what the features already state. The reading generalises only that far: where domain features already encode the governing physics, a frozen foundation model with a light head should be tested fairly before deployment, not assumed to help; foundation models are not claimed never to help, and fine-tuning on long, multi-region data remains open. This carries into a climate–health decision task two convergent findings from adjacent literatures: that flexible models seldom beat a well-specified logistic regression under unbiased evaluation [16], and that removing or replacing the pretrained large-model component of recent time-series forecasters leaves accuracy unchanged or better [26]. It complements the weather-model gains from emphasising extremes [10] that convert into avoided deaths [11]: those gains live in the meteorological forecast, this null one step downstream, where a compact feature set already carries the signal. A different encoder family [14,15] or a fine-tuned variant is the natural next test.

### 5.3 Near-independence and what a joint system actually buys

The most counter-intuitive result is that coupling the two hazards does not help through co-occurrence, because they almost never co-occur. This overturns the intuitive case for a joint warning system without emptying it: a joint treatment buys a shared representation of the common driver and a correctly calibrated simultaneous-risk probability, which matters because a system built on assumed co-occurrence would misprice compound risk. We are careful about what the grid side does and does not deliver here: national peak demand was not usefully forecastable from the climate features (negative skill against a persistence baseline at every lead, Section 4.7), so the grid contribution is the independence finding and a defined product-of-marginals joint probability, not an evaluated joint forecast or a costed operational joint policy, both of which remain future work. The same near-independence in summer-peaking Spain, where heat might be expected to bind health and demand more tightly, strengthens the reading. Even so, a coordinated alert that fires when either marginal risk is elevated would still have value for cross-sector planning.

### 5.4 Implications for operational heat–health warning

Temperature-led alerting suits short horizons, but its decision value decays, and by a week ahead a temperature-only alert can be worse than silence; judging alerts by net benefit rather than discrimination alone recovers useful warning at that horizon [20]. The comparison is deliberately conservative: England's deployed service is already impact-based [8], so our comparator is a temperature-only analogue and the reported gain is the headroom a calibration-and-decision lens opens over threshold logic, not a critique of the operational service. Regional heterogeneity adds a caution: a single national temperature is a coarse exposure, and region-matched inputs should sharpen both accuracy and any equity-focused extension.

### 5.5 Strengths and methodological implications

The study is a worked example of an evaluation discipline the applied literature applies unevenly: leakage-controlled rolling-origin validation, within-fold preprocessing, calibration by slope and intercept, decision-curve net benefit, a pre-registered fair-test rule, and one confirmatory endpoint [18,19,21]. The leakage control extends to the season boundaries: because the modelling set stitches together separate warm seasons, every forecast target is verified to fall the intended number of calendar days after its origin, so no label is ever carried across the off-season gap into a training or test row. Its strengths follow from that discipline, not from scale: the central null is explained mechanistically and tested fairly rather than as a straw baseline; the primary claim rests on a pre-specified endpoint with confidence intervals, a block bootstrap, and Spanish concordance, not fragile per-lead estimates; and because the whole pipeline runs from open data in one seeded notebook that checks its own headline numbers, the claims are verifiable, not asserted. A fair frozen-encoder comparison against strong domain features is cheap and should precede adopting a pretrained backbone.

### 5.6 Limitations

Several limits bound these conclusions, the sample tightest of them. The Great Britain health signal covers two summers, 233 warm-season days with 24 red days, so intervals are wide and per-lead point estimates unstable; hence the reliance on the pre-specified endpoint, its interval and block bootstrap, and the Spanish concordance. That thin sample also limits calibration: expected calibration error reached about 0.09 at the seven-day lead and the three-day calibration slope fell to 0.32, so the predicted probabilities are usable but not sharp, which is why the operational claim rests on decision-curve net benefit rather than on calibration or discrimination alone. The target is a syndromic morbidity surge rather than mortality, measured against national rather than gridded temperature, so the exposure is coarse and the outcome a proxy for the clinical burden of ultimate interest. The short window forces an assumption of stationary exposure–response, cannot capture within-season adaptation, and the primary decision-curve model is fitted on Great Britain alone. Heat is treated in isolation, not alongside compounding hazards such as wildfire smoke or drought, and the red-day threshold, though fixed in advance, is a decile cut whose level is a design choice, with sensitivity reported. The tail and joint-alert results rest on a thin compound sample, demonstrated rather than validated at the extreme, and the equity analysis is ecological, its decile-level null reflecting limited power rather than evidence of no gradient.

On external validity, the checks are concordance across a related outcome (weekly mortality), not a like-for-like validation with a transferred model; the fourteen-country panel broadens the heat-drives-mortality claim but, at weekly resolution, does not test the daily decision-curve advantage, and the health–grid independence result remains a Great Britain and Spain finding because comparable open daily grid-stress series were not assembled for the wider panel. That weekly resolution, which smooths the acute daily signal, is the most likely reason the decision-curve advantage did not transfer to Spain, and the heavy-tail shape that holds in Britain and Spain was not reproduced in most of the panel, so it should be read as outcome- and resolution-specific rather than universal.

On scope and deployment, the foundation-model claim covers one encoder family in a frozen, light-head regime, not full fine-tuning, so the null speaks to frozen reuse only. The evaluation is retrospective, on observed drivers rather than operational ensemble forecasts, and because the live feeds keep updating, a dated snapshot reproduces the exact numbers. The findings should generalise where a compact feature set already encodes the governing driver and may not where it does not; and the aggregate open data raise no privacy concern but cannot speak to individual-level inequity, which a fair deployment would need to examine directly.

### 5.7 Future directions

These limits map onto a concrete agenda. Most valuable is more data at daily resolution: further summers of the Great Britain series and a daily second country using national mortality, already wired as an optional path in the released pipeline, which would stabilise discrimination estimates and test whether the decision-curve advantage holds at daily resolution elsewhere. Sharper exposure needs gridded regional temperature and humidity; a definitive equity analysis needs individual- or decile-and-age-stratified mortality over a longer window. The foundation-model question deserves additional encoder families and a fine-tuned variant, testing whether the frozen-regime null survives task-specific training. Operational use needs a formal cost–benefit calibration of the alert threshold and observed drivers replaced by ensemble weather forecasts; a third region, for example a United States electricity market, would test generality beyond Europe. None of these is needed to support the claims made here.

---

## 6. Conclusion

Heat fills emergency departments and strains power systems, yet the warnings for each are built separately. On fully open data for Great Britain, with Spain for contrast, a calibrated model over shared climate drivers stays net-beneficial a week ahead, where a temperature-only alert is worse than no alert, and does so without help from a frozen foundation-model encoder, which attribution shows to be redundant once the governing quantity is already an explicit feature. Health burden and grid stress share heat as a cause but not their timing, so a joint system earns its value from a shared view of the driver and a calibrated joint probability, and grid stress at these leads is better characterised than forecast; four of five patterns recur across eleven Spanish summers, and heat drives summer mortality in twelve of fourteen European countries. The contribution is less a single model than a demonstration that, in a strongly temperature-driven problem, honest, calibrated, decision-focused evaluation decides value more than model scale: a modest model tuned to local data and judged by its decision value may serve an agency better than a general pretrained backbone off the shelf; here that backbone proved redundant rather than harmful. Settling where that boundary lies, with more data and a fair test of fine-tuning, is the work this pilot sets up.

---

## 7. Data and code availability

**Data availability.** All data are public and openly licensed; no restricted access is needed to reproduce any result: Central England Temperature (Met Office Hadley Centre); electricity demand and operating margin (National Energy System Operator, `api.neso.energy`); heat-illness emergency-department and NHS 111 surveillance (UK Health Security Agency dashboard, `api.ukhsa-dashboard.data.gov.uk`); weekly deaths by deprivation decile (Office for National Statistics); Spanish and further European weekly all-cause mortality (Eurostat, `ec.europa.eu/eurostat`), electricity demand (Red Eléctrica de España, `apidatos.ree.es`), and reanalysis heat fields (the open ERA5 archive and the keyless Open-Meteo ERA5 archive, `archive-api.open-meteo.com`). Because the surveillance feeds update continuously, a dated snapshot of the exact inputs behind the reported figures is provided with the code. Credentialed sources (Copernicus Climate Data Store ERA5, CEDA HadUK-Grid, ISCIII MoMo daily mortality) are wired as optional gated cells and are not needed for any result here.

**Code availability.** The full analysis code is available from the corresponding author upon reasonable request. It consists of a single self-contained notebook (`F4_full_research.ipynb`) that fetches every dataset live, fixes a global random seed (42), regenerates every figure and table, and ends with automated assertions that check the headline numbers, together with an offline script (`regen_from_snapshot.py`) that reproduces every result from the dated input snapshot without any network access. A pinned requirements file (`requirements.txt`) records the exact package versions behind the reported numbers. The specialised model runs on CPU in minutes, the optional encoder on a single GPU, reproducible up to the minor nondeterminism of GPU embedding.

## 8. Declarations

**Ethics approval.** Not required. The study is a secondary analysis of publicly released, aggregate, non-identifiable surveillance and administrative statistics, with no human participants, samples, or interventions.

**Consent.** Not applicable; no individual-level or identifiable data were used.

**Funding.** [To be completed by the authors.]

**Competing interests.** The authors declare no competing interests.

**Author contributions.** [To be completed using CRediT roles.] All authors read and approved the final manuscript.

**Acknowledgments.** [Optional; to be completed.] The authors thank the Met Office, the National Energy System Operator, the UK Health Security Agency, the Office for National Statistics, Eurostat, and Red Eléctrica de España for maintaining the open data used here.

**Reporting.** A completed TRIPOD+AI [25] reporting checklist for prediction models accompanies the submission (`F4_TRIPOD_checklist.md`); the observational data are described in line with STROBE where applicable.

---

## References

1. Ballester J, Quijal-Zamorano M, Méndez Turrubiates RF, et al. Heat-related mortality in Europe during the summer of 2022. Nature Medicine. 2023;29(7):1857–1866. doi:10.1038/s41591-023-02419-z.
2. Gasparrini A, Guo Y, Hashizume M, et al. Mortality risk attributable to high and low ambient temperature: a multicountry observational study. The Lancet. 2015;386(9991):369–375. doi:10.1016/S0140-6736(14)62114-0.
3. Vicedo-Cabrera AM, Scovronick N, Sera F, et al. The burden of heat-related mortality attributable to recent human-induced climate change. Nature Climate Change. 2021;11:492–500. doi:10.1038/s41558-021-01058-x.
4. Gasparrini A, Masselot P, Quijal-Zamorano M, et al. Heat-related mortality in Europe during 2023 and the role of adaptation in protecting health. Nature Medicine. 2024;30:1618–1626. doi:10.1038/s41591-024-03186-1.
5. Masselot P, Quijal-Zamorano M, Ballester J, et al. Heat-related mortality in Europe during 2024 and health emergency forecasting to reduce preventable deaths. Nature Medicine. 2025 (advance online publication).
6. Masselot P, Mistry MN, Rao S, et al. Estimating future heat-related and cold-related mortality under climate change, demographic and adaptation scenarios in 854 European cities. Nature Medicine. 2025;31:1294–1302. doi:10.1038/s41591-024-03452-2.
7. Shah Saki A, Anagnostou EN, Wanik DW, et al. A multi-year analysis of the impact of heatwaves and compound weather events on power outages. Scientific Reports. 2025;15:15065. doi:10.1038/s41598-025-15065-x.
8. UK Health Security Agency, Met Office. Weather-Health Alerting System: Heat-Health Alerts for England. UKHSA; 2024. Available from the UKHSA data dashboard.
9. World Meteorological Organization, World Health Organization. Heatwaves and Health: Guidance on Warning-System Development. WMO-No. 1142. Geneva: WMO and WHO; 2015. (See also the WMO Early Warnings for All initiative on extreme heat.)
10. Lopez-Gomez I, McGovern A, Agrawal S, Hickey J. Global extreme heat forecasting using neural weather models. Artificial Intelligence for the Earth Systems. 2023;2(1):e220035.
11. Shrader JG, Thies S, Bakkensen L, Linsenmeier M, Lemoine D. Weather forecasts become more important for reducing mortality as the climate warms. Proceedings of the National Academy of Sciences. 2026;123:e2523372123.
12. Ansari AF, Stella L, Turkmen C, et al. Chronos: learning the language of time series. Transactions on Machine Learning Research. 2024. arXiv:2403.07815.
13. Das A, Kong W, Sen R, Zhou Y. A decoder-only foundation model for time-series forecasting. Proceedings of the 41st International Conference on Machine Learning (ICML). 2024.
14. Woo G, Liu C, Kumar A, Xiong C, Savarese S, Sahoo D. Unified training of universal time series forecasting transformers. Proceedings of the 41st International Conference on Machine Learning (ICML). 2024. arXiv:2402.02592.
15. Goswami M, Szafer K, Choudhry A, Cai Y, Li S, Dubrawski A. MOMENT: a family of open time-series foundation models. Proceedings of the 41st International Conference on Machine Learning (ICML). 2024. arXiv:2402.03885.
16. Christodoulou E, Ma J, Collins GS, Steyerberg EW, Verbakel JY, Van Calster B. A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models. Journal of Clinical Epidemiology. 2019;110:12–22. doi:10.1016/j.jclinepi.2019.02.004.
17. Gasparrini A, Armstrong B, Kenward MG. Distributed lag non-linear models. Statistics in Medicine. 2010;29(21):2224–2234. doi:10.1002/sim.3940.
18. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns. 2023;4(9):100804. doi:10.1016/j.patter.2023.100804.
19. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Medicine. 2019;17:230. doi:10.1186/s12916-019-1466-7.
20. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Medical Decision Making. 2006;26(6):565–574. doi:10.1177/0272989X06295361.
21. Vickers AJ, van Calster B, Steyerberg EW. Net benefit approaches to the evaluation of prediction models, molecular markers, and diagnostic tests. BMJ. 2016;352:i6. doi:10.1136/bmj.i6.
22. Coles S. An Introduction to Statistical Modeling of Extreme Values. London: Springer; 2001.
23. Lundberg SM, Lee SI. A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems (NeurIPS). 2017;30:4765–4774.
24. Serfling RE. Methods for current statistical analysis of excess pneumonia-influenza deaths. Public Health Reports. 1963;78(6):494–506.
25. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378.
26. Tan M, Merrill MA, Gupta V, Althoff T, Hartvigsen T. Are language models actually useful for time series forecasting? Advances in Neural Information Processing Systems (NeurIPS). 2024;37. arXiv:2406.16964.

*Author lists for references marked with abbreviated authors should be verified against the source record before final submission.*
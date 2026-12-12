# PM-07 pre-registration: how much do evaluation-protocol choices change model rankings on N-CMAPSS?
Fixed 11 Dec 2026, before any PM-07 data was prepared or any model was run on real data (local smoke tests on a fake file with the N-CMAPSS layout excepted; their numbers are never used). Changes after this date go in `DEVIATIONS.md` with date and reason.
Author: Jobin Varghese (sole); Nirmal Gaud acknowledged. Gap G5 (`02_Gap_Matrix.md`), dataset D1 (`03_Dataset_Catalogue.md`).

## 1. Claim (one primary question)
On the realistic turbofan benchmark N-CMAPSS (arias2021ncmapss), **how often does a single, commonly varied evaluation-protocol choice reverse the ranking of RUL models, beyond what seed noise alone does?** The six choices are the RUL cap, the input window length, the unit split, which test points are scored (all cycles vs a C-MAPSS-style single truncation point vs the late-life region), whether the truth is capped, and the metric (RMSE, MAE, NASA score, PHM 2021 score, α-λ accuracy, prognostic horizon).

The contribution is an **evaluation-protocol study**, not a new model. The models are deliberately simple and cheap (§5), because the claim is about the protocol.

### Position relative to existing and sibling work (anti-salami)
| Work | What it does | How PM-07 differs |
|---|---|---|
| ramasso2014cmapss | Review of how methods were evaluated on C-MAPSS | PM-07 measures the effect, on N-CMAPSS, with statistics |
| cheng2026cruisebench (arXiv 2607.19380) | Cruise-stage N-CMAPSS benchmark; 4 sequence models, 5 seeds; ablations show RUL cap and downscaling change the numbers | PM-07 quantifies *ranking reversals* against a seed-noise floor, over 9 sub-datasets and 6 factors including evaluation-side ones (test points, capped truth, metric); no new benchmark is proposed |
| gupta2026normaudit (engrXiv 10.31224/8145), adeel2026normcmapss (arXiv 2611.28759), gerea2026cmapssbench (Appl. Sci.) | Factorial / multi-seed protocol audits on **C-MAPSS** (normalisation, cap, window) | PM-07 uses N-CMAPSS only (C-MAPSS is reserved for Papers 1–2), and its primary outcome is ranking reversal beyond seed noise, not RMSE variation |
| **Paper 1** (own, C-MAPSS) | RUL with uncertainty → maintenance-decision rule | No UQ, no decision rule, no C-MAPSS |
| **PM-04** (series) | Foundation models vs tuned baselines on N-CMAPSS under **one fixed** protocol (uncapped, L = 64, official split, all-cycle RMSE) | PM-07 holds the models fixed and varies the protocol. It reuses PM-04's data source and cycle-level preprocessing (cited as shared code), but no PM-04 result |
| **PM-09** (series, in preparation) | OOD stress test of physics-informed vs pure DL on N-CMAPSS (unseen flight classes) | PM-07 has no physics-informed models and no OOD splits: every split stays inside one sub-dataset; flight-class or cross-sub-dataset transfer is out of scope |

## 2. Data
N-CMAPSS (arias2021ncmapss), read on Kaggle from `bishals098/nasa-cmapss-2-engine-degradation` (the same copy PM-04 uses; file names as in the NASA PCoE release; Kaggle licence field "U.S. Government Works"). **9 sub-datasets** enter the statistics: DS01-005, DS02-006, DS03-012, DS04, DS05, DS06, DS07, DS08a-009, DS08c-008. DS08d-010 is excluded in advance (cheng2026cruisebench report that its HDF5 file cannot be read; the notebook only logs whether it opens). SHA-256 of every file used is computed on Kaggle (`results/data_manifest.json`).

**Representation (fixed; same as PM-04 §3 so the two papers share one preprocessing):** one vector per flight cycle = cycle mean of the 14 measured sensors `X_s`, with operating-condition effects removed by a ridge regression on the cycle means and SDs of the 4 scenario descriptors `W` and the flight class `Fc`, fitted on the first 10 cycles of the development units only; 14 standardised residual channels. Targets from `Y` (cycle-level RUL). Health state `hs` (column 4 of `A`) gives each unit's **knee cycle** = first cycle whose mean `hs` < 0.5. No virtual sensors, no `T` health parameters, no cycle index as an input feature (the input window still shows the model how much history exists, §4).

## 3. Protocol factors
### 3a. Factors that change training (full factorial: 3 × 4 × 3 = 36 training protocols per sub-dataset)
| Factor | Levels | Notes |
|---|---|---|
| Unit split | **official** (NASA dev/test units; 1 validation dev unit, 2 if ≥ 8, rotated by seed); **grouped** (dev + test units pooled, per seed a random 30 % of units (≥ 2) is test, 1–2 units validation, rest training); **leaky** (pooled windows split at random 70/10/20 across units, the common mistake) | official and grouped enter the primary test; leaky is reported separately (§7, S4) |
| RUL cap (training target) | **none**; **80**; **50** cycles; **knee** (unit-specific: target held at its value at the knee cycle) | N-CMAPSS lives are ~60–100 cycles, so the C-MAPSS default of 125 equals "none" and is not a separate level |
| Window length L (cycles) | **5**, **15**, **30** | shorter histories are left-padded and masked |

### 3b. Factors that change only the scoring (computed from saved predictions; no retraining)
| Factor | Levels |
|---|---|
| Test points | **all** (every cycle of every test unit); **trunc** (C-MAPSS style: one point per test unit drawn uniformly from its cycles, one draw per seed); **late** (only points with true RUL ≤ 30 cycles) |
| Truth | **true** RUL; **capped** (truth capped the same way as the training target; only differs from "true" when cap ≠ none) |
| Metric | RMSE; MAE; NASA asymmetric score (saxena2008cmapss; mean of exp(−d/13)−1 for early and exp(d/10)−1 for late predictions); PHM 2021 Data Challenge score = 0.5·RMSE + 0.5·NASA score (phm2021challenge); α-λ accuracy (saxena2010metrics; α = 0.2, λ ∈ {0.25, 0.5, 0.75}); prognostic horizon PH/EOL (saxena2010metrics; α = 0.1·EOL). α-λ and PH need trajectories, so they are scored for "all" and "late" only |

**Reference protocol R0** = official split, no cap, L = 15, all points, true truth, RMSE.

## 4. Models (fixed: 7, simple and CPU-cheap)
| Model | Input | Tuned |
|---|---|---|
| **Age** baseline: RUL̂ = max(mean training EOL − cycle, 0), then the training cap | cycle index only | no |
| **Ridge** | window features | yes |
| **ExtraTrees** (geurts2006extratrees) | window features | yes |
| **LightGBM** (ke2017lightgbm) | window features | yes |
| **MLP** | window features | yes |
| **1-D CNN** | window (14 channels + mask) | yes |
| **GRU** (cho2014gru) | window (14 channels + mask) | yes |
Window features (per channel: last value, mean, SD, least-squares slope over the valid part of the window) + fraction of the window that is real history = 57 features. Neural models: Adam, batch 64, ≤ 40 epochs, early stopping (patience 5) on validation RMSE in the training-target space, target scaled by 1/100. Predictions are clipped at 0.

## 5. Equal tuning budget
Every tuned model gets **12 random-search trials** (bergstra2012random) per sub-dataset, run once at **R0** with seed 0 and scored on validation RMSE (never test). The chosen configuration is then fixed for all 36 training protocols and all seeds (tuning once and transferring is itself what most papers do; it is stated as a design choice and a limitation). Search spaces are in `code/pm07.py::SPACES` and are frozen with this document. Tuning seconds are reported per model.

## 6. Seeds and size
10 seeds (0–9) per sub-dataset × training protocol × model. Seed controls the validation unit (official), the unit partition (grouped), the window partition (leaky), model initialisation / bagging, and the truncation draw. Total: 9 sub-datasets × 36 protocols × 6 tuned models × 10 seeds = 19,440 model fits (+ the Age baseline) and 648 tuning trials. Every fit uses 1 CPU thread; designed for a Kaggle **CPU** session (no GPU quota).

## 7. Outcomes and statistics (fixed)
Ranking of the 7 models on sub-dataset d under protocol p: by the mean over seeds (lower is better for RMSE, MAE, NASA, PHM21; higher for α-λ and PH). Discordance D(a, b) between two score vectors = fraction of the 21 model pairs ordered oppositely (ties count ½) = (1 − Kendall τ_a)/2 (kendall1938tau).

**Primary outcome: excess ranking discordance per factor.** Seeds are split into two disjoint halves A and B (5 + 5), 200 random half-splits. For each pair of protocols (p, q) that differ in **exactly one factor**:
  ΔF = mean over half-splits of [ D(p_A, q_B) − ½ (D(p_A, p_B) + D(q_A, q_B)) ].
The subtracted term is the **seed-noise floor**: the discordance between two disjoint seed sets under the *same* protocol. ΔF is averaged over all such pairs within d, giving ΔF_d; then over the 9 sub-datasets. Six factors are tested: cap, window, split (official vs grouped), test points, truth (pairs with cap ≠ none only), metric (pairs where both metrics are defined).
- **H1 (primary), per factor:** one-sided Wilcoxon signed-rank test of ΔF_d > 0 over the 9 sub-datasets, Holm-corrected over the 6 factors; 95 % CI of mean ΔF by cluster bootstrap over sub-datasets (2,000 resamples). A factor is declared **ranking-relevant** if the Holm-adjusted p < 0.05 **and** mean ΔF ≥ 0.05 (at least 5 % of model pairs reverse beyond seed noise).
- Same analysis with the **top-1 flip** (best model changes) as the outcome (secondary).
**Secondary analyses**
- S1. Friedman test + Nemenyi post-hoc (demsar2006stats) on the 7 models over the 9 sub-datasets, for every protocol; critical-difference diagrams for R0 and the one-factor-changed neighbours of R0; count of protocols in which the Friedman-best model, or the set of models not significantly worse than it, differs from R0.
- S2. Effect sizes on the metric itself: ratio of RMSE between levels of each factor (e.g. capped vs true truth, trunc vs all), geometric mean over sub-datasets and models with bootstrap 95 % CI.
- S3. Variance decomposition of log RMSE (all points, true truth): OLS ANOVA with sub-dataset, model, cap, L, split and the model × factor interactions; partial η². Model × protocol interactions are what produce reversals.
- S4. Leaky split: RMSE inflation vs the grouped split (ratio, CI) and ΔF for leaky vs grouped. Reported separately because it is a known error, not a legitimate choice.
- S5. Bayesian signed-rank test (benavoli2017bayes, `baycomp`, ROPE ±1 % relative RMSE) of the R0 winner vs runner-up under R0 and under each one-factor neighbour of R0, over sub-datasets × seeds: does a "model X beats Y" claim survive the change?
- Per sub-dataset × protocol × model: mean ± SD over seeds and a 95 % percentile-bootstrap CI (10,000 resamples).

## 8. Controls and failure handling
- Test units (or, for leaky, test windows) are never used for normalisation, tuning or early stopping. The operating-condition normaliser is fitted on official dev units only, for all splits (it uses no RUL information).
- A failed fit (NaN, exception) is retried once with a different initialisation seed offset; if it fails again it is logged as failed, counted in the report, and that model is dropped from the rankings of that cell **only if** fewer than 8 of 10 seeds succeed (then the cell is reported as incomplete).
- If a sub-dataset file cannot be read, it is reported as missing; no substitute is added without a DEVIATIONS entry.

## 9. Outputs
`results/` from Kaggle: `cells/<ds>__<split>__<cap>__L<L>__<model>.npz` (predictions for all seeds), `tuning/*.json`, `metrics_long.csv`, `table_primary.csv`, `table_*`, figures, `data_manifest.json`, `SUMMARY.md`; then `RESULTS_SUMMARY.md` here. Code: GitHub `jobinvargheset/pm07-ncmapss-protocol` + Zenodo DOI (template `_template_new_paper`).

## 10. Known limitations (stated in advance)
Cycle-mean aggregation discards within-flight dynamics (most N-CMAPSS deep-learning papers use sample-level windows; cheng2026cruisebench show that this granularity matters too); the models are small, so the study says how much protocols reorder *simple* models, not state-of-the-art ones; hyperparameters are tuned once at R0; the 9 sub-datasets share one simulator and are not fully independent; the PHM 2021 score is applied per sub-dataset, not on the challenge's hidden test set.

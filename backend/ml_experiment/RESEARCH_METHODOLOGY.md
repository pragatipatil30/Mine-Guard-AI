# MineGuard AI — ML Experiment Methodology

## 1. Purpose

This document records the exploratory machine-learning experiment conducted for the MineGuard AI Ground Penetrating Radar (GPR) research prototype.

The experiment compares three approaches to ranking unusual GPR traces:

1. Existing robust profile-relative baseline.
2. Buffered cross-fitted PCA reconstruction error.
3. Isolation Forest with spatially blocked evaluation.

The purpose is to compare trace-level novelty rankings. This experiment does not establish confirmed landmine detection.

## 2. Dataset and profiles

The experiment uses five profiles from the Stadler et al. GPR research dataset.

| Profile | Dataset file | Traces |
|---|---|---:|
| Canister in sand, 0 cm | NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM.DAT | 51 |
| Canister in sand, 7 cm | NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM.DAT | 51 |
| Canister in sand, 16 cm | NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM.DAT | 51 |
| Metal plate in sand/silty clay | NEW_PROFILES_LEHM_0_GRAD_MP_PLUS_0CM_NEW_DEBYE_2023_2.DAT | 51 |
| Mortar shell in gravel | NEW_PROFILES_SCHOTTER_0_GRAD_MOERSER_SCHOTTER_MOERSER_0GRAD.DAT | 51 |

Each raw profile contains 51 traces and 7,791 samples per trace.

The experiment retains 255 trace records across the five profiles. Profiles are analyzed separately rather than pooled.

## 3. Feature extraction

Ten numeric features are used for each trace:

- RMS amplitude
- Maximum absolute amplitude
- Window 0 RMS
- Window 1 RMS
- Window 2 RMS
- Window 3 RMS
- Window 4 RMS
- Window 5 RMS
- Window 6 RMS
- Local RMS contrast

The validation record confirms that the feature CSV matches raw-data recomputation and that category, filename and trace-number identifiers are not used as model features.

## 4. Methods

### 4.1 Robust profile-relative baseline

The existing baseline uses signal statistics, including local RMS contrast, maximum absolute amplitude, RMS amplitude and five-nanosecond window energy.

Its scores are relative to the profile being analyzed. They are not probabilities or calibrated target-detection confidence values.

### 4.2 PCA reconstruction error

PCA is used as a dimensionality-reduction and reconstruction-based novelty method.

The selected reference configuration uses two components. Evaluation uses buffered cross-fitting with contiguous spatial held-out blocks and a two-trace buffer.

PCA component sensitivity was also examined for one through five components.

### 4.3 Isolation Forest

Isolation Forest is used to produce exploratory trace-level novelty rankings from the ten numeric signal features.

The experiment uses held-out novelty percentiles. Each held-out trace's novelty score is compared against the corresponding fold's training novelty scores.

The term "blocked" refers to the spatially blocked evaluation procedure. It does not mean that the Isolation Forest method failed to run.

## 5. Experiment configuration

| Setting | Value |
|---|---:|
| Execution result | completed_with_isolation_forest |
| Scikit-learn version | 1.6.1 |
| Primary random seed | 42 |
| Number of estimators | 100 |
| Number of contiguous folds | 5 |
| Buffer traces | 2 |
| Profiles | 5 |
| Retained trace records | 255 |
| Numeric features per trace | 10 |
| PCA reference components | 2 |

The successful Isolation Forest experiment was executed in the Colab environment. A separate Windows run without the required dependency is retained in the `blocked_iforest` folder and is not used as the successful experiment result.

## 6. Method comparison

Spearman rank correlation and top-five overlap are used to compare the resulting rankings.

| Profile | IF vs baseline | IF vs PCA | IF-baseline top-five overlap | IF-PCA top-five overlap |
|---|---:|---:|---:|---:|
| Canister sand, 0 cm | 0.914 | 0.828 | 2 | 2 |
| Canister sand, 7 cm | 0.865 | 0.899 | 3 | 3 |
| Canister sand, 16 cm | 0.941 | 0.849 | 2 | 0 |
| Metal plate | 0.700 | 0.323 | 4 | 4 |
| Mortar shell | 0.927 | 0.851 | 4 | 4 |

These values describe agreement between rankings, not predictive performance.

The results show that agreement varies by profile and method. In particular, the metal plate profile has lower rank correlation between Isolation Forest and PCA than the other profiles.

## 7. Random-seed sensitivity

Isolation Forest rankings were compared using seeds 7, 21, 42 and 84. Seed 42 is the primary reference.

Across the alternative seeds and profiles, Spearman correlation with the primary ranking ranges approximately from 0.919 to 0.987.

The overall rankings are reasonably consistent across these runs, but top-five overlap varies. Therefore, the exact traces appearing in a top-five list should not be treated as perfectly stable.

## 8. Validation and limitations

The experiment has the following limitations:

- No trace-level ground-truth labels are available or used.
- Accuracy, precision, recall and F1 are not calculated.
- Novelty rankings are exploratory and are not target detections.
- Only 51 traces are available per profile.
- Neighboring traces may be spatially correlated.
- All retained profiles contain targets; there is no target-free baseline.
- Different target and soil profiles are analyzed separately, not pooled.

Consequently, the experiment does not establish detection accuracy, generalization to unseen target-free environments, or operational landmine-detection capability.

Further work requires labelled trace-level data, target-free background profiles, broader environmental coverage and independent validation.

## 9. Reproducibility and result files

The backend serves the successful Colab experiment reports from:

`backend/ml_experiment/blocked_iforest/colab_success/`

| File | Contents |
|---|---|
| `run_summary.json` | Configuration, validation, profile details and limitations |
| `method_comparison.csv` | Pairwise ranking comparisons |
| `per_profile_rankings.csv` | Trace-level novelty rankings |
| `seed_sensitivity.csv` | Random-seed stability results |

The root-level files in `blocked_iforest` record a separate Windows run where the Isolation Forest dependency was unavailable. The successful Colab reports are stored separately in its `colab_success` subfolder.

## 10. Research interpretation

MineGuard AI is a GPR signal-analysis research prototype. Its anomaly and novelty scores help users explore unusual signal patterns and compare analytical methods.

These scores are relative statistical rankings. They are not probabilities, mine classifications or confirmed buried-object detections.

The current experiment is an exploratory comparison of signal-analysis methods, not a validated landmine-detection system.

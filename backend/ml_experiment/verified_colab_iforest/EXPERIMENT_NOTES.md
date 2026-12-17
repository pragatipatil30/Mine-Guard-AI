# MineGuard AI — Isolation Forest Experiment

## Experiment status
Completed successfully using scikit-learn 1.6.1.
Results are stored in `backend/ml_experiment/verified_colab_iforest/`.

## Methodology
- Algorithm: Isolation Forest
- Number of estimators: 100
- Primary random seed: 42
- Sensitivity seeds: 7, 21, 42, 84
- Validation: 5 contiguous spatial held-out folds
- Spatial buffer: 2 traces
- Contamination: auto
- No threshold-based classifications are reported.

## Input features
Ten numerical signal features per trace:
- RMS amplitude
- Maximum absolute amplitude
- Eight window RMS measurements
- Local RMS contrast

## Validation approach
Each held-out trace receives a novelty score using
the Isolation Forest decision function.

The reported held-out score is the percentile of that
novelty score (-score_samples) relative to the
corresponding fold's training novelty scores.

## Interpretation
The experiment produces exploratory, profile-relative
novelty rankings. These rankings help compare unusual
signal patterns across traces.

They do not establish that a trace contains a landmine
or any other specific buried object.

## Evaluation limitations
- No trace-level ground-truth labels are available or used.
- Accuracy, precision, recall and F1 are not calculated.
- Only 51 traces are available per profile.
- Neighboring traces may be correlated.
- All retained profiles contain targets.
- No target-free baseline is available.
- Different target and soil profiles are analyzed separately.

## Reproducibility
The primary seed is 42. Additional runs use seeds
7, 21 and 84 to examine ranking stability.

The experiment outputs are:
- per_profile_rankings.csv
- method_comparison.csv
- seed_sensitivity.csv
- run_summary.json

## Research disclaimer
MineGuard AI is a research prototype. Its anomaly scores
are relative statistical rankings, not probabilities,
mine classifications, or confirmed buried-object detections.

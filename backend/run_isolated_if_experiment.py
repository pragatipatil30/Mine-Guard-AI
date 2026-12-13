"""Blocked spatial Isolation Forest experiment for retained MineGuard profiles.

This script reads existing REFLEXW files and feature CSV only. It writes experiment
artifacts to backend/ml_experiment/blocked_iforest/ and never edits source data.
"""
from __future__ import annotations

import csv
import json
import sys
import traceback
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "dataset" / "Stadler_et_al_publication_data" / "Radargram_data"
FEATURE_CSV = Path(__file__).resolve().parent / "ml_experiment" / "trace_features.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "ml_experiment" / "blocked_iforest"

RETAINED_PROFILES = [
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM.DAT"),
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM.DAT"),
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM.DAT"),
    (
        "metal_plate_sand_silty_clay",
        "NEW_PROFILES_LEHM_0_GRAD_MP_PLUS_0CM_NEW_DEBYE_2023_2.DAT",
    ),
    (
        "mortar_shell_gravel",
        "NEW_PROFILES_SCHOTTER_0_GRAD_MOERSER_SCHOTTER_MOERSER_0GRAD.DAT",
    ),
]
FEATURE_COLUMNS = [
    "rms_amplitude",
    "maximum_absolute_amplitude",
    "window_0_rms",
    "window_1_rms",
    "window_2_rms",
    "window_3_rms",
    "window_4_rms",
    "window_5_rms",
    "window_6_rms",
    "local_rms_contrast",
]
EXPECTED_ROWS = 255
EXPECTED_TRACES_PER_PROFILE = 51
BLOCK_COUNT = 5
BUFFER_TRACES = 2
PRIMARY_SEED = 42
SENSITIVITY_SEEDS = [7, 21, 42, 84]
N_ESTIMATORS = 100

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anomaly_analysis import (  # noqa: E402
    _contiguous_spatial_folds,
    extract_trace_features,
    score_pca_novelty,
    score_profile_features,
)
from gpr_reader import read_reflexw_profile  # noqa: E402


def _average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    if np.std(left_ranks) == 0 or np.std(right_ranks) == 0:
        return None
    value = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    return value if np.isfinite(value) else None


def _descending_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def _top_five_overlap(left: np.ndarray, right: np.ndarray) -> int:
    left_top = set(np.argsort(-left, kind="stable")[:5].tolist())
    right_top = set(np.argsort(-right, kind="stable")[:5].tolist())
    return len(left_top & right_top)


def _read_and_validate_profiles() -> list[dict[str, Any]]:
    if not FEATURE_CSV.is_file():
        raise FileNotFoundError(f"Existing feature CSV not found: {FEATURE_CSV}")

    with FEATURE_CSV.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required_columns = {
            "profile_id", "category", "filename", "trace_number", "distance_m",
            *FEATURE_COLUMNS,
        }
        missing = sorted(required_columns - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Feature CSV is missing required columns: {missing}")
        all_rows = list(reader)

    retained_names = {filename for _, filename in RETAINED_PROFILES}
    rows = [row for row in all_rows if row["filename"] in retained_names]
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} retained feature rows; found {len(rows)}"
        )

    from collections import Counter

    counts = Counter(row["filename"] for row in rows)
    expected_counts = {
        filename: EXPECTED_TRACES_PER_PROFILE
        for _, filename in RETAINED_PROFILES
    }
    if dict(counts) != expected_counts:
        raise ValueError(f"Unexpected retained profile row counts: {dict(counts)}")

    profiles: list[dict[str, Any]] = []
    for category, filename in RETAINED_PROFILES:
        matches = list(DATA_ROOT.rglob(filename))
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one dataset match for {filename}; found {len(matches)}"
            )
        dat_path = matches[0]
        par_path = dat_path.with_suffix(".PAR")
        if not par_path.is_file():
            raise FileNotFoundError(f"Matching PAR file not found: {par_path}")

        profile_rows = [row for row in rows if row["filename"] == filename]
        profile_rows.sort(key=lambda row: int(row["trace_number"]))
        trace_numbers = [int(row["trace_number"]) for row in profile_rows]
        expected_trace_numbers = list(range(1, EXPECTED_TRACES_PER_PROFILE + 1))
        if trace_numbers != expected_trace_numbers:
            raise ValueError(f"Trace numbers are incomplete or duplicated for {filename}")

        csv_features = np.asarray(
            [[float(row[column]) for column in FEATURE_COLUMNS] for row in profile_rows],
            dtype=np.float64,
        )
        distances_csv = np.asarray(
            [float(row["distance_m"]) for row in profile_rows], dtype=np.float64
        )
        if csv_features.shape != (51, 10) or not np.isfinite(csv_features).all():
            raise ValueError(f"Invalid numeric feature matrix for {filename}")
        if not np.isfinite(distances_csv).all():
            raise ValueError(f"Invalid distance values for {filename}")

        decoded, metadata = read_reflexw_profile(dat_path, par_path)
        amplitudes = np.asarray(decoded, dtype=np.float64)
        if amplitudes.shape != (51, 7791):
            raise ValueError(
                f"Unexpected source matrix shape for {filename}: {amplitudes.shape}"
            )
        distances = float(metadata["profile_start"]) + np.arange(51) * float(
            metadata["trace_spacing"]
        )
        times = float(metadata["time_begin"]) + np.arange(7791) * float(
            metadata["time_interval"]
        )
        extracted = extract_trace_features(amplitudes, distances, times)
        recomputed = np.asarray(extracted["_feature_matrix"], dtype=np.float64)
        if extracted["_feature_names"] != FEATURE_COLUMNS:
            raise ValueError(f"Feature column order differs for {filename}")
        if not np.allclose(csv_features, recomputed, rtol=1e-10, atol=1e-12):
            raise ValueError(
                f"Stored feature CSV does not match raw-file recomputation for {filename}"
            )
        if not np.allclose(distances_csv, distances, rtol=1e-10, atol=1e-12):
            raise ValueError(f"CSV distances do not match PAR metadata for {filename}")

        extracted["_feature_matrix"] = recomputed
        extracted["_feature_names"] = FEATURE_COLUMNS
        profile_id = f"{category}/{dat_path.stem}"
        if any(row["profile_id"] != profile_id for row in profile_rows):
            raise ValueError(f"Unexpected profile_id value for {filename}")

        profiles.append({
            "category": category,
            "filename": filename,
            "profile_id": profile_id,
            "dat_path": str(dat_path),
            "amplitudes": amplitudes,
            "distances": distances,
            "times": times,
            "extracted": extracted,
            "metadata": metadata,
        })
    return profiles


def _training_reference_percentiles(
    forest: Any,
    training_features: np.ndarray,
    heldout_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # sklearn score_samples is lower for more anomalous samples; flip its sign.
    train_novelty = -np.asarray(forest.score_samples(training_features), dtype=np.float64)
    heldout_novelty = -np.asarray(forest.score_samples(heldout_features), dtype=np.float64)
    percentiles = np.empty(len(heldout_novelty), dtype=np.float64)
    for index, score in enumerate(heldout_novelty):
        below = np.count_nonzero(train_novelty < score)
        tied = np.count_nonzero(train_novelty == score)
        percentiles[index] = 100.0 * (below + 0.5 * tied) / len(train_novelty)
    return heldout_novelty, percentiles


def _blocked_isolation_scores(
    features: np.ndarray, seed: int, isolation_forest_class: Any
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    folds = _contiguous_spatial_folds(
        len(features), BLOCK_COUNT, BUFFER_TRACES
    )
    percentiles = np.full(len(features), np.nan, dtype=np.float64)
    fold_summaries = []
    for fold_number, (train_indices, heldout_indices) in enumerate(folds, start=1):
        model = isolation_forest_class(
            n_estimators=N_ESTIMATORS,
            max_samples=min(256, len(train_indices)),
            contamination="auto",
            random_state=seed,
            n_jobs=1,
        )
        model.fit(features[train_indices])
        _, heldout_percentiles = _training_reference_percentiles(
            model, features[train_indices], features[heldout_indices]
        )
        percentiles[heldout_indices] = heldout_percentiles
        fold_summaries.append({
            "fold": fold_number,
            "heldout_trace_numbers": (heldout_indices + 1).tolist(),
            "training_trace_count": int(len(train_indices)),
            "buffer_traces_each_side": BUFFER_TRACES,
        })
    if not np.isfinite(percentiles).all():
        raise RuntimeError("Isolation Forest did not score every held-out trace")
    return percentiles, fold_summaries


def _comparison_row(
    profile_id: str,
    method_a: str,
    scores_a: np.ndarray,
    method_b: str,
    scores_b: np.ndarray,
) -> dict[str, Any]:
    return {
        "profile_id": profile_id,
        "method_a": method_a,
        "method_b": method_b,
        "spearman_rank_correlation": _spearman(scores_a, scores_b),
        "top_five_overlap_count": _top_five_overlap(scores_a, scores_b),
        "interpretation": (
            "Descriptive ranking agreement only; not predictive evaluation."
        ),
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    profiles = _read_and_validate_profiles()

    dependency: dict[str, Any]
    installed_version = None
    try:
        installed_version = version("scikit-learn")
    except PackageNotFoundError:
        pass
    isolation_forest_class = None
    try:
        from sklearn.ensemble import IsolationForest as isolation_forest_class
    except Exception as exc:  # Includes blocked compiled-extension ImportError.
        dependency = {
            "available": False,
            "package_version": installed_version,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        }
    else:
        import sklearn
        dependency = {
            "available": True,
            "package_version": sklearn.__version__,
            "error_type": None,
            "error_message": None,
            "traceback": None,
        }

    ranking_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    profile_summaries = []

    for profile in profiles:
        extracted = profile["extracted"]
        features = np.asarray(extracted["_feature_matrix"], dtype=np.float64)
        baseline = score_profile_features(
            extracted, include_isolation_forest=False
        )
        pca = score_pca_novelty(
            extracted,
            components=2,
            block_count=BLOCK_COUNT,
            buffer_traces=BUFFER_TRACES,
            sensitivity_components=[1, 2, 3, 4, 5],
        )
        baseline_scores = np.asarray(baseline["baseline_scores"], dtype=np.float64)
        pca_scores = np.asarray(pca["scores"], dtype=np.float64)
        baseline_ranks = _descending_ranks(baseline_scores)
        pca_ranks = _descending_ranks(pca_scores)

        isolation_by_seed: dict[int, np.ndarray] = {}
        fold_summaries = None
        if isolation_forest_class is not None:
            for seed in SENSITIVITY_SEEDS:
                seed_scores, current_folds = _blocked_isolation_scores(
                    features, seed, isolation_forest_class
                )
                isolation_by_seed[seed] = seed_scores
                if seed == PRIMARY_SEED:
                    fold_summaries = current_folds

            primary_scores = isolation_by_seed[PRIMARY_SEED]
            isolation_ranks = _descending_ranks(primary_scores)
            for seed, scores in isolation_by_seed.items():
                seed_rows.append({
                    "profile_id": profile["profile_id"],
                    "seed": seed,
                    "spearman_vs_primary_seed": _spearman(
                        primary_scores, scores
                    ),
                    "top_five_overlap_with_primary_seed": _top_five_overlap(
                        primary_scores, scores
                    ),
                    "mean_absolute_percentile_change": float(
                        np.mean(np.abs(primary_scores - scores))
                    ),
                    "primary_seed": PRIMARY_SEED,
                })
            comparison_rows.append(_comparison_row(
                profile["profile_id"],
                "Blocked Isolation Forest held-out novelty percentile",
                primary_scores,
                "Existing robust profile-relative baseline",
                baseline_scores,
            ))
            comparison_rows.append(_comparison_row(
                profile["profile_id"],
                "Blocked Isolation Forest held-out novelty percentile",
                primary_scores,
                "Buffered cross-fitted PCA reconstruction error",
                pca_scores,
            ))
        else:
            primary_scores = None
            isolation_ranks = None
            fold_summaries = None

        comparison_rows.append(_comparison_row(
            profile["profile_id"],
            "Existing robust profile-relative baseline",
            baseline_scores,
            "Buffered cross-fitted PCA reconstruction error",
            pca_scores,
        ))

        for trace_index in range(len(features)):
            ranking_rows.append({
                "profile_id": profile["profile_id"],
                "filename": profile["filename"],
                "trace_number": trace_index + 1,
                "distance_m": float(profile["distances"][trace_index]),
                "isolation_forest_heldout_novelty_percentile": (
                    float(primary_scores[trace_index])
                    if primary_scores is not None else None
                ),
                "isolation_forest_rank": (
                    int(isolation_ranks[trace_index])
                    if isolation_ranks is not None else None
                ),
                "robust_baseline_score": float(baseline_scores[trace_index]),
                "robust_baseline_rank": int(baseline_ranks[trace_index]),
                "pca_reconstruction_error": float(pca_scores[trace_index]),
                "pca_rank": int(pca_ranks[trace_index]),
            })

        profile_summaries.append({
            "profile_id": profile["profile_id"],
            "filename": profile["filename"],
            "traces": int(len(features)),
            "numeric_features": int(features.shape[1]),
            "matrix_shape": list(profile["amplitudes"].shape),
            "isolation_forest_ran": isolation_forest_class is not None,
            "folds": fold_summaries,
            "pca_components": 2,
            "pca_component_sensitivity": pca["component_sensitivity"],
        })

    with (OUTPUT_DIR / "per_profile_rankings.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ranking_rows[0]))
        writer.writeheader()
        writer.writerows(ranking_rows)

    with (OUTPUT_DIR / "method_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    seed_columns = [
        "profile_id", "seed", "spearman_vs_primary_seed",
        "top_five_overlap_with_primary_seed",
        "mean_absolute_percentile_change", "primary_seed",
    ]
    with (OUTPUT_DIR / "seed_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=seed_columns)
        writer.writeheader()
        writer.writerows(seed_rows)

    summary = {
        "experiment": (
            "Comparative profile-wise, buffered spatial Isolation Forest "
            "novelty-ranking experiment"
        ),
        "status": (
            "completed_with_isolation_forest"
            if dependency["available"]
            else "completed_without_isolation_forest_dependency_unavailable"
        ),
        "input_feature_csv": str(FEATURE_CSV),
        "output_directory": str(OUTPUT_DIR),
        "retained_profiles": [p["filename"] for p in profiles],
        "validation": {
            "retained_rows": EXPECTED_ROWS,
            "profiles": len(profiles),
            "traces_per_profile": EXPECTED_TRACES_PER_PROFILE,
            "numeric_model_features_per_trace": len(FEATURE_COLUMNS),
            "csv_features_match_raw_recomputation": True,
            "category_filename_trace_number_used_as_model_features": False,
        },
        "feature_columns": FEATURE_COLUMNS,
        "isolation_forest": {
            "dependency": dependency,
            "primary_seed": PRIMARY_SEED,
            "seed_sensitivity_seeds": SENSITIVITY_SEEDS,
            "n_estimators": N_ESTIMATORS,
            "contamination": "auto; no thresholded classifications are reported",
            "folds": BLOCK_COUNT,
            "fold_method": "contiguous spatial held-out blocks",
            "buffer_traces": BUFFER_TRACES,
            "heldout_score": (
                "Percentile of each held-out novelty score (-score_samples) "
                "against the corresponding fold's training novelty scores."
            ),
        },
        "comparisons": (
            "Within-profile Spearman rank correlation and top-five overlap. "
            "These describe ranking agreement only. The robust baseline is "
            "profile-wide; PCA and Isolation Forest use buffered cross-fitting."
        ),
        "evaluation_limits": [
            "No trace-level ground-truth labels are used or available here.",
            "No accuracy, precision, recall, or F1 is calculated.",
            "Novelty rankings are exploratory and are not target detections.",
            "Only 51 traces are available per profile and neighboring traces are correlated.",
            "All retained profiles contain targets; there is no target-free baseline.",
            "Different target and soil profiles are analyzed separately, not pooled.",
        ],
        "profiles": profile_summaries,
        "outputs": [
            "per_profile_rankings.csv",
            "method_comparison.csv",
            "seed_sensitivity.csv",
            "run_summary.json",
        ],
    }
    with (OUTPUT_DIR / "run_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)

    print(f"Validated {EXPECTED_ROWS} retained rows across {len(profiles)} profiles.")
    print(f"Validated {len(FEATURE_COLUMNS)} numeric features per trace.")
    if dependency["available"]:
        print(
            f"Isolation Forest completed (scikit-learn {dependency['package_version']}, "
            f"seed {PRIMARY_SEED})."
        )
    else:
        print(
            "Isolation Forest unavailable: "
            f"{dependency['error_type']}: {dependency['error_message']}"
        )
    print(f"Outputs: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



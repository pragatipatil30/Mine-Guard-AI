"""Read-only validation of saved Colab Isolation Forest experiment reports."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

REPORT_DIR = Path(__file__).resolve().parent / "ml_experiment" / "blocked_iforest" / "colab_success"
APPROVED_PROFILE_FILES = {
    "canister_sand/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM": "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM.DAT",
    "canister_sand/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM": "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM.DAT",
    "canister_sand/NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM": "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM.DAT",
    "metal_plate_sand_silty_clay/NEW_PROFILES_LEHM_0_GRAD_MP_PLUS_0CM_NEW_DEBYE_2023_2": "NEW_PROFILES_LEHM_0_GRAD_MP_PLUS_0CM_NEW_DEBYE_2023_2.DAT",
    "mortar_shell_gravel/NEW_PROFILES_SCHOTTER_0_GRAD_MOERSER_SCHOTTER_MOERSER_0GRAD": "NEW_PROFILES_SCHOTTER_0_GRAD_MOERSER_SCHOTTER_MOERSER_0GRAD.DAT",
}
APPROVED_PROFILE_IDS = frozenset(APPROVED_PROFILE_FILES)
PROFILE_IDS = list(APPROVED_PROFILE_FILES)
PROFILE_FILES = list(APPROVED_PROFILE_FILES.values())
SEEDS = [7, 21, 42, 84]
FEATURES = [
    "rms_amplitude", "maximum_absolute_amplitude", "window_0_rms",
    "window_1_rms", "window_2_rms", "window_3_rms", "window_4_rms",
    "window_5_rms", "window_6_rms", "local_rms_contrast",
]
RANK_COLUMNS = {
    "profile_id", "filename", "trace_number", "distance_m",
    "isolation_forest_heldout_novelty_percentile", "isolation_forest_rank",
    "robust_baseline_score", "robust_baseline_rank",
    "pca_reconstruction_error", "pca_rank",
}
COMPARISON_COLUMNS = {
    "profile_id", "method_a", "method_b", "spearman_rank_correlation",
    "top_five_overlap_count", "interpretation",
}
SEED_COLUMNS = {
    "profile_id", "seed", "spearman_vs_primary_seed",
    "top_five_overlap_with_primary_seed", "mean_absolute_percentile_change",
    "primary_seed",
}
PAIR_IF_BASELINE = (
    "Blocked Isolation Forest held-out novelty percentile",
    "Existing robust profile-relative baseline",
)
PAIR_IF_PCA = (
    "Blocked Isolation Forest held-out novelty percentile",
    "Buffered cross-fitted PCA reconstruction error",
)
PAIR_BASELINE_PCA = (
    "Existing robust profile-relative baseline",
    "Buffered cross-fitted PCA reconstruction error",
)


class ExperimentReportError(ValueError):
    """Raised when saved experiment reports are missing or inconsistent."""


def _fail(message: str) -> None:
    raise ExperimentReportError(message)


def _number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        _fail(f"{label} must be numeric.")
    if not math.isfinite(result):
        _fail(f"{label} must be finite.")
    return result


def _int(value: Any, label: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        _fail(f"{label} must be an integer.")
    if str(result) != str(value).strip():
        _fail(f"{label} must be an integer.")
    return result


def _reject_json_constant(token: str):
    _fail(f"Summary contains invalid JSON numeric constant '{token}'.")


def _read_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        _fail("Required report file 'run_summary.json' is missing.")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8-sig"),
            parse_constant=_reject_json_constant,
        )
    except ExperimentReportError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _fail(f"Could not read valid JSON from 'run_summary.json': {exc}")
    if not isinstance(value, dict):
        _fail("Summary JSON must contain an object.")
    return value


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        _fail(f"Required report file '{path.name}' is missing.")
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            if len(columns) != len(set(columns)):
                _fail(f"'{path.name}' contains duplicate column names.")
            missing = sorted(required - set(columns))
            if missing:
                _fail(f"'{path.name}' is missing columns: {missing}.")
            rows = list(reader)
    except ExperimentReportError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        _fail(f"Could not read valid CSV from '{path.name}': {exc}")
    for line, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            _fail(f"'{path.name}' has a malformed row at line {line}.")
    return rows


def _validate_summary(s: dict[str, Any]) -> None:
    if s.get("status") != "completed_with_isolation_forest":
        _fail("Summary status is not 'completed_with_isolation_forest'.")
    config = s.get("isolation_forest", {})
    dependency = config.get("dependency", {})
    if dependency.get("available") is not True:
        _fail("Summary does not mark the Isolation Forest dependency available.")
    if not isinstance(dependency.get("package_version"), str) or not dependency["package_version"]:
        _fail("Summary is missing the Isolation Forest package version.")
    if s.get("retained_profiles") != PROFILE_FILES:
        _fail("Summary retained filenames do not exactly match the approved profiles.")
    if any("PUNKT" in str(f).upper() for f in s["retained_profiles"]):
        _fail("Summary contains an excluded PUNKT profile.")

    validation = s.get("validation", {})
    expected = {
        "profiles": 5, "retained_rows": 255, "traces_per_profile": 51,
        "numeric_model_features_per_trace": 10,
    }
    for key, value in expected.items():
        if validation.get(key) != value:
            _fail(f"Summary validation field '{key}' must equal {value}.")
    if validation.get("csv_features_match_raw_recomputation") is not True:
        _fail("Summary does not confirm CSV/raw feature agreement.")
    if validation.get("category_filename_trace_number_used_as_model_features") is not False:
        _fail("Summary does not confirm metadata fields were excluded from features.")
    if s.get("feature_columns") != FEATURES:
        _fail("Summary feature columns do not match the approved 10-feature schema.")

    settings = {
        "primary_seed": 42, "seed_sensitivity_seeds": SEEDS, "n_estimators": 100,
        "folds": 5, "fold_method": "contiguous spatial held-out blocks",
        "buffer_traces": 2,
    }
    for key, value in settings.items():
        if config.get(key) != value:
            _fail(f"Summary Isolation Forest setting '{key}' is invalid.")

    profiles = s.get("profiles")
    if not isinstance(profiles, list) or len(profiles) != 5:
        _fail("Summary must contain exactly five profile entries.")
    if [p.get("profile_id") for p in profiles] != PROFILE_IDS:
        _fail("Summary profile IDs do not match the approved IDs.")
    for profile in profiles:
        pid = profile["profile_id"]
        if (
            profile.get("filename") != APPROVED_PROFILE_FILES[pid]
            or profile.get("traces") != 51
            or profile.get("numeric_features") != 10
            or profile.get("matrix_shape") != [51, 7791]
            or profile.get("isolation_forest_ran") is not True
        ):
            _fail(f"Summary profile metadata is incomplete for '{pid}'.")
        folds = profile.get("folds")
        if not isinstance(folds, list) or len(folds) != 5:
            _fail(f"Summary must contain five folds for '{pid}'.")
        held = []
        for i, fold in enumerate(folds, start=1):
            if fold.get("fold") != i or fold.get("buffer_traces_each_side") != 2:
                _fail(f"Fold number or buffer is invalid for '{pid}'.")
            if not isinstance(fold.get("training_trace_count"), int):
                _fail(f"Training trace count is invalid for '{pid}'.")
            held.extend(fold.get("heldout_trace_numbers", []))
        if sorted(held) != list(range(1, 52)):
            _fail(f"Fold held-out trace coverage is incomplete for '{pid}'.")


def _validate_rankings(rows: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    if len(rows) != 255:
        _fail(f"Rankings CSV must contain 255 rows; found {len(rows)}.")
    grouped = {pid: [] for pid in PROFILE_IDS}
    seen = set()
    for line, row in enumerate(rows, start=2):
        pid = row["profile_id"]
        if pid not in APPROVED_PROFILE_IDS:
            _fail(f"Rankings row {line} has an unapproved profile ID.")
        if row["filename"] != APPROVED_PROFILE_FILES[pid]:
            _fail(f"Rankings row {line} filename does not match its profile ID.")
        trace = _int(row["trace_number"], f"Rankings row {line} trace_number")
        if (pid, trace) in seen:
            _fail(f"Duplicate ranking row for profile '{pid}', trace {trace}.")
        seen.add((pid, trace))
        distance = _number(row["distance_m"], f"Rankings row {line} distance_m")
        percentile = _number(
            row["isolation_forest_heldout_novelty_percentile"],
            f"Rankings row {line} Isolation Forest percentile",
        )
        if not 0 <= percentile <= 100:
            _fail(f"Rankings row {line} percentile is outside 0..100.")
        if_rank = _int(row["isolation_forest_rank"], f"Rankings row {line} IF rank")
        baseline = _number(row["robust_baseline_score"], f"Rankings row {line} baseline score")
        if not 0 <= baseline <= 1:
            _fail(f"Rankings row {line} baseline score is outside 0..1.")
        baseline_rank = _int(row["robust_baseline_rank"], f"Rankings row {line} baseline rank")
        pca = _number(row["pca_reconstruction_error"], f"Rankings row {line} PCA error")
        if pca < 0:
            _fail(f"Rankings row {line} PCA error is negative.")
        pca_rank = _int(row["pca_rank"], f"Rankings row {line} PCA rank")
        grouped[pid].append({
            "trace_number": trace,
            "distance_m": distance,
            "isolation_forest_heldout_novelty_percentile": percentile,
            "isolation_forest_rank": if_rank,
            "robust_baseline_score": baseline,
            "robust_baseline_rank": baseline_rank,
            "pca_reconstruction_error": pca,
            "pca_rank": pca_rank,
        })
    for pid, values in grouped.items():
        if len(values) != 51 or {v["trace_number"] for v in values} != set(range(1, 52)):
            _fail(f"Profile '{pid}' must have traces 1..51 exactly once.")
        for key in ("isolation_forest_rank", "robust_baseline_rank", "pca_rank"):
            if sorted(v[key] for v in values) != list(range(1, 52)):
                _fail(f"Profile '{pid}' has invalid or duplicate {key} values.")
        values.sort(key=lambda v: v["trace_number"])
    return grouped


def _validate_comparisons(rows: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    if len(rows) != 15:
        _fail(f"Method comparison CSV must contain 15 rows; found {len(rows)}.")
    required_pairs = {PAIR_IF_BASELINE, PAIR_IF_PCA, PAIR_BASELINE_PCA}
    grouped = {pid: [] for pid in PROFILE_IDS}
    seen = set()
    for line, row in enumerate(rows, start=2):
        pid = row["profile_id"]
        pair = (row["method_a"], row["method_b"])
        if pid not in APPROVED_PROFILE_IDS or pair not in required_pairs:
            _fail(f"Method comparison row {line} has an unapproved profile or method pair.")
        key = (pid, *pair)
        if key in seen:
            _fail(f"Duplicate method comparison for profile '{pid}'.")
        seen.add(key)
        corr = _number(row["spearman_rank_correlation"], f"Comparison row {line} correlation")
        if not -1 <= corr <= 1:
            _fail(f"Comparison row {line} correlation is outside -1..1.")
        overlap = _int(row["top_five_overlap_count"], f"Comparison row {line} overlap")
        if not 0 <= overlap <= 5:
            _fail(f"Comparison row {line} overlap is outside 0..5.")
        if not row["interpretation"].strip():
            _fail(f"Comparison row {line} has no interpretation.")
        grouped[pid].append({
            "method_a": pair[0], "method_b": pair[1],
            "spearman_rank_correlation": corr,
            "top_five_overlap_count": overlap,
            "interpretation": row["interpretation"],
        })
    for pid, values in grouped.items():
        if len(values) != 3 or {(v["method_a"], v["method_b"]) for v in values} != required_pairs:
            _fail(f"Method comparisons are incomplete for '{pid}'.")
    return grouped


def _validate_seeds(rows: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    if len(rows) != 20:
        _fail(f"Seed sensitivity CSV must contain 20 rows; found {len(rows)}.")
    grouped = {pid: [] for pid in PROFILE_IDS}
    seen = set()
    for line, row in enumerate(rows, start=2):
        pid = row["profile_id"]
        if pid not in APPROVED_PROFILE_IDS:
            _fail(f"Seed sensitivity row {line} has an unapproved profile ID.")
        seed = _int(row["seed"], f"Seed row {line} seed")
        if (pid, seed) in seen:
            _fail(f"Duplicate seed row for profile '{pid}', seed {seed}.")
        seen.add((pid, seed))
        if _int(row["primary_seed"], f"Seed row {line} primary_seed") != 42:
            _fail(f"Seed sensitivity row {line} primary seed is not 42.")
        corr = _number(row["spearman_vs_primary_seed"], f"Seed row {line} correlation")
        if not -1 <= corr <= 1:
            _fail(f"Seed row {line} correlation is outside -1..1.")
        overlap = _int(row["top_five_overlap_with_primary_seed"], f"Seed row {line} overlap")
        if not 0 <= overlap <= 5:
            _fail(f"Seed row {line} overlap is outside 0..5.")
        change = _number(row["mean_absolute_percentile_change"], f"Seed row {line} percentile change")
        if not 0 <= change <= 100:
            _fail(f"Seed row {line} percentile change is outside 0..100.")
        grouped[pid].append({
            "seed": seed, "spearman_vs_primary_seed": corr,
            "top_five_overlap_with_primary_seed": overlap,
            "mean_absolute_percentile_change": change, "primary_seed": 42,
        })
    for pid, values in grouped.items():
        if sorted(v["seed"] for v in values) != SEEDS:
            _fail(f"Seed sensitivity is incomplete for '{pid}'.")
        values.sort(key=lambda v: v["seed"])
    return grouped


def load_profile_experiment_report(profile_id: str, report_dir: Path | None = None) -> dict[str, Any]:
    """Validate all reports and return one approved profile; never trains a model."""
    if profile_id not in APPROVED_PROFILE_IDS:
        raise ExperimentReportError("Unknown experiment profile ID.")
    directory = Path(report_dir) if report_dir is not None else REPORT_DIR
    summary = _read_summary(directory / "run_summary.json")
    _validate_summary(summary)
    rank_rows = _read_csv(directory / "per_profile_rankings.csv", RANK_COLUMNS)
    comparison_rows = _read_csv(directory / "method_comparison.csv", COMPARISON_COLUMNS)
    seed_rows = _read_csv(directory / "seed_sensitivity.csv", SEED_COLUMNS)
    rankings = _validate_rankings(rank_rows)
    comparisons = _validate_comparisons(comparison_rows)
    sensitivity = _validate_seeds(seed_rows)
    profile_summary = next(p for p in summary["profiles"] if p["profile_id"] == profile_id)
    config = summary["isolation_forest"]
    return {
        "profile": {
            "profile_id": profile_id,
            "filename": APPROVED_PROFILE_FILES[profile_id],
            "traces": 51,
        },
        "experiment": {
            "status": summary["status"],
            "method": summary["experiment"],
            "scikit_learn_version": config["dependency"]["package_version"],
            "random_seed": config["primary_seed"],
            "seed_sensitivity_seeds": config["seed_sensitivity_seeds"],
            "n_estimators": config["n_estimators"],
            "fold_count": config["folds"],
            "fold_method": config["fold_method"],
            "buffer_traces": config["buffer_traces"],
            "heldout_score_definition": config["heldout_score"],
            "numeric_features": summary["feature_columns"],
            "profile_matrix_shape": profile_summary["matrix_shape"],
            "cross_validation": profile_summary["folds"],
        },
        "rankings": rankings[profile_id],
        "method_comparisons": comparisons[profile_id],
        "seed_sensitivity": sensitivity[profile_id],
        "limitations": summary["evaluation_limits"],
        "disclaimer": (
            "Research-only experimental signal-novelty ranking for researcher review. "
            "It is not a mine detector, target classification, probability, or validated detection result."
        ),
    }


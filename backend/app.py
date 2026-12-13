"""Flask API for the MineGuard AI research demo."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

from gpr_reader import read_reflexw_profile
from anomaly_analysis import extract_trace_features, score_profile_features, score_pca_novelty, _spearman_rank_correlation
from experiment_reports import (
    APPROVED_PROFILE_IDS,
    ExperimentReportError,
    load_profile_experiment_report,
)

app = Flask(__name__)
# Keep local development permissive unless a production origin allowlist is set.
configured_origins = os.environ.get("CORS_ORIGINS")
allowed_origins = (
    [origin.strip().rstrip("/") for origin in configured_origins.split(",") if origin.strip()]
    if configured_origins
    else []
)
if allowed_origins:
    CORS(app, origins=allowed_origins)
else:
    CORS(app)

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROFILE_DIR = (
    PROJECT_DIR / "dataset" / "Stadler_et_al_publication_data"
    / "Radargram_data" / "canister_sand" / "ROHDATA"
)
CANDIDATE_DISTANCE_M = (0.92, 1.08)
# Return enough samples for a clear display while keeping the JSON response
# smaller than returning both full 51 x 7,791 matrices on every request.
MAX_DISPLAY_TIME_SAMPLES = 1200
JSON_DECIMAL_PLACES = 6

PROFILES: dict[str, dict[str, Any]] = {
    "0": {
        "id": "0",
        "name": "Canister in sand — antenna at 0 cm",
        "antenna_height_cm": 0,
        "file_identifier": "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM",
    },
    "7": {
        "id": "7",
        "name": "Canister in sand — antenna at 7 cm",
        "antenna_height_cm": 7,
        "file_identifier": "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM",
    },
    "16": {
        "id": "16",
        "name": "Canister in sand — antenna at 16 cm",
        "antenna_height_cm": 16,
        "file_identifier": "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM",
    },
}


def _round_list(values: np.ndarray) -> list[Any]:
    """Convert NumPy values to JSON-safe, display-precision Python numbers."""
    return np.round(values, JSON_DECIMAL_PLACES).tolist()


def _error(message: str, status_code: int):
    return jsonify({"error": message}), status_code


@app.route("/")
def home():
    """Keep the original status route for compatibility with the old frontend."""
    return jsonify({"message": "MineGuard AI Backend is running!"})


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "MineGuard AI backend",
        "mode": "research prototype",
    })


@app.get("/api/profiles")
def profiles():
    return jsonify({"profiles": list(PROFILES.values())})


@app.get("/api/analyze")
def analyze():
    profile_id = request.args.get("profile", type=str)
    if profile_id is None or not profile_id.strip():
        return _error("Query parameter 'profile' is required (0, 7, or 16).", 400)
    profile_id = profile_id.strip()
    profile = PROFILES.get(profile_id)
    if profile is None:
        return _error("Unknown profile. Choose 0, 7, or 16.", 400)

    base = profile["file_identifier"]
    dat_path = PROFILE_DIR / f"{base}.DAT"
    par_path = PROFILE_DIR / f"{base}.PAR"
    try:
        decoded, metadata = read_reflexw_profile(dat_path, par_path)
    except FileNotFoundError:
        return _error(f"Dataset files for profile {profile_id} were not found.", 404)
    except (OSError, ValueError) as exc:
        # A malformed or unsupported file is a client/data error, not a server
        # crash; avoid returning an absolute local path or traceback to clients.
        return _error(f"Could not decode profile {profile_id}: the data files are invalid or unsupported.", 422)

    original = np.asarray(decoded, dtype=np.float64)
    expected_shape = tuple(metadata["matrix_shape"])
    if original.ndim != 2 or original.shape != expected_shape:
        return _error("Decoded matrix dimensions do not match the profile metadata.", 422)
    if not np.isfinite(original).all():
        return _error("Profile contains non-finite amplitude values.", 422)

    # Same method as backend/process_gpr.py: subtract the across-trace mean at
    # each time sample, then divide by the largest absolute remaining value.
    background_removed = original - np.mean(original, axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(background_removed)))
    if max_abs > 0 and math.isfinite(max_abs):
        normalized = background_removed / max_abs
    else:
        normalized = np.zeros_like(background_removed)

    trace_count, sample_count = original.shape
    start = metadata["profile_start"]
    spacing = float(metadata["trace_spacing"])
    dt = float(metadata["time_interval"])
    time_start = float(metadata["time_begin"])
    if start is None or spacing <= 0 or dt <= 0:
        return _error("Profile metadata does not define valid distance and time axes.", 422)
    distances = float(start) + np.arange(trace_count, dtype=np.float64) * spacing
    time_indices = np.arange(0, sample_count, max(1, math.ceil(sample_count / MAX_DISPLAY_TIME_SAMPLES)))
    # Include the final stored time sample so the displayed axis reaches the
    # actual end of the acquisition window.
    if time_indices[-1] != sample_count - 1:
        time_indices = np.append(time_indices, sample_count - 1)
    times = time_start + time_indices.astype(np.float64) * dt

    # RMS is always calculated from every original stored sample, not from the
    # display-decimated matrices returned below.
    raw_rms = np.sqrt(np.mean(original ** 2, axis=1))
    background_rms = np.sqrt(np.mean(background_removed ** 2, axis=1))
    normalized_rms = np.sqrt(np.mean(normalized ** 2, axis=1))
    in_candidate = ((distances >= CANDIDATE_DISTANCE_M[0] - 1e-9)
                    & (distances <= CANDIDATE_DISTANCE_M[1] + 1e-9))
    if not np.any(in_candidate):
        candidate_trace_indexes: list[int] = []
        candidate_mean_rms = None
    else:
        candidate_trace_indexes = np.flatnonzero(in_candidate).tolist()
        candidate_mean_rms = float(np.mean(background_rms[in_candidate]))
    outside = ~in_candidate
    surrounding_mean_rms = float(np.mean(background_rms[outside])) if np.any(outside) else None

    distance_unit = str(metadata["distance_unit"] or "m")
    return jsonify({
        "profile": {
            "id": profile["id"],
            "name": profile["name"],
            "antenna_height_cm": profile["antenna_height_cm"],
            "file_identifier": base,
        },
        "dimensions": {
            "traces": trace_count,
            "stored_time_samples": sample_count,
            "axes_order": "traces_by_time_samples",
            "display_traces": trace_count,
            "display_time_samples": int(len(time_indices)),
        },
        "axes": {
            "distance": _round_list(distances),
            "distance_unit": distance_unit,
            "time_two_way_ns": _round_list(times),
            "time_unit": "ns",
            "distance_range": [round(float(distances[0]), 6), round(float(distances[-1]), 6)],
            "time_range_ns": [round(float(times[0]), 6), round(float(times[-1]), 6)],
            "trace_spacing": spacing,
            "time_interval_ns": dt,
        },
        "amplitude_data": {
            "original": _round_list(original[:, time_indices]),
            "background_removed_normalized": _round_list(normalized[:, time_indices]),
            "display_note": (
                "Matrices are decimated only along the time axis for display. "
                "Dimensions, RMS, and candidate-region statistics use the full decoded data."
            ),
            "time_sample_indices": time_indices.tolist(),
        },
        "per_trace_rms": {
            "distance": _round_list(distances),
            "original": _round_list(raw_rms),
            "background_removed": _round_list(background_rms),
            "background_removed_normalized": _round_list(normalized_rms),
        },
        "candidate_region": {
            "label": "experimental signal anomaly",
            "status": "not a confirmed buried-object detection",
            "distance_range_m": list(CANDIDATE_DISTANCE_M),
            "trace_numbers_1_based": [i + 1 for i in candidate_trace_indexes],
            "mean_background_removed_rms": candidate_mean_rms,
            "surrounding_mean_background_removed_rms": surrounding_mean_rms,
            "interpretation": (
                "This is an exploratory signal-energy region for research display. "
                "It does not establish a buried object, its identity, or an operational detection."
            ),
        },
        "processing": {
            "background_removal": "subtract the across-trace mean at each time sample",
            "normalization": "divide by the maximum absolute background-removed amplitude",
            "normalization_scale": max_abs,
            "display_time_sample_stride": int(time_indices[1] - time_indices[0]) if len(time_indices) > 1 else 1,
        },
    })



@app.get("/api/anomaly")
def anomaly():
    """Return experimental per-trace rankings for one supported profile."""
    profile_id = request.args.get("profile", type=str)
    if profile_id is None or not profile_id.strip():
        return _error("Query parameter 'profile' is required (0, 7, or 16).", 400)
    profile_id = profile_id.strip()
    profile = PROFILES.get(profile_id)
    if profile is None:
        return _error("Unknown profile. Choose 0, 7, or 16.", 400)
    component_text = request.args.get("components")
    try:
        components = int(component_text) if component_text is not None else 2
    except ValueError:
        return _error("Query parameter components must be an integer.", 400)
    if components < 1:
        return _error("Query parameter components must be at least 1.", 400)
    base = profile["file_identifier"]
    try:
        decoded, metadata = read_reflexw_profile(
            PROFILE_DIR / f"{base}.DAT", PROFILE_DIR / f"{base}.PAR"
        )
    except FileNotFoundError:
        return _error(f"Dataset files for profile {profile_id} were not found.", 404)
    except (OSError, ValueError):
        return _error(f"Could not decode profile {profile_id}: data invalid or unsupported.", 422)

    matrix = np.asarray(decoded, dtype=np.float64)
    expected = tuple(metadata["matrix_shape"])
    if matrix.ndim != 2 or matrix.shape != expected or not np.isfinite(matrix).all():
        return _error("Decoded matrix is invalid or dimensions do not match metadata.", 422)
    trace_count, sample_count = matrix.shape
    spacing, dt = float(metadata["trace_spacing"]), float(metadata["time_interval"])
    start, time_start = metadata["profile_start"], float(metadata["time_begin"])
    if start is None or spacing <= 0 or dt <= 0:
        return _error("Profile metadata does not define valid distance and time axes.", 422)
    distances = float(start) + np.arange(trace_count, dtype=np.float64) * spacing
    times = time_start + np.arange(sample_count, dtype=np.float64) * dt
    try:
        extracted = extract_trace_features(matrix, distances, times)
        if components > extracted["_feature_matrix"].shape[1]:
            return _error("components cannot exceed the extracted feature count.", 400)
        scored = score_profile_features(extracted)
        pca_scored = score_pca_novelty(extracted, components=components)
    except (ValueError, FloatingPointError) as exc:
        return _error(f"Could not analyze profile {profile_id}: {exc}", 422)

    features = extracted["features"]
    isolation = scored["isolation_forest"]
    pca_scores = np.asarray(pca_scored["scores"], dtype=np.float64)
    baseline_scores = np.asarray(scored["baseline_scores"], dtype=np.float64)
    pca_top = set(np.argsort(-pca_scores, kind="stable")[:5].tolist())
    baseline_top = set(np.argsort(-baseline_scores, kind="stable")[:5].tolist())
    baseline_pca_correlation = _spearman_rank_correlation(baseline_scores, pca_scores)
    traces = []
    for i, number in enumerate(extracted["trace_numbers"]):
        traces.append({
            "trace_number": number,
            "distance_m": float(distances[i]),
            "features": {name: float(values[i]) for name, values in features.items()},
            "baseline_anomaly_score": float(scored["baseline_scores"][i]),
            "pca_reconstruction_error": float(pca_scores[i]),
            "isolation_forest_score": float(isolation["scores"][i]) if isolation["scores"] is not None else None,
            "top_contributing_features": scored["feature_contributions"][i],
        })
    return jsonify({
        "profile": {
            "id": profile["id"], "name": profile["name"],
            "antenna_height_cm": profile["antenna_height_cm"],
            "file_identifier": base,
            "data_source": "simulated profile (NEW_PROFILES filename group)",
        },
        "dimensions": {"traces": trace_count, "time_samples": sample_count},
        "axes": {
            "distance_unit": str(metadata["distance_unit"] or "m"),
            "time_unit": "ns",
            "distance_range": [float(distances[0]), float(distances[-1])],
            "time_range_ns": [float(times[0]), float(times[-1])],
        },
        "traces": traces,
        "features": features,
        "baseline_anomaly": {
            "scores": scored["baseline_scores"],
            "ranked_trace_numbers": scored["baseline_ranked_trace_numbers"],
            "formula": scored["baseline_formula"],
            "scope": "relative to other traces in this selected profile only",
        },
        "isolation_forest": isolation,
        "pca_anomaly": {
            **pca_scored,
            "baseline_comparison": {
                "top_five_overlap_count": len(pca_top & baseline_top),
                "spearman_rank_correlation": baseline_pca_correlation,
            },
        },
        "feature_definitions": extracted["feature_definition"],
        "limitations": [
            "Neighboring traces are spatially correlated and are not independent samples.",
            "The dataset is small and has no per-trace ground-truth labels or target-free measured baseline.",
            "An unusual signal score does not identify a buried object or its cause.",
        ],
        "disclaimer": (
            "Research-only experimental signal-anomaly ranking. It is not a confirmed "
            "buried-object detection, mine classification, probability, or operational demining capability."
        ),
    })
@app.get("/api/experiment/isolation-forest")
def saved_isolation_forest_experiment():
    """Serve validated, saved Colab rankings without fitting a model."""
    profile_id = request.args.get("profile", type=str)
    if profile_id is None or not profile_id:
        return _error("Query parameter 'profile' is required.", 400)
    if profile_id not in APPROVED_PROFILE_IDS:
        return _error("Unknown experiment profile ID.", 400)

    try:
        report = load_profile_experiment_report(profile_id)
    except (ExperimentReportError, KeyError, TypeError, AttributeError, IndexError) as exc:
        return _error(
            f"Saved Isolation Forest reports are unavailable or invalid: {exc}",
            503,
        )
    return jsonify(report)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)

"""Profile-relative GPR signal features; outputs are exploratory rankings only."""
from __future__ import annotations
from typing import Any
import numpy as np

WINDOW_WIDTH_NS = 5.0
NEIGHBOR_RADIUS = 2
EPSILON = 1e-12


def extract_trace_features(amplitudes: np.ndarray, distances_m: np.ndarray,
                           times_ns: np.ndarray, *, window_width_ns: float = WINDOW_WIDTH_NS,
                           neighbor_radius: int = NEIGHBOR_RADIUS) -> dict[str, Any]:
    """Extract full-trace RMS, peak, fixed-window RMS and local RMS contrast."""
    matrix = np.asarray(amplitudes, dtype=np.float64)
    distance_axis = np.asarray(distances_m, dtype=np.float64)
    time_axis = np.asarray(times_ns, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise ValueError("amplitudes must be a non-empty 2D traces-by-time matrix")
    if distance_axis.ndim != 1 or len(distance_axis) != matrix.shape[0]:
        raise ValueError("distance axis length must match trace count")
    if time_axis.ndim != 1 or len(time_axis) != matrix.shape[1]:
        raise ValueError("time axis length must match sample count")
    if not (np.isfinite(matrix).all() and np.isfinite(distance_axis).all()
            and np.isfinite(time_axis).all()):
        raise ValueError("inputs must contain finite values")
    if window_width_ns <= 0 or neighbor_radius < 1:
        raise ValueError("window width and neighbor radius must be positive")
    if len(time_axis) > 1 and np.any(np.diff(time_axis) <= 0):
        raise ValueError("time axis must be strictly increasing")

    rms = np.sqrt(np.mean(matrix ** 2, axis=1))
    columns = {
        "rms_amplitude": rms,
        "maximum_absolute_amplitude": np.max(np.abs(matrix), axis=1),
    }
    start, end = float(time_axis[0]), float(time_axis[-1])
    window_start, window_index = start, 0
    while window_start <= end + EPSILON:
        window_end = min(window_start + window_width_ns, end + EPSILON)
        mask = (time_axis >= window_start - EPSILON) & (time_axis < window_end - EPSILON)
        if window_end >= end - EPSILON:
            mask = (time_axis >= window_start - EPSILON) & (time_axis <= end + EPSILON)
        if np.any(mask):
            label_end = min(window_start + window_width_ns, end)
            columns[f"window_{window_index}_rms_{window_start:.3f}_{label_end:.3f}ns"] = (
                np.sqrt(np.mean(matrix[:, mask] ** 2, axis=1))
            )
            window_index += 1
        window_start += window_width_ns

    contrast = np.zeros(matrix.shape[0], dtype=np.float64)
    for i in range(matrix.shape[0]):
        left, right = max(0, i - neighbor_radius), min(matrix.shape[0], i + neighbor_radius + 1)
        neighbors = [j for j in range(left, right) if j != i]
        if neighbors:
            contrast[i] = abs(rms[i] - float(np.mean(rms[neighbors])))
    columns["local_rms_contrast"] = contrast
    return {
        "trace_numbers": list(range(1, matrix.shape[0] + 1)),
        "distance_m": distance_axis.tolist(),
        "features": {name: vals.tolist() for name, vals in columns.items()},
        "feature_definition": {
            "rms_amplitude": "sqrt(mean(amplitude squared)) over the full trace",
            "maximum_absolute_amplitude": "largest absolute sample in a trace",
            "window_energy": f"RMS in consecutive {window_width_ns:g} ns windows; last window may be shorter",
            "local_rms_contrast": f"absolute RMS difference from up to {neighbor_radius} adjacent traces on either side",
        },
        "_feature_matrix": np.column_stack(list(columns.values())),
        "_feature_names": list(columns),
    }


def _robust_z(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    medians = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - medians), axis=0)
    q25, q75 = np.percentile(values, [25, 75], axis=0)
    iqr = (q75 - q25) / 1.349
    std = np.std(values, axis=0)

    active = std > 1e-6 * np.maximum(np.abs(medians), EPSILON)
    scale = np.maximum.reduce((mad, iqr, 0.05 * std))
    safe_scale = np.where(active, scale, 1.0)
    z = (values - medians) / safe_scale
    z[:, ~active] = 0.0
    return z, medians


def score_profile_features(extracted: dict[str, Any], *,
                           include_isolation_forest: bool = True) -> dict[str, Any]:
    """Average absolute robust deviations and optionally compare Isolation Forest."""
    values = np.asarray(extracted["_feature_matrix"], dtype=np.float64)
    names = list(extracted["_feature_names"])
    if values.ndim != 2 or values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError("at least two finite feature rows are required")
    z, medians = _robust_z(values)
    absolute_z = np.abs(z)
    active_features = np.any(z != 0.0, axis=0)
    if np.any(active_features):
        aggregate = np.mean(absolute_z[:, active_features], axis=1)
    else:
        aggregate = np.zeros(values.shape[0], dtype=np.float64)
    baseline = aggregate / (1.0 + aggregate)
    ranked = np.argsort(-baseline, kind="stable")
    contributors = []
    for row in absolute_z:
        indexes = np.argsort(-row, kind="stable")[:3]
        contributors.append([
            {"feature": names[i], "robust_deviation": float(row[i])}
            for i in indexes if row[i] > 0
        ])

    isolation = {"available": False, "scores": None, "ranked_trace_numbers": [],
                 "comparison": None, "note": "Isolation Forest was not run."}
    if include_isolation_forest:
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError:
            isolation["note"] = (
                "scikit-learn is not installed in this Python environment; "
                "the transparent baseline remains available."
            )
        else:
            model = IsolationForest(n_estimators=100, contamination="auto", random_state=42)
            model.fit(z)
            raw = -model.decision_function(z)
            span = float(np.ptp(raw))
            if_scores = (raw - np.min(raw)) / span if span > EPSILON else np.zeros_like(raw)
            if_ranked = np.argsort(-if_scores, kind="stable")
            n_top = min(5, len(ranked))
            baseline_ranks = np.empty(len(ranked), dtype=float)
            isolation_ranks = np.empty(len(ranked), dtype=float)
            baseline_ranks[ranked] = np.arange(len(ranked))
            isolation_ranks[if_ranked] = np.arange(len(if_ranked))
            corr = float(np.corrcoef(baseline_ranks, isolation_ranks)[0, 1])
            if not np.isfinite(corr):
                corr = None
            isolation = {
                "available": True,
                "scores": if_scores.tolist(),
                "ranked_trace_numbers": (if_ranked + 1).tolist(),
                "comparison": {
                    "top_five_overlap_count": len(set(ranked[:n_top]) & set(if_ranked[:n_top])),
                    "spearman_rank_correlation": corr,
                },
                "settings": {"estimators": 100, "contamination": "auto", "random_state": 42},
                "note": "Experimental within-profile outlier ranking; it does not identify a cause.",
            }

    return {
        "baseline_scores": baseline.tolist(),
        "baseline_ranked_trace_numbers": (ranked + 1).tolist(),
        "feature_contributions": contributors,
        "baseline_formula": (
            "A feature is active when std_j > 1e-6*max(abs(median_j), EPSILON); "
            "inactive features have z_ij=0 and are excluded from the average. "
            "For active features, scale_j=max(1.4826*MAD, IQR/1.349, 0.05*std_j), "
            "and z_ij=abs(x_ij-median_j)/scale_j. s_i is the mean active-feature "
            "deviation (zero when no features are active); score_i=s_i/(1+s_i). "
            "Scores are profile-relative."
        ),
        "isolation_forest": isolation,
        "feature_medians": {name: float(medians[i]) for i, name in enumerate(names)},
    }
PCA_METHOD_LABEL = "PCA-based experimental signal-novelty ranking for researcher review."
DEFAULT_PCA_COMPONENTS = 2
DEFAULT_PCA_BLOCKS = 5
DEFAULT_PCA_BUFFER_TRACES = 2


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return stable, one-based average ranks so Spearman handles ties."""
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


def _spearman_rank_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    if np.std(left_ranks) <= EPSILON or np.std(right_ranks) <= EPSILON:
        return None
    value = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    return value if np.isfinite(value) else None


def _contiguous_spatial_folds(
    trace_count: int, block_count: int, buffer_traces: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create contiguous held-out blocks and train indices outside their buffer."""
    if trace_count < 4:
        raise ValueError("at least four traces are required for spatial block scoring")
    if block_count < 2 or block_count > trace_count:
        raise ValueError("block_count must be between 2 and the number of traces")
    if buffer_traces < 0:
        raise ValueError("buffer_traces cannot be negative")
    all_indexes = np.arange(trace_count)
    folds = []
    for heldout in np.array_split(all_indexes, block_count):
        if heldout.size == 0:
            continue
        excluded = np.zeros(trace_count, dtype=bool)
        left = max(0, int(heldout[0]) - buffer_traces)
        right = min(trace_count, int(heldout[-1]) + buffer_traces + 1)
        excluded[left:right] = True
        train = all_indexes[~excluded]
        folds.append((train, heldout))
    return folds


def _pca_reconstruction_errors(
    training_features: np.ndarray,
    heldout_features: np.ndarray,
    components: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fit scaling and PCA on training rows only, then score held-out rows."""
    train = np.asarray(training_features, dtype=np.float64)
    heldout = np.asarray(heldout_features, dtype=np.float64)
    if train.ndim != 2 or heldout.ndim != 2 or train.shape[1] != heldout.shape[1]:
        raise ValueError("training and held-out features must be 2D with matching columns")
    if train.shape[0] < 2 or heldout.shape[0] < 1:
        raise ValueError("PCA needs at least two training rows and one held-out row")
    if not np.isfinite(train).all() or not np.isfinite(heldout).all():
        raise ValueError("PCA feature values must be finite")
    maximum = min(train.shape[0] - 1, train.shape[1])
    if not isinstance(components, (int, np.integer)) or components < 1 or components > maximum:
        raise ValueError(f"components must be between 1 and {maximum}")

    scaler_mean = np.mean(train, axis=0)
    scaler_scale = np.std(train, axis=0)
    scaler_scale = np.where(scaler_scale > EPSILON, scaler_scale, 1.0)
    train_scaled = (train - scaler_mean) / scaler_scale
    heldout_scaled = (heldout - scaler_mean) / scaler_scale
    pca_mean = np.mean(train_scaled, axis=0)
    train_centered = train_scaled - pca_mean
    heldout_centered = heldout_scaled - pca_mean

    _, _, right_vectors = np.linalg.svd(train_centered, full_matrices=False)
    basis = right_vectors[:components]
    reconstruction = (heldout_centered @ basis.T) @ basis
    errors = np.sqrt(np.mean((heldout_centered - reconstruction) ** 2, axis=1))
    return errors, {
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "pca_mean": pca_mean,
    }


def score_pca_novelty(
    extracted: dict[str, Any],
    *,
    components: int = DEFAULT_PCA_COMPONENTS,
    block_count: int = DEFAULT_PCA_BLOCKS,
    buffer_traces: int = DEFAULT_PCA_BUFFER_TRACES,
    sensitivity_components: list[int] | None = None,
) -> dict[str, Any]:
    """Cross-fit a PCA reconstruction model using contiguous, buffered trace blocks.

    Every trace is scored only while held out. The feature scaler and PCA basis
    for that score are fitted using training traces outside the held block and
    its spatial buffer. Reconstruction error is a relative novelty score, not
    a calibrated probability or target label.
    """
    values = np.asarray(extracted.get("_feature_matrix"), dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("extracted features must be a finite 2D matrix")
    folds = _contiguous_spatial_folds(values.shape[0], block_count, buffer_traces)
    max_components = min(values.shape[1], min(len(train) - 1 for train, _ in folds))
    if max_components < 1:
        raise ValueError("too few training traces remain after applying spatial buffers")
    if not isinstance(components, (int, np.integer)) or components < 1 or components > max_components:
        raise ValueError(f"components must be between 1 and {max_components} for these folds")

    if sensitivity_components is None:
        candidates = list(range(1, min(max_components, 5) + 1))
        if components not in candidates:
            candidates.append(int(components))
    else:
        candidates = sorted(set(int(value) for value in sensitivity_components))
        if not candidates or any(value < 1 or value > max_components for value in candidates):
            raise ValueError(f"sensitivity components must be between 1 and {max_components}")
        if components not in candidates:
            candidates.append(int(components))
            candidates.sort()

    all_scores = {value: np.full(values.shape[0], np.nan, dtype=np.float64) for value in candidates}
    fold_summaries = []
    for fold_number, (train, heldout) in enumerate(folds, start=1):
        for component_count in candidates:
            errors, _ = _pca_reconstruction_errors(
                values[train], values[heldout], component_count
            )
            all_scores[component_count][heldout] = errors
        fold_summaries.append({
            "fold": fold_number,
            "heldout_trace_numbers": (heldout + 1).tolist(),
            "training_trace_count": int(len(train)),
            "buffer_traces_each_side": int(buffer_traces),
        })

    selected = all_scores[int(components)]
    if not np.isfinite(selected).all():
        raise ValueError("PCA did not produce one finite held-out score per trace")
    selected_order = np.argsort(-selected, kind="stable")
    selected_rank = _average_ranks(-selected)
    top_count = min(5, values.shape[0])
    sensitivity = []
    for component_count in candidates:
        candidate_scores = all_scores[component_count]
        candidate_rank = _average_ranks(-candidate_scores)
        sensitivity.append({
            "components": int(component_count),
            "top_five_overlap_with_selected": int(
                len(set(selected_order[:top_count]) & set(np.argsort(-candidate_scores, kind="stable")[:top_count]))
            ),
            "spearman_rank_correlation_with_selected": _spearman_rank_correlation(
                selected_rank, candidate_rank
            ),
        })

    return {
        "method": PCA_METHOD_LABEL,
        "scores": selected.tolist(),
        "ranked_trace_numbers": (selected_order + 1).tolist(),
        "selected_components": int(components),
        "component_sensitivity": sensitivity,
        "cross_validation": {
            "method": "contiguous spatial block holdout with buffered training traces",
            "block_count": int(block_count),
            "buffer_traces": int(buffer_traces),
            "folds": fold_summaries,
            "scaling": "Each fold fits feature mean and standard deviation on training traces only.",
            "score_definition": (
                "Root mean squared PCA reconstruction residual in training-standardized "
                "feature space for each held-out trace."
            ),
        },
        "interpretation": (
            "Higher reconstruction error means the held-out trace features were less "
            "well represented by the fitted PCA subspace in this profile."
        ),
        "disclaimer": (
            "Research-only experimental novelty ranking. It is not a mine detector, "
            "target classification, probability, or validated detection result."
        ),
    }

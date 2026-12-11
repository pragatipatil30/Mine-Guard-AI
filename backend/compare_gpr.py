"""Compare original and processed MineGuard GPR amplitude matrices."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gpr_reader import read_reflexw_profile


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
DATA_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Stadler_et_al_publication_data"
    / "Radargram_data"
    / "canister_sand"
    / "ROHDATA"
)
BASE_NAME = "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM"
PROCESSED_PATH = BACKEND_DIR / "processed_gpr.npy"
OUTPUT_IMAGE = BACKEND_DIR / "gpr_comparison.png"


def _thirds(length: int) -> list[int]:
    return [part * length // 3 for part in range(4)]


def _symmetric_limit(matrix: np.ndarray) -> float:
    limit = float(np.max(np.abs(matrix)))
    return limit if math.isfinite(limit) and limit > 0 else 1.0


def main() -> None:
    original_list, metadata = read_reflexw_profile(
        DATA_DIR / f"{BASE_NAME}.DAT",
        DATA_DIR / f"{BASE_NAME}.PAR",
    )
    original = np.asarray(original_list, dtype=np.float64)
    processed = np.load(PROCESSED_PATH, allow_pickle=False)

    if original.ndim != 2 or processed.ndim != 2:
        raise ValueError(
            f"Expected two-dimensional matrices; got {original.shape} "
            f"and {processed.shape}"
        )
    if original.shape != processed.shape:
        raise ValueError(
            "Original and processed dimensions do not match: "
            f"{original.shape} versus {processed.shape}"
        )
    if original.shape != metadata["matrix_shape"]:
        raise ValueError(
            f"Reader metadata shape {metadata['matrix_shape']} does not match "
            f"the original matrix {original.shape}"
        )
    if not np.isfinite(original).all() or not np.isfinite(processed).all():
        raise ValueError("One of the matrices contains non-finite values.")

    trace_count, sample_count = original.shape
    original_rms = np.sqrt(np.mean(np.square(original), axis=1))
    processed_rms = np.sqrt(np.mean(np.square(processed), axis=1))
    processed_max_abs = np.max(np.abs(processed), axis=1)

    print("Matrix dimension check")
    print(f"  Original: {original.shape} (traces x stored samples)")
    print(f"  Processed: {processed.shape} (traces x stored samples)")
    print("  Dimensions match: yes")

    print("\nPer-trace amplitude metrics")
    print("  Trace | Original RMS | Processed RMS | Processed max |amplitude|")
    for index in range(trace_count):
        print(
            f"  {index + 1:5d} | {original_rms[index]:12.8f} | "
            f"{processed_rms[index]:13.8f} | "
            f"{processed_max_abs[index]:22.8f}"
        )

    top_indices = np.argsort(processed_rms)[-5:][::-1]
    print("\nFive traces with highest processed RMS")
    for rank, index in enumerate(top_indices, start=1):
        print(
            f"  {rank}. trace {index + 1}: processed RMS "
            f"{processed_rms[index]:.9g}, processed max |amplitude| "
            f"{processed_max_abs[index]:.9g}"
        )

    trace_edges = _thirds(trace_count)
    sample_edges = _thirds(sample_count)
    region_results: list[tuple[float, int, int]] = []
    print("\nProcessed mean absolute amplitude in a 3 x 3 grid")
    print("  Rows are early/middle/late time; columns are left/middle/right traces.")
    for time_region in range(3):
        sample_start = sample_edges[time_region]
        sample_end = sample_edges[time_region + 1]
        for trace_region in range(3):
            trace_start = trace_edges[trace_region]
            trace_end = trace_edges[trace_region + 1]
            region = processed[
                trace_start:trace_end,
                sample_start:sample_end,
            ]
            mean_absolute = float(np.mean(np.abs(region)))
            region_results.append((mean_absolute, time_region, trace_region))
            print(
                f"  time row {time_region + 1}, trace column {trace_region + 1} "
                f"(traces {trace_start + 1}-{trace_end}, samples "
                f"{sample_start}-{sample_end - 1}): {mean_absolute:.9g}"
            )

    spacing = float(metadata["trace_spacing"])
    profile_start = metadata["profile_start"]
    time_interval = float(metadata["time_interval"])
    time_begin = float(metadata["time_begin"])
    if profile_start is None or spacing <= 0 or time_interval <= 0:
        raise ValueError("PAR profile coordinates or sampling intervals are invalid.")

    x_left = float(profile_start) - spacing / 2
    x_right = float(profile_start) + (trace_count - 0.5) * spacing
    time_last = time_begin + (sample_count - 1) * time_interval
    y_bottom = time_last + time_interval / 2
    y_top = time_begin - time_interval / 2
    extent = (x_left, x_right, y_bottom, y_top)

    original_limit = _symmetric_limit(original)
    processed_limit = _symmetric_limit(processed)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

    original_image = axes[0].imshow(
        original,
        extent=extent,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="seismic",
        vmin=-original_limit,
        vmax=original_limit,
    )
    processed_image = axes[1].imshow(
        processed,
        extent=extent,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="seismic",
        vmin=-processed_limit,
        vmax=processed_limit,
    )

    distance_unit = str(metadata["distance_unit"])
    x_label = (
        "Distance along profile (m)"
        if distance_unit.upper().startswith("METER")
        else f"Distance along profile ({distance_unit})"
    )
    axes[0].set_title("Original amplitudes")
    axes[1].set_title("Background-removed, normalized amplitudes")
    for axis in axes:
        axis.set_xlabel(x_label)
    axes[0].set_ylabel("Two-way travel time (ns)")

    fig.colorbar(original_image, ax=axes[0], label="Amplitude")
    fig.colorbar(processed_image, ax=axes[1], label="Normalized amplitude")
    fig.suptitle("GPR Comparison — Canister in Sand")
    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGE, dpi=160)
    plt.close(fig)

    highest_region = max(region_results, key=lambda item: item[0])
    lowest_region = min(region_results, key=lambda item: item[0])
    print(f"\nComparison image saved: {OUTPUT_IMAGE}")
    print("\nWhat these numbers can and cannot tell us")
    print(
        "  RMS summarizes signal strength per trace, and the grid summarizes "
        "where normalized signal amplitude is larger or smaller in this profile. "
        f"The largest processed grid mean is in time row {highest_region[1] + 1}, "
        f"trace column {highest_region[2] + 1}; the smallest is in time row "
        f"{lowest_region[1] + 1}, trace column {lowest_region[2] + 1}. "
        "These metrics describe signal patterns only. Background removal can "
        "also suppress signal shared across traces, and none of these values "
        "identifies a mine or buried object."
    )

    for warning in metadata["warnings"]:
        print(f"Reader note: {warning}")


if __name__ == "__main__":
    main()

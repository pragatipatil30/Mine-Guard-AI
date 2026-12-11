"""Remove the across-trace mean and render a normalized GPR matrix."""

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
OUTPUT_MATRIX = BACKEND_DIR / "processed_gpr.npy"
OUTPUT_RADARGRAM = BACKEND_DIR / "processed_radargram.png"


def _print_statistics(label: str, matrix: np.ndarray) -> None:
    print(f"{label} dimensions (traces x stored samples): {matrix.shape}")
    print(f"{label} minimum: {np.min(matrix):.9g}")
    print(f"{label} maximum: {np.max(matrix):.9g}")
    print(f"{label} mean: {np.mean(matrix):.9g}")
    print(f"{label} standard deviation: {np.std(matrix):.9g}")


def main() -> None:
    dat_path = DATA_DIR / f"{BASE_NAME}.DAT"
    par_path = DATA_DIR / f"{BASE_NAME}.PAR"
    decoded, metadata = read_reflexw_profile(dat_path, par_path)

    original = np.asarray(decoded, dtype=np.float64)
    if original.ndim != 2 or original.shape != metadata["matrix_shape"]:
        raise ValueError(
            "Reader output does not match the declared matrix dimensions: "
            f"array={original.shape}, metadata={metadata['matrix_shape']}"
        )
    if not np.isfinite(original).all():
        raise ValueError("Original amplitude matrix contains non-finite values.")

    # Matrix rows are traces and columns are time samples. Subtract the
    # across-trace mean at each time sample from every trace.
    background = np.mean(original, axis=0, keepdims=True)
    background_removed = original - background

    # Scale the background-removed matrix to [-1, 1] for visualization.
    # A completely zero matrix stays zero rather than dividing by zero.
    max_abs_amplitude = float(np.max(np.abs(background_removed)))
    if max_abs_amplitude > 0 and math.isfinite(max_abs_amplitude):
        processed = background_removed / max_abs_amplitude
    else:
        processed = np.zeros_like(background_removed)

    if not np.isfinite(processed).all():
        raise ValueError("Processed matrix contains non-finite values.")

    _print_statistics("Original", original)
    _print_statistics("Processed", processed)

    np.save(OUTPUT_MATRIX, processed)

    traces, sample_count = processed.shape
    spacing = float(metadata["trace_spacing"])
    time_interval = float(metadata["time_interval"])
    profile_start = metadata["profile_start"]
    if profile_start is None:
        raise ValueError("PAR header does not define a profile start coordinate.")
    if spacing <= 0 or time_interval <= 0:
        raise ValueError("PAR trace spacing and time interval must be positive.")

    x_left = float(profile_start) - spacing / 2
    x_right = float(profile_start) + (traces - 0.5) * spacing
    time_begin = float(metadata["time_begin"])
    time_last = time_begin + (sample_count - 1) * time_interval
    y_bottom = time_last + time_interval / 2
    y_top = time_begin - time_interval / 2

    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(
        processed,
        extent=(x_left, x_right, y_bottom, y_top),
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="seismic",
        vmin=-1,
        vmax=1,
    )
    if str(metadata["distance_unit"]).upper().startswith("METER"):
        distance_label = "Distance along profile (m)"
    else:
        distance_label = f"Distance along profile ({metadata['distance_unit']})"

    ax.set_title("Background-Removed GPR Radargram — Canister in Sand")
    ax.set_xlabel(distance_label)
    ax.set_ylabel("Two-way travel time (ns)")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Normalized amplitude")
    fig.tight_layout()
    fig.savefig(OUTPUT_RADARGRAM, dpi=160)
    plt.close(fig)

    print(f"Processed matrix saved: {OUTPUT_MATRIX}")
    print(f"Processed radargram saved: {OUTPUT_RADARGRAM}")
    for warning in metadata["warnings"]:
        print(f"Reader note: {warning}")


if __name__ == "__main__":
    main()

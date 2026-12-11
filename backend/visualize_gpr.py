"""Render the included REFLEXW canister profile as a GPR radargram."""

from __future__ import annotations

import math
from pathlib import Path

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
OUTPUT_PATH = BACKEND_DIR / "gpr_radargram.png"


def main() -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        if exc.name == "matplotlib":
            raise SystemExit(
                "Matplotlib is missing. Install it in the project virtual "
                "environment with:\n"
                r"  .\backend\venv\Scripts\python.exe -m pip install matplotlib"
            ) from exc
        raise

    dat_path = DATA_DIR / f"{BASE_NAME}.DAT"
    par_path = DATA_DIR / f"{BASE_NAME}.PAR"
    amplitudes, metadata = read_reflexw_profile(dat_path, par_path)

    traces, stored_samples = metadata["matrix_shape"]
    spacing = float(metadata["trace_spacing"])
    time_step = float(metadata["time_interval"])
    distance_start = metadata["profile_start"]
    time_start = float(metadata["time_begin"])

    if distance_start is None:
        raise ValueError("PAR header does not define the profile start coordinate.")
    if spacing <= 0 or time_step <= 0:
        raise ValueError("PAR trace spacing and time interval must be positive.")

    # Place each pixel at the center of its trace/time sample.
    x_left = float(distance_start) - spacing / 2
    x_right = float(distance_start) + (traces - 0.5) * spacing
    first_time = time_start
    last_time = time_start + (stored_samples - 1) * time_step
    y_bottom = last_time + time_step / 2
    y_top = first_time - time_step / 2

    values = (value for trace in amplitudes for value in trace)
    max_abs_amplitude = max(abs(value) for value in values)
    if not math.isfinite(max_abs_amplitude) or max_abs_amplitude == 0:
        raise ValueError("The amplitude matrix has no finite nonzero scale.")

    fig, ax = plt.subplots(figsize=(11, 6))
    image = ax.imshow(
        amplitudes,
        extent=(x_left, x_right, y_bottom, y_top),
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="seismic",
        vmin=-max_abs_amplitude,
        vmax=max_abs_amplitude,
    )

    distance_unit = str(metadata["distance_unit"])
    if distance_unit.upper().startswith("METER"):
        x_label = "Distance along profile (m)"
    else:
        x_label = f"Distance along profile ({distance_unit})"

    ax.set_title("GPR Radargram — Canister in Sand")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Two-way travel time (ns)")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Amplitude")
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=160)
    plt.close(fig)

    print(f"Matrix dimensions (traces x stored samples): {metadata['matrix_shape']}")
    print(f"Saved radargram: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

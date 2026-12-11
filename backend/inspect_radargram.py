"""Inspect a rendered radargram and its original decoded GPR amplitudes."""

from __future__ import annotations

import heapq
import statistics
from pathlib import Path
from typing import Iterator

from PIL import Image

from gpr_reader import read_reflexw_profile


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
IMAGE_PATH = BACKEND_DIR / "gpr_radargram.png"
DATA_DIR = (
    PROJECT_DIR
    / "dataset"
    / "Stadler_et_al_publication_data"
    / "Radargram_data"
    / "canister_sand"
    / "ROHDATA"
)
BASE_NAME = "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM"
TOP_LOCATION_COUNT = 5


def _partition_edges(length: int) -> list[int]:
    """Return integer boundaries for three non-overlapping parts."""
    return [part * length // 3 for part in range(4)]


def _amplitude_locations(
    matrix: list[list[float]],
) -> Iterator[tuple[float, float, int, int]]:
    for trace_index, trace in enumerate(matrix):
        for sample_index, amplitude in enumerate(trace):
            yield (
                abs(amplitude),
                amplitude,
                trace_index,
                sample_index,
            )


def main() -> None:
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Radargram image not found: {IMAGE_PATH}")

    with Image.open(IMAGE_PATH) as image:
        image_dimensions = image.size
        image_mode = image.mode
        image_format = image.format

    dat_path = DATA_DIR / f"{BASE_NAME}.DAT"
    par_path = DATA_DIR / f"{BASE_NAME}.PAR"
    matrix, metadata = read_reflexw_profile(dat_path, par_path)

    trace_count, sample_count = metadata["matrix_shape"]
    flat_amplitudes = [amplitude for trace in matrix for amplitude in trace]

    print("Rendered image")
    print(f"  Dimensions (width x height): {image_dimensions[0]} x {image_dimensions[1]} pixels")
    print(f"  Colour mode: {image_mode}")
    print(f"  File format: {image_format}")

    print("\nOriginal decoded amplitude matrix")
    print(f"  Dimensions (traces x stored samples): {trace_count} x {sample_count}")
    print(f"  Minimum: {min(flat_amplitudes):.9g}")
    print(f"  Maximum: {max(flat_amplitudes):.9g}")
    print(f"  Mean: {statistics.fmean(flat_amplitudes):.9g}")
    print(f"  Standard deviation (population): {statistics.pstdev(flat_amplitudes):.9g}")

    trace_edges = _partition_edges(trace_count)
    sample_edges = _partition_edges(sample_count)
    region_means: list[tuple[float, int, int, int, int]] = []

    print("\nMean absolute amplitude in a 3 x 3 grid")
    print("  Grid rows correspond to early/middle/late time; columns to left/middle/right traces.")
    for time_region in range(3):
        sample_start = sample_edges[time_region]
        sample_end = sample_edges[time_region + 1]
        for trace_region in range(3):
            trace_start = trace_edges[trace_region]
            trace_end = trace_edges[trace_region + 1]
            values = [
                abs(matrix[trace_index][sample_index])
                for trace_index in range(trace_start, trace_end)
                for sample_index in range(sample_start, sample_end)
            ]
            mean_absolute = statistics.fmean(values)
            region_means.append(
                (
                    mean_absolute,
                    time_region,
                    trace_region,
                    sample_start,
                    sample_end,
                )
            )
            print(
                f"  time row {time_region + 1}, trace column {trace_region + 1} "
                f"(traces {trace_start + 1}-{trace_end}, "
                f"samples {sample_start}-{sample_end - 1}): "
                f"{mean_absolute:.9g}"
            )

    strongest = heapq.nlargest(
        TOP_LOCATION_COUNT,
        _amplitude_locations(matrix),
        key=lambda item: item[0],
    )
    time_begin = float(metadata["time_begin"])
    time_interval = float(metadata["time_interval"])

    print(f"\nTop {TOP_LOCATION_COUNT} absolute-amplitude sample locations")
    for rank, (absolute_amplitude, amplitude, trace_index, sample_index) in enumerate(
        strongest, start=1
    ):
        travel_time = time_begin + sample_index * time_interval
        print(
            f"  {rank}. trace {trace_index + 1}, "
            f"two-way travel time {travel_time:.9g} ns, "
            f"amplitude {amplitude:.9g} "
            f"(absolute amplitude {absolute_amplitude:.9g})"
        )

    highest_region = max(region_means, key=lambda item: item[0])
    lowest_region = min(region_means, key=lambda item: item[0])
    print("\nCautious numerical interpretation")
    print(
        f"  The highest grid mean absolute amplitude is in time row "
        f"{highest_region[1] + 1}, trace column {highest_region[2] + 1}; "
        f"the lowest is in time row {lowest_region[1] + 1}, "
        f"trace column {lowest_region[2] + 1}. This describes relative signal "
        f"amplitude in this profile only. Strong samples can reflect targets, "
        f"soil boundaries, antenna effects, or noise; these numbers alone "
        f"cannot identify or locate a buried object."
    )

    if metadata["warnings"]:
        print("\nReader notes")
        for warning in metadata["warnings"]:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()

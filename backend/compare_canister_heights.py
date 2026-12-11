"""Compare canister profiles acquired at three antenna heights.

Each profile is decoded independently, background-removed across traces,
normalized by its own maximum absolute amplitude, and plotted against the
physical axes recorded in its PAR header.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gpr_reader import read_reflexw_profile


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
DATA_DIR = (
    PROJECT_DIR / "dataset" / "Stadler_et_al_publication_data"
    / "Radargram_data" / "canister_sand" / "ROHDATA"
)
OUTPUT_IMAGE = BACKEND_DIR / "canister_height_comparison.png"
PROFILES = (
    ("0 cm", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM"),
    ("7 cm", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM"),
    ("16 cm", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM"),
)


def _heat_color(value: float) -> tuple[int, int, int]:
    """A simple blue-white-red diverging map for normalized amplitudes."""
    value = max(-1.0, min(1.0, value))
    if value < 0:
        mix = value + 1.0
        return (round(255 * mix), round(255 * mix), 255)
    mix = 1.0 - value
    return (255, round(255 * mix), round(255 * mix))


def _draw_profile(draw: ImageDraw.ImageDraw, panel: dict, x0: int, width: int,
                  top: int, heat_height: int, rms_top: int, rms_height: int) -> None:
    matrix = panel["matrix"]
    traces, samples = matrix.shape
    left, right = x0 + 62, x0 + width - 18
    heat_bottom = top + heat_height

    # Nearest-neighbour display resizing only affects the image rendering.
    # All numeric calculations below use the original decoded matrix.
    trace_index = np.minimum((np.arange(left, right) - left) * traces // (right - left), traces - 1)
    sample_index = np.minimum(np.arange(heat_height) * samples // heat_height, samples - 1)
    pixels = np.empty((heat_height, right - left, 3), dtype=np.uint8)
    for col, ti in enumerate(trace_index):
        pixels[:, col, :] = [_heat_color(float(matrix[ti, si])) for si in sample_index]
    heat = Image.fromarray(pixels, mode="RGB")
    panel["canvas"].paste(heat, (left, top))

    draw.rectangle((left, top, right, heat_bottom), outline=(35, 35, 35), width=1)
    draw.text((x0 + 5, top - 34), f"Antenna height: {panel['label']}", fill=(20, 20, 20))
    draw.text((x0 + 3, top + heat_height // 2 - 8), "Time (ns)", fill=(20, 20, 20))
    for frac in (0.0, 0.5, 1.0):
        y = top + int(frac * heat_height)
        t = panel["time_start"] + frac * (panel["time_end"] - panel["time_start"])
        draw.line((left - 4, y, left, y), fill=(30, 30, 30))
        draw.text((x0 + 20, y - 7), f"{t:.1f}", fill=(20, 20, 20))

    distance_start, distance_end = panel["distance_start"], panel["distance_end"]
    for frac in (0.0, 0.5, 1.0):
        x = left + int(frac * (right - left))
        d = distance_start + frac * (distance_end - distance_start)
        draw.line((x, heat_bottom, x, heat_bottom + 4), fill=(30, 30, 30))
        draw.text((x - 14, heat_bottom + 5), f"{d:.1f}", fill=(20, 20, 20))
    draw.text((left + 110, heat_bottom + 24), "Distance along profile (m)", fill=(20, 20, 20))

    # Per-trace RMS is aligned to the same physical distance axis.
    rms = panel["rms"]
    r_bottom = rms_top + rms_height
    draw.rectangle((left, rms_top, right, r_bottom), outline=(70, 70, 70), width=1)
    draw.text((left, rms_top - 21), "Per-trace RMS (normalized amplitude)", fill=(20, 20, 20))
    peak = float(rms.max()) or 1.0
    points = []
    for i, value in enumerate(rms):
        x = left + round(i * (right - left) / max(traces - 1, 1))
        y = r_bottom - round(float(value) / peak * (rms_height - 4))
        points.append((x, y))
    draw.line(points, fill=(150, 30, 30), width=3)
    for d in panel["top_distances"]:
        x = left + round((d - distance_start) / (distance_end - distance_start) * (right - left))
        draw.line((x, rms_top, x, r_bottom), fill=(30, 80, 150), width=1)


def main() -> None:
    panels = []
    for label, base in PROFILES:
        dat_path, par_path = DATA_DIR / f"{base}.DAT", DATA_DIR / f"{base}.PAR"
        if not dat_path.is_file() or not par_path.is_file():
            raise FileNotFoundError(f"Missing matching profile pair: {dat_path} / {par_path}")
        decoded, metadata = read_reflexw_profile(dat_path, par_path)
        original = np.asarray(decoded, dtype=np.float64)
        if original.shape != tuple(metadata["matrix_shape"]):
            raise ValueError(f"Decoded shape does not match PAR metadata for {base}")
        if not np.isfinite(original).all():
            raise ValueError(f"Non-finite amplitude found in {base}")

        # Subtract each time sample's across-trace mean, then scale this
        # profile independently to [-1, 1].
        background_removed = original - original.mean(axis=0, keepdims=True)
        scale = float(np.max(np.abs(background_removed)))
        normalized = background_removed / scale if scale > 0 and math.isfinite(scale) else np.zeros_like(background_removed)
        rms = np.sqrt(np.mean(normalized ** 2, axis=1))

        spacing = float(metadata["trace_spacing"])
        start = float(metadata["profile_start"])
        end = float(metadata["profile_end"])
        distances = start + np.arange(original.shape[0]) * spacing
        time_start = float(metadata["time_begin"])
        time_end = time_start + (original.shape[1] - 1) * float(metadata["time_interval"])
        top_idx = np.argsort(rms)[-5:][::-1]
        top_distances = distances[top_idx]
        panels.append({
            "label": label, "matrix": normalized, "rms": rms,
            "trace_count": original.shape[0], "sample_count": original.shape[1],
            "distance_start": start, "distance_end": end,
            "distance_last_trace": float(distances[-1]),
            "time_start": time_start, "time_end": time_end,
            "spacing": spacing, "time_interval": float(metadata["time_interval"]),
            "top_idx": top_idx, "top_distances": top_distances,
            "top_rms": rms[top_idx], "original_stats": (float(original.min()), float(original.max())),
            "processed_stats": (float(normalized.min()), float(normalized.max())),
            "warnings": metadata["warnings"],
        })

    # Independent scaling/dimensions are retained for each profile; panel
    # rendering maps each one separately to the same sized display area.
    width, height = 1740, 1040
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.text((24, 18), "Canister-in-sand profiles by antenna height", font=font, fill=(15, 15, 15))
    draw.text((24, 40), "Independent background removal and normalization; vertical axis: two-way time (ns); horizontal axis: distance (m)", font=font, fill=(55, 55, 55))
    panel_width = 570
    for panel_num, panel in enumerate(panels):
        panel["canvas"] = image
        _draw_profile(draw, panel, panel_num * panel_width, panel_width, 110, 560, 785, 155)

    # Draw a simple amplitude colour key.
    key_x, key_y, key_w, key_h = 1510, 86, 190, 18
    for x in range(key_w):
        value = 2.0 * x / (key_w - 1) - 1.0
        draw.line((key_x + x, key_y, key_x + x, key_y + key_h), fill=_heat_color(value))
    draw.rectangle((key_x, key_y, key_x + key_w, key_y + key_h), outline=(40, 40, 40))
    draw.text((key_x, key_y + 23), "-1", fill=(25, 25, 25))
    draw.text((key_x + key_w - 20, key_y + 23), "+1", fill=(25, 25, 25))
    image.save(OUTPUT_IMAGE)

    print("Profiles decoded independently (traces x stored samples):")
    for panel in panels:
        print(f"\n{panel['label']}: {panel['trace_count']} traces x {panel['sample_count']} samples")
        print(f"  PAR profile range: {panel['distance_start']:.6f} to {panel['distance_end']:.6f} m")
        print(f"  First-to-last trace centres: {panel['distance_start']:.6f} to {panel['distance_last_trace']:.6f} m; spacing {panel['spacing']:.6f} m")
        print(f"  Two-way time: {panel['time_start']:.6f} to {panel['time_end']:.6f} ns; interval {panel['time_interval']:.9f} ns")
        print(f"  Top five processed RMS traces (1-based trace, distance m, RMS):")
        for i, dist, value in zip(panel["top_idx"], panel["top_distances"], panel["top_rms"]):
            print(f"    {int(i) + 1:2d}, {dist:.6f} m, {value:.6f}")
        print(f"  Strongest five-trace span: {panel['top_distances'].min():.3f} to {panel['top_distances'].max():.3f} m")
        print(f"  Normalized amplitude range: {panel['processed_stats'][0]:.6f} to {panel['processed_stats'][1]:.6f}")
        for warning in panel["warnings"]:
            print(f"  Reader note: {warning}")
    print(f"\nComparison image saved: {OUTPUT_IMAGE}")
    print("Interpretation: these are relative signal-energy patterns after per-profile processing, not target detections.")


if __name__ == "__main__":
    main()


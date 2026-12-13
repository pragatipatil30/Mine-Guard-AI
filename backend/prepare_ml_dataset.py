from pathlib import Path
import csv
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "dataset" / "Stadler_et_al_publication_data" / "Radargram_data"
OUTPUT_DIR = Path(__file__).resolve().parent / "ml_experiment"

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpr_reader import read_reflexw_profile
from anomaly_analysis import extract_trace_features


SELECTED_PROFILES = [
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM.DAT"),
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM.DAT"),
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM.DAT"),
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PUNKT_PLUS_16CM.DAT"),
    ("canister_sand", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PUNKT_PLUS_7CM.DAT"),
    ("grenade_shell_sand", "NEW_PROFILES_SAND_0_GRAD_GESCHOSS_PUNKT_PLUS_16CM.DAT"),
    ("grenade_shell_sand", "NEW_PROFILES_SAND_0_GRAD_GESCHOSS_PUNKT_PLUS_7CM.DAT"),
    ("metal_plate_sand_silty_clay", "NEW_PROFILES_LEHM_0_GRAD_MP_PLUS_0CM_NEW_DEBYE_2023_2.DAT"),
    ("mortar_shell_gravel", "NEW_PROFILES_SCHOTTER_0_GRAD_MOERSER_SCHOTTER_MOERSER_0GRAD.DAT"),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    manifest_rows = []
    expected_feature_names = None

    for category, filename in SELECTED_PROFILES:
        matches = list(DATA_ROOT.rglob(filename))

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one match for {filename}; found {len(matches)}"
            )

        dat_path = matches[0]
        par_path = dat_path.with_suffix(".PAR")

        if not par_path.exists():
            raise FileNotFoundError(f"Missing PAR file: {par_path}")

        decoded, metadata = read_reflexw_profile(dat_path, par_path)
        matrix = np.asarray(decoded, dtype=np.float64)

        if matrix.shape != (51, 7791):
            raise ValueError(
                f"Unexpected matrix shape for {filename}: {matrix.shape}"
            )

        start = float(metadata["profile_start"])
        spacing = float(metadata["trace_spacing"])
        time_start = float(metadata["time_begin"])
        dt = float(metadata["time_interval"])

        distances = start + np.arange(matrix.shape[0]) * spacing
        times = time_start + np.arange(matrix.shape[1]) * dt

        extracted = extract_trace_features(matrix, distances, times)

        feature_names = extracted["_feature_names"]
        feature_matrix = extracted["_feature_matrix"]

        if expected_feature_names is None:
            expected_feature_names = feature_names
        elif feature_names != expected_feature_names:
            raise ValueError(f"Feature mismatch in {filename}")

        if feature_matrix.shape != (51, len(feature_names)):
            raise ValueError(f"Unexpected feature matrix shape: {feature_matrix.shape}")

        profile_id = f"{category}/{dat_path.stem}"

        for i in range(matrix.shape[0]):
            row = {
                "profile_id": profile_id,
                "category": category,
                "filename": filename,
                "trace_number": i + 1,
                "distance_m": float(distances[i]),
            }

            for j, feature_name in enumerate(feature_names):
                row[feature_name] = float(feature_matrix[i, j])

            all_rows.append(row)

        manifest_rows.append({
            "profile_id": profile_id,
            "category": category,
            "filename": filename,
            "traces": matrix.shape[0],
            "samples": matrix.shape[1],
            "features": len(feature_names),
            "distance_start_m": float(distances[0]),
            "distance_end_m": float(distances[-1]),
            "time_start_ns": float(times[0]),
            "time_end_ns": float(times[-1]),
        })

        print(f"Processed: {category} | {filename}")
        print(f"  Matrix: {matrix.shape} | Features: {feature_matrix.shape}")

    feature_columns = [
        "profile_id", "category", "filename", "trace_number", "distance_m"
    ] + expected_feature_names

    feature_path = OUTPUT_DIR / "trace_features.csv"
    manifest_path = OUTPUT_DIR / "profile_manifest.csv"

    with feature_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=feature_columns)
        writer.writeheader()
        writer.writerows(all_rows)

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\nDATASET PREPARATION COMPLETE")
    print(f"Profiles: {len(manifest_rows)}")
    print(f"Total traces: {len(all_rows)}")
    print(f"Features per trace: {len(expected_feature_names)}")
    print(f"Feature CSV: {feature_path}")
    print(f"Manifest CSV: {manifest_path}")


if __name__ == "__main__":
    main()

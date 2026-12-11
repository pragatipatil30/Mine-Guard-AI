"""Read the included canister sample and print basic decode checks."""

import math
import statistics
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

amplitudes, metadata = read_reflexw_profile(
    DATA_DIR / f"{BASE_NAME}.DAT",
    DATA_DIR / f"{BASE_NAME}.PAR",
)

assert metadata["matrix_shape"] == (51, 7791)
assert len(amplitudes) == 51
assert all(len(trace) == 7791 for trace in amplitudes)
assert metadata["measurement_samples"] == 7790
assert metadata["stored_samples_per_trace"] == 7791
assert metadata["format_code"] == 3
assert metadata["dat_size_bytes"] == 1_597_218
assert metadata["trace_numbers"] == list(range(1, 52))
assert all(math.isfinite(value) for trace in amplitudes for value in trace)

all_amplitudes = [value for trace in amplitudes for value in trace]
mean_amplitude = statistics.fmean(all_amplitudes)
rms_amplitude = math.sqrt(statistics.fmean(value * value for value in all_amplitudes))

print(f"Matrix dimensions (traces x stored samples): {metadata['matrix_shape']}")
print(f"PAR MeasureSamples: {metadata['measurement_samples']}")
print(f"Stored samples per trace: {metadata['stored_samples_per_trace']}")
print(f"Trace header bytes: {metadata['trace_header_bytes']}")
print(f"Trace-header NoOfSamples values: {sorted(set(metadata['per_trace_sample_counts']))}")
print(f"DAT bytes: {metadata['dat_size_bytes']}")
print(f"Format: {metadata['amplitude_format']}")
print(f"Trace spacing: {metadata['trace_spacing']:.10g} {metadata['distance_unit']}")
print(f"Time interval: {metadata['time_interval']:.10g} {metadata['time_unit']}")
print(f"Profile coordinates: {metadata['profile_start']} to {metadata['profile_end']} {metadata['distance_unit']}")
print(f"Amplitude count: {len(all_amplitudes)}")
print(f"Amplitude min: {min(all_amplitudes):.9g}")
print(f"Amplitude max: {max(all_amplitudes):.9g}")
print(f"Amplitude mean: {mean_amplitude:.9g}")
print(f"Amplitude RMS: {rms_amplitude:.9g}")
for warning in metadata["warnings"]:
    print(f"Warning: {warning}")

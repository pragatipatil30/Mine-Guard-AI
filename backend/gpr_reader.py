"""Read REFLEXW version 8.0 profile headers and 32-bit trace data."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any


PAR_HEADER_SIZE = 3568
PAR_STRING_SIZE = 21
PAR_STRINGS_OFFSET = 0
PAR_INTEGERS_OFFSET = 420
PAR_LONG_INTEGERS_OFFSET = 484
PAR_DOUBLES_OFFSET = 492

# REFLEXW v8 TraceRecord with record alignment disabled ($A-).
# The eight trailing floats are the documented Dummys, not radar samples.
TRACE_HEADER = struct.Struct("<7i h i f d d 2d 2d 2d d f d 8f")
TRACE_HEADER_SIZE = 154


def _pascal_string(header: bytes, index: int) -> str:
    """Read a 1-based REFLEXW String[20] from the fixed header."""
    start = PAR_STRINGS_OFFSET + (index - 1) * PAR_STRING_SIZE
    length = header[start]
    if length > 20:
        raise ValueError(
            f"Invalid PAR string length {length} at byte offset {start}"
        )
    raw = header[start + 1 : start + 1 + length]
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Non-ASCII PAR string at byte offset {start}"
        ) from exc


def read_par_metadata(par_path: str | Path) -> dict[str, Any]:
    """Read the documented REFLEXW v8 fixed header fields from a .PAR file."""
    path = Path(par_path)
    header = path.read_bytes()
    if len(header) != PAR_HEADER_SIZE:
        raise ValueError(
            f"Expected a {PAR_HEADER_SIZE}-byte REFLEXW v8 PAR header, "
            f"got {len(header)} bytes: {path}"
        )

    strings = {index: _pascal_string(header, index) for index in range(1, 21)}
    integers = struct.unpack_from("<16i", header, PAR_INTEGERS_OFFSET)
    long_integers = struct.unpack_from("<2i", header, PAR_LONG_INTEGERS_OFFSET)
    doubles = struct.unpack_from("<20d", header, PAR_DOUBLES_OFFSET)

    sample_count = integers[0]  # ParmIntegers[1], MeasureSamples
    format_code = integers[8]  # ParmIntegers[9], FormatCode
    trace_count = long_integers[0]  # ParmLongInt[1], ScansMeasured

    if sample_count <= 0:
        raise ValueError(f"Invalid MeasureSamples value: {sample_count}")
    if trace_count <= 0:
        raise ValueError(f"Invalid ScansMeasured value: {trace_count}")
    if format_code not in (2, 3):
        raise ValueError(f"Unsupported REFLEXW FormatCode: {format_code}")

    profile_direction = strings[2]
    coordinate_indexes = {"X": (7, 10), "Y": (8, 11), "Z": (9, 12)}
    if profile_direction in coordinate_indexes:
        start_index, end_index = coordinate_indexes[profile_direction]
        profile_start = doubles[start_index]
        profile_end = doubles[end_index]
    else:
        profile_start = None
        profile_end = None

    return {
        "par_path": str(path),
        "header_size_bytes": len(header),
        "profile_direction": profile_direction,
        "profile_constant": strings[3],
        "measurement_type": strings[4],
        "plot_mode": strings[9],
        "distance_unit": strings[13],
        "time_unit": strings[14],
        "distance_axis_name": strings[16],
        "time_axis_name": strings[17],
        "amplitude_dimension": strings[18],
        "profile_start": profile_start,
        "profile_end": profile_end,
        "measurement_samples": sample_count,
        "trace_count": trace_count,
        "format_code": format_code,
        "trace_spacing": doubles[0],
        "time_interval": doubles[1],
        "measurement_time": doubles[2],
        "time_begin": doubles[3],
    }


def read_reflexw_profile(
    dat_path: str | Path, par_path: str | Path
) -> tuple[list[list[float]], dict[str, Any]]:
    """Read a REFLEXW v8 .DAT/.PAR pair without dropping stored samples.

    The v8 specification declares MeasureSamples and describes a trace array
    indexed 0..MeasureSamples. Thus the physical record stores MeasureSamples
    + 1 floats. Every stored float is returned.

    Some files may have zero in the per-trace NoOfSamples field even though
    PAR provides a valid count. Such zero fields are retained as a warning;
    nonzero per-trace counts must agree with PAR.
    """
    metadata = read_par_metadata(par_path)
    if metadata["format_code"] != 3:
        raise ValueError(
            "This reader currently supports FormatCode 3 "
            "(new 32-bit floating point) only."
        )

    sample_count = int(metadata["measurement_samples"])
    trace_count = int(metadata["trace_count"])
    stored_samples = sample_count + 1
    sample_bytes = stored_samples * 4
    record_size = TRACE_HEADER_SIZE + sample_bytes
    expected_size = trace_count * record_size

    path = Path(dat_path)
    data = path.read_bytes()
    if len(data) != expected_size:
        raise ValueError(
            f"DAT size mismatch for {path}: expected {expected_size} bytes "
            f"({trace_count} traces x {TRACE_HEADER_SIZE}-byte trace header "
            f"+ {stored_samples} float32 samples), got {len(data)} bytes"
        )

    amplitudes: list[list[float]] = []
    trace_numbers: list[int] = []
    per_trace_sample_counts: list[int] = []
    raw_trace_distances: list[float] = []
    sample_struct = struct.Struct(f"<{stored_samples}f")

    for trace_index in range(trace_count):
        record_start = trace_index * record_size
        fields = TRACE_HEADER.unpack_from(data, record_start)
        trace_number, trace_sample_count = fields[0], fields[1]

        expected_trace_number = trace_index + 1
        if trace_number != expected_trace_number:
            raise ValueError(
                f"Unexpected trace number {trace_number} at record "
                f"{expected_trace_number}"
            )
        if trace_sample_count not in (0, sample_count):
            raise ValueError(
                f"Trace {trace_number} declares {trace_sample_count} samples; "
                f"PAR declares {sample_count}"
            )

        trace_numbers.append(trace_number)
        per_trace_sample_counts.append(trace_sample_count)
        # Distance is the documented Double field after ShotElevation.
        raw_trace_distances.append(float(fields[11]))

        samples_start = record_start + TRACE_HEADER_SIZE
        samples = list(sample_struct.unpack_from(data, samples_start))
        if not all(math.isfinite(value) for value in samples):
            raise ValueError(f"Non-finite amplitude in trace {trace_number}")
        amplitudes.append(samples)

    warnings: list[str] = []
    if any(count == 0 for count in per_trace_sample_counts):
        warnings.append(
            "Per-trace NoOfSamples is zero; the sample array length was read "
            "from the PAR MeasureSamples field and the documented "
            "0..MeasureSamples array convention."
        )
    if len(set(raw_trace_distances)) == 1 and trace_count > 1:
        warnings.append(
            "The per-trace Distance field is constant; use the PAR profile "
            "coordinates and trace spacing to construct the distance axis."
        )

    metadata.update(
        {
            "dat_path": str(path),
            "dat_size_bytes": len(data),
            "trace_header_bytes": TRACE_HEADER_SIZE,
            "stored_samples_per_trace": stored_samples,
            "amplitude_format": "little-endian IEEE 754 float32",
            "trace_spacing_unit": metadata["distance_unit"],
            "time_interval_unit": metadata["time_unit"],
            "trace_numbers": trace_numbers,
            "per_trace_sample_counts": per_trace_sample_counts,
            "trace_header_distance": raw_trace_distances,
            "matrix_shape": (trace_count, stored_samples),
            "warnings": warnings,
        }
    )
    return amplitudes, metadata

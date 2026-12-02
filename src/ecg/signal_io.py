"""Input parsing helpers for single-lead ECG signal uploads."""

from __future__ import annotations

import csv

import numpy as np

from . import config as C


def parse_samples(raw: bytes) -> np.ndarray:
    """Parse numeric samples, optionally selecting the signal column from a CSV header."""
    text = raw.decode("utf-8-sig", errors="ignore")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("No numeric samples found.")

    comma_separated = "," in lines[0]
    rows = [
        next(csv.reader([line])) if comma_separated else line.split()
        for line in lines
    ]

    header = [field.strip().lower().replace(" ", "_") for field in rows[0]]
    index_columns = {
        "id", "index", "record_id", "sample_id", "sampleid", "time",
        "time_s", "time_seconds", "timestamp", "timestamp_s",
        "rhythm_label", "label", "class", "unnamed:_0",
    }
    signal_columns = {
        "ecg", "ecg_signal", "ecg_value", "ecg_mv", "ecg_signal_mv", "signal",
        "signal_value", "value", "voltage", "mlii", "lead_1", "lead1",
    }
    has_header = False
    try:
        [float(field) for field in rows[0]]
    except ValueError as error:
        if not any(field in index_columns | signal_columns for field in header):
            raise ValueError(f"Could not parse numeric samples: {error}") from error
        has_header = True

    if has_header:
        if len(rows) == 1:
            raise ValueError("No samples found after the CSV header.")
        if len(header) == 1:
            signal_index = 0
        else:
            matches = [i for i, field in enumerate(header) if field in signal_columns]
            if not matches:
                matches = [i for i, field in enumerate(header) if field not in index_columns]
            if len(matches) != 1:
                raise ValueError("CSV header must identify exactly one ECG signal column.")
            signal_index = matches[0]

        try:
            values = [float(row[signal_index]) for row in rows[1:]]
        except (IndexError, ValueError) as error:
            raise ValueError(f"Could not parse numeric samples: {error}") from error
    else:
        try:
            values = [float(field) for row in rows for field in row]
        except ValueError as error:
            raise ValueError(f"Could not parse numeric samples: {error}") from error

    if len(values) < C.WINDOW_SIZE:
        raise ValueError(f"Need at least {C.WINDOW_SIZE} samples, got {len(values)}.")
    return np.asarray(values, dtype=np.float64)

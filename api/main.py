"""FastAPI inference server.

Endpoints:
  GET  /health          -> model availability + metadata
  POST /analyze         -> upload an ECG, get per-beat arrhythmia predictions

Accepted uploads:
  - a CSV / whitespace / newline list of numeric samples (single lead), or
  - a MIT-BIH .dat+.hea pair loaded server-side by record id (?record=...).

Run:  uv run uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import csv
import io

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ecg import config as C
from ecg.inference import classify_signal, load_model

app = FastAPI(title="ECG Arrhythmia Detection API", version="0.1.0")

# Allow the Vite dev server (localhost:5173) to call the API in development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    try:
        _, meta = load_model()
        return {"status": "ok", "model_loaded": True, "meta": meta,
                "classes": {c: C.CLASS_NAMES[c] for c in C.CLASSES}}
    except FileNotFoundError:
        return {"status": "ok", "model_loaded": False,
                "detail": "No trained model found. Run `uv run python -m ecg.train` first."}


def _parse_samples(raw: bytes) -> np.ndarray:
    """Parse numeric samples, optionally selecting the signal column from a CSV header."""
    text = raw.decode("utf-8-sig", errors="ignore")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise HTTPException(400, "No numeric samples found.")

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
    except ValueError as e:
        if not any(field in index_columns | signal_columns for field in header):
            raise HTTPException(400, f"Could not parse numeric samples: {e}")
        has_header = True

    if has_header:
        if len(rows) == 1:
            raise HTTPException(400, "No samples found after the CSV header.")
        if len(header) == 1:
            signal_index = 0
        else:
            matches = [i for i, field in enumerate(header) if field in signal_columns]
            if not matches:
                matches = [i for i, field in enumerate(header) if field not in index_columns]
            if len(matches) != 1:
                raise HTTPException(
                    400, "CSV header must identify exactly one ECG signal column."
                )
            signal_index = matches[0]

        try:
            values = [float(row[signal_index]) for row in rows[1:]]
        except (IndexError, ValueError) as e:
            raise HTTPException(400, f"Could not parse numeric samples: {e}")
    else:
        try:
            values = [float(field) for row in rows for field in row]
        except ValueError as e:
            raise HTTPException(400, f"Could not parse numeric samples: {e}")

    if len(values) < C.WINDOW_SIZE:
        raise HTTPException(400, f"Need at least {C.WINDOW_SIZE} samples, got {len(values)}.")
    return np.asarray(values, dtype=np.float64)


@app.post("/analyze")
async def analyze(
    file: UploadFile | None = File(default=None),
    record: int | None = Query(default=None, description="MIT-BIH record id to load server-side"),
    sample_rate: int = Query(default=C.SAMPLE_RATE),
) -> dict:
    try:
        load_model()
    except FileNotFoundError:
        raise HTTPException(503, "No trained model available. Train the model first.")

    if record is not None:
        signal, sample_rate = _load_record_signal(record)
    elif file is not None:
        image_extension = (file.filename or "").lower().endswith((".png", ".jpg", ".jpeg"))
        if (file.content_type or "").lower().startswith("image/") or image_extension:
            raise HTTPException(
                415,
                "ECG image analysis is not supported. Upload CSV or TXT signal samples instead.",
            )
        signal = _parse_samples(await file.read())
    else:
        raise HTTPException(400, "Provide either an uploaded file or a ?record= id.")

    return classify_signal(signal, sample_rate)


def _load_record_signal(record: int) -> tuple[np.ndarray, int]:
    import wfdb
    path = C.RAW_DIR / str(record)
    if not path.with_suffix(".dat").exists():
        raise HTTPException(404, f"Record {record} not downloaded. Run the data pipeline first.")
    rec = wfdb.rdrecord(str(path))
    return rec.p_signal[:, 0].astype(np.float64), int(rec.fs)

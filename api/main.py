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

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ecg import config as C
from ecg.inference import classify_signal, load_model
from ecg.signal_io import parse_samples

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
        try:
            signal = parse_samples(await file.read())
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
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

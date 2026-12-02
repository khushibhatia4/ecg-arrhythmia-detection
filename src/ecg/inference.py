"""Inference helpers shared by the API: load model, detect beats, classify.

Given a raw single-lead ECG signal, this reproduces the training-time
preprocessing (band-pass + per-beat z-score), finds R-peaks, windows each beat,
and returns per-beat predictions with probabilities.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch
from scipy.signal import find_peaks

from . import config as C
from .data import _bandpass, _normalize
from .model import ECGNet


@lru_cache(maxsize=1)
def load_model() -> tuple[ECGNet, dict]:
    """Load the trained model and its metadata once, then cache it."""
    meta_path = C.MODEL_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    model = ECGNet()
    model.load_state_dict(torch.load(C.MODEL_DIR / "ecgnet.pt", map_location="cpu"))
    model.eval()
    return model, meta


def detect_rpeaks(signal: np.ndarray, sample_rate: int = C.SAMPLE_RATE) -> np.ndarray:
    """Simple R-peak detector for demo/inference on arbitrary uploads.

    Not a clinical-grade detector — it's a Pan-Tompkins-style heuristic good
    enough to place beat windows. For the MIT-BIH evaluation we use the expert
    annotations instead (see data.py); this path is only for user uploads that
    have no annotations.
    """
    # Keep T-waves from being counted as extra beats while allowing rates up
    # to roughly 170 bpm. This remains a demo-grade heuristic.
    min_distance = int(0.35 * sample_rate)
    # Height threshold relative to signal statistics.
    thresh = signal.mean() + 0.5 * signal.std()
    peaks, _ = find_peaks(signal, distance=min_distance, height=thresh)
    return peaks


def classify_signal(signal: np.ndarray, sample_rate: int = C.SAMPLE_RATE) -> dict:
    """Classify every detected beat in a raw single-lead ECG.

    Returns a dict with the filtered signal (downsampled hint for plotting),
    and a list of beats: {sample, time_s, label, confidence, probabilities}.
    """
    model, meta = load_model()
    before = meta.get("window_before", C.WINDOW_BEFORE)
    after = meta.get("window_after", C.WINDOW_AFTER)

    signal = np.asarray(signal, dtype=np.float64)
    filtered = _bandpass(signal)
    rpeaks = detect_rpeaks(filtered, sample_rate)

    windows, valid_peaks = [], []
    n = len(filtered)
    for p in rpeaks:
        start, end = p - before, p + after
        if start < 0 or end > n:
            continue
        windows.append(_normalize(filtered[start:end]).astype(np.float32))
        valid_peaks.append(int(p))

    beats = []
    if windows:
        X = torch.from_numpy(np.stack(windows))
        with torch.no_grad():
            probs = torch.softmax(model(X.unsqueeze(1)), dim=1).numpy()
        for p, prob in zip(valid_peaks, probs):
            idx = int(prob.argmax())
            beats.append({
                "sample": p,
                "time_s": round(p / sample_rate, 3),
                "label": C.CLASSES[idx],
                "label_name": C.CLASS_NAMES[C.CLASSES[idx]],
                "confidence": round(float(prob[idx]), 3),
                "probabilities": {C.CLASSES[i]: round(float(prob[i]), 3)
                                  for i in range(len(C.CLASSES))},
            })

    return {
        "sample_rate": sample_rate,
        "n_samples": n,
        "signal": filtered.astype(np.float32).tolist(),
        "beats": beats,
        "summary": _summarise(beats),
    }


def _summarise(beats: list[dict]) -> dict:
    counts = {c: 0 for c in C.CLASSES}
    for b in beats:
        counts[b["label"]] += 1
    return {"n_beats": len(beats), "class_counts": counts}

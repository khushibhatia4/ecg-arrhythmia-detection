"""Download MIT-BIH, extract beats around R-peaks, and build patient-wise splits.

Pipeline:
1. `download()`        -> pull raw records from PhysioNet into data/mitdb
2. `build_dataset()`   -> for each record, band-pass filter the signal, then cut a
                          fixed window around every annotated R-peak, label it with
                          its AAMI class, and save one .npz per split.

The train/test split is *inter-patient* (see config.DS1_TRAIN / DS2_TEST): no
subject appears in both. This is deliberately harder than the common (and
misleading) random beat split, and it's the number worth reporting.
"""

from __future__ import annotations

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt
from tqdm import tqdm

from . import config as C


def download(records: list[int] | None = None) -> None:
    """Fetch raw MIT-BIH records from PhysioNet into config.RAW_DIR."""
    records = records or C.ALL_RECORDS
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(records)} records to {C.RAW_DIR} ...")
    wfdb.dl_database(
        "mitdb",
        dl_dir=str(C.RAW_DIR),
        records=[str(r) for r in records],
    )
    print("Download complete.")


def _bandpass(signal: np.ndarray, low: float = 0.5, high: float = 40.0) -> np.ndarray:
    """Zero-phase Butterworth band-pass to remove baseline wander (<0.5 Hz)
    and high-frequency noise (>40 Hz), the standard ECG cleanup band."""
    nyq = 0.5 * C.SAMPLE_RATE
    b, a = butter(3, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def _normalize(beat: np.ndarray) -> np.ndarray:
    """Per-beat z-score. Keeps morphology, removes amplitude offset/scale
    differences between leads and subjects."""
    std = beat.std()
    if std < 1e-6:
        return beat - beat.mean()
    return (beat - beat.mean()) / std


def _extract_record(record_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (beats, labels) for one record.

    beats:  (n_beats, WINDOW_SIZE) float32, from the first channel (MLII lead
            on most records) after band-pass filtering and per-beat z-scoring.
    labels: (n_beats,) int, AAMI class index; beats whose symbol has no AAMI
            mapping or that fall too close to the signal edge are dropped.
    """
    path = str(C.RAW_DIR / str(record_id))
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")

    signal = rec.p_signal[:, 0].astype(np.float64)
    signal = _bandpass(signal)

    beats, labels = [], []
    n = len(signal)
    for sample, symbol in zip(ann.sample, ann.symbol):
        aami = C.AAMI_GROUPS.get(symbol)
        if aami is None:  # non-beat annotation or unmapped symbol
            continue
        start = sample - C.WINDOW_BEFORE
        end = sample + C.WINDOW_AFTER
        if start < 0 or end > n:  # too close to an edge to form a full window
            continue
        beat = _normalize(signal[start:end])
        beats.append(beat.astype(np.float32))
        labels.append(C.CLASS_TO_IDX[aami])

    if not beats:
        return np.empty((0, C.WINDOW_SIZE), np.float32), np.empty((0,), np.int64)
    return np.stack(beats), np.asarray(labels, np.int64)


def _build_split(record_ids: list[int], name: str) -> None:
    all_beats, all_labels, all_records = [], [], []
    for rid in tqdm(record_ids, desc=f"Extracting {name}"):
        beats, labels = _extract_record(rid)
        all_beats.append(beats)
        all_labels.append(labels)
        all_records.append(np.full(len(labels), rid, dtype=np.int64))

    X = np.concatenate(all_beats)
    y = np.concatenate(all_labels)
    rec = np.concatenate(all_records)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = C.PROCESSED_DIR / f"{name}.npz"
    np.savez_compressed(out, X=X, y=y, record=rec)

    dist = {C.IDX_TO_CLASS[i]: int((y == i).sum()) for i in range(len(C.CLASSES))}
    print(f"  {name}: {len(y):,} beats  ->  {out.name}   class counts: {dist}")


def build_dataset() -> None:
    """Build train.npz and test.npz from the downloaded records."""
    _build_split(C.DS1_TRAIN, "train")
    _build_split(C.DS2_TEST, "test")


def load_split(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a processed split -> (X, y, record_ids)."""
    data = np.load(C.PROCESSED_DIR / f"{name}.npz")
    return data["X"], data["y"], data["record"]


if __name__ == "__main__":
    download()
    build_dataset()

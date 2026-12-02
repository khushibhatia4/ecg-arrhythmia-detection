"""Generate the golden fixture consumed by ecg-qrs's `golden_parity_test`.

Takes a short segment of a DS2 test record, extracts beats at the *annotated*
R-peak locations (not either pipeline's own detector -- this isolates
filter+normalize+model parity from R-peak-detection disagreement), classifies
them with the exported ONNX model, and writes:

  - record100_segment.csv   raw (unfiltered) signal segment, one column
  - record100_expected.json golden per-beat {sample, time_s, label,
                             confidence, probabilities}, `sample` is the
                             0-based index into record100_segment.csv

Copy both output files into ecg-qrs/tests/fixtures/ by hand after running.

Run:  uv run python scripts/export_fixture_for_ecgqrs.py
"""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
import wfdb

from ecg import config as C
from ecg.data import _bandpass, _normalize, download

RECORD_ID = 100  # a DS2 test record
SEGMENT_SECONDS = 60


def main() -> None:
    download([RECORD_ID])

    path = str(C.RAW_DIR / str(RECORD_ID))
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")

    full_signal = rec.p_signal[:, 0].astype(np.float64)
    n_seg = SEGMENT_SECONDS * C.SAMPLE_RATE
    segment = full_signal[:n_seg]
    filtered = _bandpass(segment)

    session = ort.InferenceSession(
        str(C.MODEL_DIR / "ecgnet.onnx"), providers=["CPUExecutionProvider"]
    )

    beats = []
    for sample, symbol in zip(ann.sample, ann.symbol):
        if sample >= n_seg:
            break
        aami = C.AAMI_GROUPS.get(symbol)
        if aami is None:
            continue
        start, end = sample - C.WINDOW_BEFORE, sample + C.WINDOW_AFTER
        if start < 0 or end > n_seg:
            continue

        window = _normalize(filtered[start:end]).astype(np.float32)
        logits = session.run(None, {"window": window[None, None, :]})[0][0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        idx = int(probs.argmax())

        beats.append({
            "sample": int(sample),
            "time_s": round(float(sample) / C.SAMPLE_RATE, 3),
            "true_label": aami,
            "label": C.CLASSES[idx],
            "confidence": round(float(probs[idx]), 6),
            "probabilities": {C.CLASSES[i]: round(float(probs[i]), 6)
                               for i in range(len(C.CLASSES))},
        })

    out_dir = C.ROOT / "scripts" / "_fixture_out"
    out_dir.mkdir(exist_ok=True)

    csv_path = out_dir / "record100_segment.csv"
    with open(csv_path, "w") as f:
        f.write("ecg\n")
        for v in segment:
            f.write(f"{v:.6f}\n")

    json_path = out_dir / "record100_expected.json"
    json_path.write_text(json.dumps({
        "record": RECORD_ID,
        "sample_rate": C.SAMPLE_RATE,
        "segment_seconds": SEGMENT_SECONDS,
        "window_before": C.WINDOW_BEFORE,
        "window_after": C.WINDOW_AFTER,
        "beats": beats,
    }, indent=2))

    print(f"Wrote {csv_path} and {json_path} ({len(beats)} beats).")
    print("Copy both into ecg-qrs/tests/fixtures/ (rename ecgnet.onnx copy too).")


if __name__ == "__main__":
    main()

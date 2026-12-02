from __future__ import annotations

import numpy as np
import streamlit as st
import wfdb

from ecg import config as C
from ecg.inference import classify_signal
from ecg.signal_io import parse_samples


def _load_record(record_id: int) -> tuple[np.ndarray, int]:
    record = wfdb.rdrecord(str(C.RAW_DIR / str(record_id)))
    return record.p_signal[:, 0].astype(np.float64), int(record.fs)


def main() -> None:
    st.set_page_config(page_title="ECG Arrhythmia Detection", page_icon="💓", layout="wide")
    st.title("ECG Arrhythmia Detection")
    st.write(
        "Explore beat-level predictions from a single-lead ECG. "
        "Use an included MIT-BIH demo record or upload CSV/TXT signal samples."
    )
    st.warning(
        "Educational demo only — not a medical device. Do not use these predictions "
        "for diagnosis or treatment decisions."
    )

    source = st.radio("Signal source", ("MIT-BIH demo record", "Upload CSV/TXT"), horizontal=True)
    if source == "MIT-BIH demo record":
        default_record = C.ALL_RECORDS.index(100)
        record_id = int(st.selectbox("Demo record", C.ALL_RECORDS, index=default_record))
        uploaded_file = None
        upload_sample_rate = C.SAMPLE_RATE
    else:
        uploaded_file = st.file_uploader("Choose a single-lead signal file", type=("csv", "txt"))
        upload_sample_rate = st.number_input(
            "Sample rate (Hz)", min_value=1, max_value=10000, value=C.SAMPLE_RATE, step=1
        )
        st.caption(
            "CSV/TXT should contain at least 360 numeric samples. For CSV headers, "
            "identify one ECG column (for example: sample_id,ecg)."
        )

    if not st.button("Analyze ECG", type="primary"):
        return

    try:
        if source == "MIT-BIH demo record":
            signal, sample_rate = _load_record(record_id)
        else:
            if uploaded_file is None:
                st.error("Choose a CSV or TXT file before analyzing.")
                st.stop()
            signal = parse_samples(uploaded_file.getvalue())
            sample_rate = int(upload_sample_rate)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    except FileNotFoundError as error:
        st.error(f"Required model or demo data file was not found: {error}")
        st.stop()

    with st.spinner("Classifying detected beats..."):
        result = classify_signal(signal, sample_rate)

    st.subheader("Beat summary")
    counts = result["summary"]["class_counts"]
    columns = st.columns(len(C.CLASSES))
    for column, class_id in zip(columns, C.CLASSES):
        column.metric(f"{class_id} · {C.CLASS_NAMES[class_id]}", counts[class_id])

    st.subheader("Filtered ECG waveform")
    filtered = np.asarray(result["signal"], dtype=np.float32)
    stride = max(1, len(filtered) // 5000)
    st.line_chart(
        {"Amplitude": filtered[::stride]},
        x_label="Sample",
        y_label="Amplitude",
    )

    beats = result["beats"]
    if beats:
        st.subheader("Beat predictions")
        st.dataframe(
            [
                {
                    "Time (s)": beat["time_s"],
                    "Class": beat["label"],
                    "Prediction": beat["label_name"],
                    "Confidence": beat["confidence"],
                }
                for beat in beats
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No beats were detected in this signal.")

    st.caption(
        f"Analyzed {result['n_samples']:,} samples at {sample_rate} Hz. "
        "The upload-path R-peak detector is heuristic and not clinical-grade."
    )


if __name__ == "__main__":
    main()

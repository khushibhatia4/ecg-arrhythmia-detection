"""Central configuration: paths, dataset constants, and the AAMI beat grouping.

The MIT-BIH Arrhythmia Database annotates every heartbeat with one of ~19 beat
symbols. The ANSI/AAMI EC57 standard groups these into five clinically
meaningful super-classes, which is what almost all published work reports on.
We follow that grouping so results are comparable to the literature.
"""

from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "mitdb"          # raw PhysioNet records land here
PROCESSED_DIR = DATA_DIR / "processed"  # extracted beat arrays (.npz)
MODEL_DIR = ROOT / "models"

# --- Signal parameters -----------------------------------------------------
# MIT-BIH is sampled at 360 Hz. We take a fixed window around each R-peak.
SAMPLE_RATE = 360
# 360 samples total (~1.0 s): enough to capture one full beat with margins.
WINDOW_BEFORE = 108   # samples before the R-peak (~0.3 s)
WINDOW_AFTER = 252    # samples after the R-peak (~0.7 s)
WINDOW_SIZE = WINDOW_BEFORE + WINDOW_AFTER

# --- AAMI class grouping ---------------------------------------------------
# Maps raw MIT-BIH beat symbols -> AAMI super-class.
# N: Normal / bundle branch blocks   S: Supraventricular ectopic
# V: Ventricular ectopic             F: Fusion                Q: Unknown/paced
AAMI_GROUPS: dict[str, str] = {
    # Normal
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # Supraventricular ectopic
    "A": "S", "a": "S", "J": "S", "S": "S",
    # Ventricular ectopic
    "V": "V", "E": "V",
    # Fusion
    "F": "F",
    # Unknown / paced
    "/": "Q", "f": "Q", "Q": "Q",
}

# Fixed label order used everywhere (model output indices map to this).
CLASSES = ["N", "S", "V", "F", "Q"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

CLASS_NAMES = {
    "N": "Normal",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
    "Q": "Unknown / paced",
}

# Beat symbols that are annotations but not actual heartbeats (skip them).
NON_BEAT_SYMBOLS = set("[!]x(pt~+su`'^|)/= \"@")

# --- Patient-wise split ----------------------------------------------------
# Standard "inter-patient" split from de Chazal et al. (2004). No patient
# appears in both sets, which is the whole point: it prevents the model from
# memorising a subject's morphology and inflating scores. The 4 paced records
# (102, 104, 107, 217) are excluded per the AAMI recommendation.
DS1_TRAIN = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119,
             122, 124, 201, 203, 205, 207, 208, 209, 215, 220,
             223, 230]
DS2_TEST = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202,
            210, 212, 213, 214, 219, 221, 222, 228, 231, 232,
            233, 234]

ALL_RECORDS = sorted(DS1_TRAIN + DS2_TEST)

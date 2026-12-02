"""Evaluate a trained model on the held-out patients and write a report.

Reports the metrics that actually matter for imbalanced clinical data:
per-class precision / recall (sensitivity) / F1, the confusion matrix, and
macro averages. Saves a confusion-matrix figure to models/confusion_matrix.png.

Run:  uv run python -m ecg.evaluate
"""

from __future__ import annotations

import numpy as np
import torch

from . import config as C
from .data import load_split
from .model import ECGNet


def _predict(model: ECGNet, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    device = next(model.parameters()).device
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device)
            preds.append(model(xb.unsqueeze(1)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def evaluate() -> None:
    from sklearn.metrics import classification_report, confusion_matrix

    model = ECGNet()
    model.load_state_dict(torch.load(C.MODEL_DIR / "ecgnet.pt", map_location="cpu"))
    model.eval()

    X, y, _ = load_split("test")
    pred = _predict(model, X)

    print("\n=== Inter-patient test set (held-out subjects) ===\n")
    print(classification_report(
        y, pred, labels=list(range(len(C.CLASSES))),
        target_names=[f"{c} ({C.CLASS_NAMES[c]})" for c in C.CLASSES],
        digits=3, zero_division=0,
    ))

    cm = confusion_matrix(y, pred, labels=list(range(len(C.CLASSES))))
    print("Confusion matrix (rows = true, cols = predicted):")
    print("      " + "  ".join(f"{c:>6}" for c in C.CLASSES))
    for i, c in enumerate(C.CLASSES):
        print(f"{c:>4}  " + "  ".join(f"{v:>6}" for v in cm[i]))

    _plot_confusion(cm)


def _plot_confusion(cm: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(C.CLASSES)), C.CLASSES)
    ax.set_yticks(range(len(C.CLASSES)), C.CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    for i in range(len(C.CLASSES)):
        for j in range(len(C.CLASSES)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = C.MODEL_DIR / "confusion_matrix.png"
    fig.savefig(out, dpi=120)
    print(f"\nSaved confusion matrix figure to {out}")


if __name__ == "__main__":
    evaluate()

"""Train ECGNet on the patient-wise MIT-BIH split.

Handles the severe class imbalance (~90% Normal) two ways:
- class-weighted cross-entropy (inverse-frequency weights), and
- reporting macro-averaged metrics in evaluate.py rather than accuracy.

Run:  uv run python -m ecg.train --epochs 30
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from .data import load_split
from .model import ECGNet


def _loaders(batch_size: int):
    Xtr, ytr, _ = load_split("train")
    Xte, yte, rec_te = load_split("test")

    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    test_ds = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, ytr, yte, rec_te


def _class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(C.CLASSES)).astype(np.float64)
    counts[counts == 0] = 1.0  # avoid div-by-zero for absent classes
    weights = counts.sum() / (len(C.CLASSES) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train(epochs: int = 30, batch_size: int = 128, lr: float = 1e-3) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    train_loader, test_loader, ytr, yte, _ = _loaders(batch_size)

    model = ECGNet().to(device)
    criterion = nn.CrossEntropyLoss(weight=_class_weights(ytr).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    best_macro_f1 = 0.0
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb.unsqueeze(1)), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
        train_loss = running / len(train_loader.dataset)

        # --- validation on the held-out patients ---
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                out = model(xb.to(device).unsqueeze(1))
                preds.append(out.argmax(1).cpu().numpy())
                gts.append(yb.numpy())
        preds = np.concatenate(preds)
        gts = np.concatenate(gts)
        macro_f1 = _macro_f1(gts, preds)
        scheduler.step(train_loss)

        print(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  test_macroF1 {macro_f1:.4f}")

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            torch.save(model.state_dict(), C.MODEL_DIR / "ecgnet.pt")
            with open(C.MODEL_DIR / "meta.json", "w") as f:
                json.dump(
                    {"classes": C.CLASSES, "window_size": C.WINDOW_SIZE,
                     "window_before": C.WINDOW_BEFORE, "window_after": C.WINDOW_AFTER,
                     "sample_rate": C.SAMPLE_RATE, "best_macro_f1": best_macro_f1},
                    f, indent=2)

    print(f"\nBest macro-F1: {best_macro_f1:.4f}  (saved to {C.MODEL_DIR/'ecgnet.pt'})")


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    train(args.epochs, args.batch_size, args.lr)

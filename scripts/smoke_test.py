"""End-to-end smoke test on 2 records (1 train, 1 test) to catch wiring bugs
before committing to the full download and training run."""

import numpy as np
import torch

from ecg import config as C
from ecg import data
from ecg.model import ECGNet

# Use a minimal patient-wise split: record 101 to train, 100 to test.
data.download([101, 100])

for rid, name in [(101, "train"), (100, "test")]:
    data._build_split([rid], name)

X, y, rec = data.load_split("train")
print(f"\nLoaded train: X={X.shape} y={y.shape} unique_labels={np.unique(y)}")
assert X.shape[1] == C.WINDOW_SIZE, "window size mismatch"
assert X.shape[0] == y.shape[0] == rec.shape[0], "length mismatch"

# One forward+backward pass to confirm the model runs on real beats.
model = ECGNet()
xb = torch.from_numpy(X[:64])
out = model(xb.unsqueeze(1))
print(f"Model output shape: {tuple(out.shape)} (expected (64, {len(C.CLASSES)}))")
assert out.shape == (64, len(C.CLASSES))

loss = torch.nn.functional.cross_entropy(out, torch.from_numpy(y[:64]))
loss.backward()
print(f"Loss computed and backprop ran: loss={loss.item():.4f}")
print("\nSMOKE TEST PASSED")

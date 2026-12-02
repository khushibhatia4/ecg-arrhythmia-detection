"""Export the trained ECGNet checkpoint to ONNX for the ecg-qrs C++ pipeline.

Requires the optional `export` dependency group: `uv sync --extra export`.

Run:  uv run python -m ecg.export_onnx
"""

from __future__ import annotations

import numpy as np
import torch

from . import config as C
from .data import load_split
from .model import ECGNet


def export_onnx(out_path=None) -> None:
    out_path = out_path or (C.MODEL_DIR / "ecgnet.onnx")

    model = ECGNet()
    model.load_state_dict(torch.load(C.MODEL_DIR / "ecgnet.pt", map_location="cpu"))
    model.eval()

    dummy = torch.zeros(1, 1, C.WINDOW_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["window"],
        output_names=["logits"],
        dynamic_axes={"window": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # legacy TorchScript-based exporter; dynamic_axes is its API
    )
    print(f"Exported {out_path}")

    _validate(model, out_path)


def _validate(model: ECGNet, onnx_path) -> None:
    """Run real test-set windows through both models and compare outputs."""
    import onnxruntime as ort

    X, _, _ = load_split("test")
    batch = X[:64].astype(np.float32)

    with torch.no_grad():
        torch_out = model(torch.from_numpy(batch).unsqueeze(1)).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"window": batch[:, None, :]})[0]

    max_diff = float(np.abs(torch_out - onnx_out).max())
    print(f"Max abs diff (PyTorch vs ONNX Runtime) on {len(batch)} real windows: {max_diff:.2e}")
    assert max_diff < 1e-4, f"ONNX export diverges from PyTorch: max_diff={max_diff}"
    print("ONNX export validated OK.")


if __name__ == "__main__":
    export_onnx()

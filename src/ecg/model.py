"""1D-CNN for beat-level arrhythmia classification.

A compact residual 1D convnet: three conv blocks with batch-norm and max-pooling
extract local morphology (QRS shape, P/T waves), then global average pooling +
a small head classify into the 5 AAMI classes. Small enough to train on CPU in
a few minutes on the MIT-BIH beat set, which keeps the project reproducible for
anyone cloning it without a GPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import config as C


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 7, pool: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ECGNet(nn.Module):
    def __init__(self, n_classes: int = len(C.CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, WINDOW_SIZE) -- callers add the channel dim, so this
        # stays a fixed-rank graph (ONNX export can't trace a shape branch).
        return self.head(self.features(x))

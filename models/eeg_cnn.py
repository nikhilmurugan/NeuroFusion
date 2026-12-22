"""
EEG 1D-CNN Architecture for NeuroFusion.
Specialized 1D Convolutional Neural Network for multi-channel temporal feature learning.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn


class EEG1DCNN(nn.Module):
    """
    1D Convolutional Neural Network for 4-Channel EEG Signal Classification.

    Architecture:
        - Block 1: Conv1D(4 -> 32, k=7) + BatchNorm + GELU + MaxPool(2) + Dropout(0.2)
        - Block 2: Conv1D(32 -> 64, k=5) + BatchNorm + GELU + MaxPool(2) + Dropout(0.2)
        - Block 3: Conv1D(64 -> 128, k=3) + BatchNorm + GELU + AdaptiveAvgPool1D(1)
        - Dense Head: Linear(128 -> 64) + GELU + Dropout(0.3) + Linear(64 -> num_classes)

    Input:
        Tensor of shape (batch_size, in_channels=4, seq_len=512)
    Output:
        Logits tensor of shape (batch_size, num_classes=3)
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 3,
        dropout_rate: float = 0.25,
    ):
        super(EEG1DCNN, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Block 1: Broad receptive field for dominant low/mid-frequency rhythms
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 512 -> 256
            nn.Dropout(p=dropout_rate * 0.8),
        )

        # Block 2: Intermediate receptive field for harmonic spike patterns
        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 256 -> 128
            nn.Dropout(p=dropout_rate * 0.8),
        )

        # Block 3: Deep spatial-temporal abstraction & sequence aggregation
        self.block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),  # 128 -> 1
        )

        # Dense projection head & classifier
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract bottleneck feature embedding prior to classification head."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        features = torch.flatten(x, 1)  # Shape: (batch_size, 128)
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing class logits."""
        features = self.extract_features(x)
        logits = self.fc(features)
        return logits

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = EEG1DCNN(in_channels=4, num_classes=3)
    dummy_input = torch.randn(16, 4, 512)
    output = model(dummy_input)
    features = model.extract_features(dummy_input)

    print("=" * 60)
    print("EEG 1D-CNN ARCHITECTURE TEST")
    print("=" * 60)
    print(f"Input Tensor Shape:   {dummy_input.shape}")
    print(f"Feature Vector Shape: {features.shape}")
    print(f"Output Logits Shape:  {output.shape}")
    print(f"Trainable Parameters: {model.count_parameters():,}")
    print("=" * 60)

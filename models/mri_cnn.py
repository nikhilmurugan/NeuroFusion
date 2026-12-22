"""
Brain MRI 2D-CNN Architecture for NeuroFusion.
Specialized 4-stage convolutional neural network for synthetic 128x128 grayscale MRI classification.
Includes hook support and activation access for Grad-CAM model interpretability.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class MRICNN(nn.Module):
    """
    Custom 2D Convolutional Neural Network for Brain MRI-like Image Classification.

    Architecture:
        - Block 1: Conv2D(1 -> 32, 3x3) + BatchNorm2D + GELU + MaxPool2D(2)
        - Block 2: Conv2D(32 -> 64, 3x3) + BatchNorm2D + GELU + MaxPool2D(2) + Dropout2D(0.2)
        - Block 3: Conv2D(64 -> 128, 3x3) + BatchNorm2D + GELU + MaxPool2D(2) + Dropout2D(0.2)
        - Block 4: Conv2D(128 -> 256, 3x3) + BatchNorm2D + GELU + AdaptiveAvgPool2D(1x1)
        - Classifier Head: Linear(256 -> 128) + GELU + Dropout(0.3) + Linear(128 -> num_classes=4)

    Input:
        Tensor of shape (batch_size, in_channels=1, height=128, width=128)
    Output:
        Logits tensor of shape (batch_size, num_classes=4)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        dropout_rate: float = 0.25,
    ):
        super(MRICNN, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        # Block 1: Low-level edge & contour extraction (128x128 -> 64x64)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.GELU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: Structural texture and ventricular perimeter extraction (64x64 -> 32x32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.act2 = nn.GELU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop2 = nn.Dropout2d(p=dropout_rate * 0.8)

        # Block 3: Intermediate lesion shape abstraction (32x32 -> 16x16)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.act3 = nn.GELU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop3 = nn.Dropout2d(p=dropout_rate * 0.8)

        # Block 4: High-level semantic localized lesion features (16x16 -> 16x16 -> 1x1)
        # Note: This is the target convolutional layer for Grad-CAM interpretability
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.act4 = nn.GELU()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier Projection Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 1.2),
            nn.Linear(128, num_classes),
        )

        # Gradient holder for Grad-CAM
        self.gradients = None
        self._initialize_weights()

    def _initialize_weights(self):
        """Apply Kaiming normal weight initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass up to the final convolutional feature maps (before global average pooling).
        Used directly by Grad-CAM and multimodal feature extraction.
        Shape: (batch_size, 256, 16, 16)
        """
        x = self.pool1(self.act1(self.bn1(self.conv1(x))))
        x = self.drop2(self.pool2(self.act2(self.bn2(self.conv2(x)))))
        x = self.drop3(self.pool3(self.act3(self.bn3(self.conv3(x)))))
        x = self.act4(self.bn4(self.conv4(x)))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard full forward pass returning class logits."""
        # Feature extraction through conv blocks
        features = self.extract_features(x)
        # Global pooling and classification
        pooled = self.global_pool(features)
        logits = self.classifier(pooled)
        return logits


if __name__ == "__main__":
    model = MRICNN(in_channels=1, num_classes=4, dropout_rate=0.25)
    dummy_input = torch.randn(8, 1, 128, 128)
    logits = model(dummy_input)
    features = model.extract_features(dummy_input)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 65)
    print("NEUROFUSION BRAIN MRI 2D-CNN ARCHITECTURE")
    print("=" * 65)
    print(model)
    print("=" * 65)
    print(f"Total Parameters:     {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Input Shape:          {list(dummy_input.shape)}")
    print(f"Feature Maps Shape:   {list(features.shape)}")
    print(f"Output Logits Shape:  {list(logits.shape)} (Expected: [8, 4])")
    print("=" * 65)

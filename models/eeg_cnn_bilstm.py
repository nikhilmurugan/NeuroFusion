"""
EEG CNN-BiLSTM Hybrid Architecture for NeuroFusion.
Combines 1D temporal convolution blocks for localized waveform extraction
with Bidirectional LSTM layers for long-range sequential dependency tracking.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn


class EEGCNNBiLSTM(nn.Module):
    """
    Hybrid 1D-CNN + Bidirectional LSTM Network for 4-Channel EEG Classification.

    Architecture:
        1. Temporal Conv Block 1: Conv1D(4 -> 32, k=7) + BN + GELU + MaxPool(4) -> (B, 32, 128)
        2. Temporal Conv Block 2: Conv1D(32 -> 64, k=5) + BN + GELU + MaxPool(4) -> (B, 64, 32)
        3. Sequence Reshape: Transpose to (B, Seq_len=32, Features=64)
        4. Bidirectional LSTM: 2 layers, hidden_size=64 (Total output features: 128), batch_first=True
        5. Temporal Attention / Global Average Pooling -> (B, 128)
        6. Classification Head: Linear(128 -> 64) + GELU + Dropout(0.3) + Linear(64 -> 3)

    Input:
        Tensor of shape (batch_size, in_channels=4, seq_len=512)
    Output:
        Logits tensor of shape (batch_size, num_classes=3)
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 3,
        cnn_channels: Tuple[int, int] = (32, 64),
        lstm_hidden_size: int = 64,
        lstm_num_layers: int = 2,
        dropout_rate: float = 0.25,
    ):
        super(EEGCNNBiLSTM, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers

        # 1. 1D Convolutional feature extractors (Temporal Downsampling)
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels, cnn_channels[0], kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(cnn_channels[0]),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),  # 512 -> 128
            nn.Dropout(p=dropout_rate * 0.7),
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(cnn_channels[0], cnn_channels[1], kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(cnn_channels[1]),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),  # 128 -> 32
            nn.Dropout(p=dropout_rate * 0.7),
        )

        # 2. Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=cnn_channels[1],
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0.0,
        )

        # 3. Temporal Context Attention Pooling (Linear scoring over time steps)
        lstm_out_dim = lstm_hidden_size * 2  # 128 features (forward + backward)
        self.attention_scorer = nn.Sequential(
            nn.Linear(lstm_out_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # 4. Dense Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract high-level multimodal representation embedding before classifier.
        Input: (B, 4, 512) -> Output: (B, 128)
        """
        # Step 1: 1D CNN extraction
        c1 = self.conv_block1(x)               # (B, 32, 128)
        c2 = self.conv_block2(c1)              # (B, 64, 32)

        # Step 2: Transform to sequence format (batch, seq_len, features)
        seq = c2.transpose(1, 2)               # (B, 32, 64)

        # Step 3: BiLSTM recurrence
        lstm_out, _ = self.lstm(seq)           # (B, 32, 128)

        # Step 4: Attention-weighted temporal pooling
        attn_weights = torch.softmax(self.attention_scorer(lstm_out), dim=1)  # (B, 32, 1)
        context_vector = torch.sum(lstm_out * attn_weights, dim=1)           # (B, 128)

        return context_vector

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing class logits."""
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = EEGCNNBiLSTM(in_channels=4, num_classes=3)
    dummy_input = torch.randn(16, 4, 512)
    output = model(dummy_input)
    features = model.extract_features(dummy_input)

    print("=" * 60)
    print("EEG CNN-BiLSTM ARCHITECTURE TEST")
    print("=" * 60)
    print(f"Input Tensor Shape:   {dummy_input.shape}")
    print(f"Feature Vector Shape: {features.shape}")
    print(f"Output Logits Shape:  {output.shape}")
    print(f"Trainable Parameters: {model.count_parameters():,}")
    print("=" * 60)

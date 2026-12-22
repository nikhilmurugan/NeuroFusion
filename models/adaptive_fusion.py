"""
Adaptive Multimodal Feature Fusion Architectures for NeuroFusion (Milestone 04).
Implements:
1. EEGFeatureEncoder: Temporal Conv1D + BiLSTM + Attention Context Pooling -> (B, 128)
2. MRIFeatureEncoder: 4-stage Conv2D Vision Backbone + AdaptiveAvgPool + Linear -> (B, 128)
3. CrossModalInteractionBlock: Bidirectional Multi-Head Co-Attention & Residual FFN -> (B, 128)
4. AdaptiveGatingNetwork: Modality-Specific Softmax Gating Weights w_eeg, w_mri -> (B, 2)
5. Model E: Full NeuroFusion Adaptive Gated Fusion with Cross-Modal Interaction
6. Baseline Models A (EEG-only), B (MRI-only), C (Early Concatenation), D (Adaptive Gating without Cross-Interaction)
"""

from pathlib import Path
import sys
from typing import Dict, Optional, Tuple, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import Config


# ==============================================================================
# 1. EEG FEATURE ENCODER
# ==============================================================================
class EEGFeatureEncoder(nn.Module):
    """
    Temporal EEG Feature Encoder based on the verified EEG CNN-BiLSTM backbone.
    Extracts a fixed 128-dimensional temporal context representation.

    Input:
        (batch_size, 4, 512)
    Output:
        (batch_size, 128)
    """

    def __init__(
        self,
        in_channels: int = Config.EEG_NUM_CHANNELS,
        cnn_channels: Tuple[int, int] = (32, 64),
        lstm_hidden_size: int = 64,
        lstm_num_layers: int = 2,
        dropout_rate: float = 0.20,
    ):
        super(EEGFeatureEncoder, self).__init__()
        self.in_channels = in_channels
        self.lstm_hidden_size = lstm_hidden_size
        self.output_dim = lstm_hidden_size * 2  # 128

        # Conv Block 1: (B, 4, 512) -> (B, 32, 128)
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels, cnn_channels[0], kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(cnn_channels[0]),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Dropout(p=dropout_rate * 0.7),
        )

        # Conv Block 2: (B, 32, 128) -> (B, 64, 32)
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(cnn_channels[0], cnn_channels[1], kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(cnn_channels[1]),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=4),
            nn.Dropout(p=dropout_rate * 0.7),
        )

        # BiLSTM: (B, 32, 64) -> (B, 32, 128)
        self.lstm = nn.LSTM(
            input_size=cnn_channels[1],
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_num_layers > 1 else 0.0,
        )

        # Parametric Temporal Attention Pooling
        self.attention_scorer = nn.Sequential(
            nn.Linear(self.output_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        self.layer_norm = nn.LayerNorm(self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: Temporal downsampling
        c1 = self.conv_block1(x)               # (B, 32, 128)
        c2 = self.conv_block2(c1)              # (B, 64, 32)

        # Step 2: Transpose to sequence format (B, Seq=32, Feat=64)
        seq = c2.transpose(1, 2)

        # Step 3: BiLSTM recurrence -> (B, 32, 128)
        lstm_out, _ = self.lstm(seq)

        # Step 4: Attention context pooling -> (B, 128)
        attn_weights = torch.softmax(self.attention_scorer(lstm_out), dim=1)  # (B, 32, 1)
        context = torch.sum(lstm_out * attn_weights, dim=1)                   # (B, 128)

        # Step 5: Normalization
        embedding = self.layer_norm(context)                                 # (B, 128)
        return embedding

    def load_pretrained_weights(self, checkpoint_path: Union[str, Path]):
        """Transfer matching backbone weights from unimodal best_eeg_cnn_bilstm.pt."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

        # Filter keys matching encoder
        encoder_dict = self.state_dict()
        matched_dict = {
            k: v for k, v in state_dict.items()
            if k in encoder_dict and encoder_dict[k].shape == v.shape
        }
        encoder_dict.update(matched_dict)
        self.load_state_dict(encoder_dict)
        print(f"  [INFO] EEGFeatureEncoder loaded {len(matched_dict)} layers from {Path(checkpoint_path).name}")


# ==============================================================================
# 2. BRAIN MRI FEATURE ENCODER
# ==============================================================================
class MRIFeatureEncoder(nn.Module):
    """
    Spatial Brain MRI Feature Encoder based on the verified 2D-CNN vision backbone.
    Extracts a fixed 128-dimensional spatial morphometric representation.

    Input:
        (batch_size, 1, 128, 128)
    Output:
        (batch_size, 128)
    """

    def __init__(
        self,
        in_channels: int = Config.MRI_CHANNELS,
        output_dim: int = Config.FUSION_EMBEDDING_DIM,
        dropout_rate: float = 0.20,
    ):
        super(MRIFeatureEncoder, self).__init__()
        self.in_channels = in_channels
        self.output_dim = output_dim

        # Block 1: Low-level contours (128 -> 64)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.GELU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: Structural textures (64 -> 32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.act2 = nn.GELU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop2 = nn.Dropout2d(p=dropout_rate * 0.7)

        # Block 3: Intermediate lesion features (32 -> 16)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.act3 = nn.GELU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop3 = nn.Dropout2d(p=dropout_rate * 0.7)

        # Block 4: High-level semantic features (16 -> 16)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.act4 = nn.GELU()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # (B, 256, 1, 1)

        # Projection to 128-d embedding
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 4-stage convolutional hierarchy
        x = self.pool1(self.act1(self.bn1(self.conv1(x))))
        x = self.drop2(self.pool2(self.act2(self.bn2(self.conv2(x)))))
        x = self.drop3(self.pool3(self.act3(self.bn3(self.conv3(x)))))
        x = self.act4(self.bn4(self.conv4(x)))

        # Adaptive average pooling & projection to 128-d
        pooled = self.global_pool(x)
        embedding = self.projection(pooled)  # (B, 128)
        return embedding

    def load_pretrained_weights(self, checkpoint_path: Union[str, Path]):
        """Transfer matching backbone weights from unimodal best_mri_cnn.pt."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

        encoder_dict = self.state_dict()
        matched_dict = {}

        # Transfer conv1..conv4, bn1..bn4
        for k, v in state_dict.items():
            if k in encoder_dict and encoder_dict[k].shape == v.shape:
                matched_dict[k] = v
            # Map unimodal classifier[1] (Linear 256->128) to projection.1
            if k == "classifier.1.weight" and "projection.1.weight" in encoder_dict:
                matched_dict["projection.1.weight"] = v
            if k == "classifier.1.bias" and "projection.1.bias" in encoder_dict:
                matched_dict["projection.1.bias"] = v

        encoder_dict.update(matched_dict)
        self.load_state_dict(encoder_dict)
        print(f"  [INFO] MRIFeatureEncoder loaded {len(matched_dict)} layers from {Path(checkpoint_path).name}")


# ==============================================================================
# 3. CROSS-MODAL FEATURE INTERACTION BLOCK
# ==============================================================================
class CrossModalInteractionBlock(nn.Module):
    """
    Bidirectional Cross-Attention and Interactive Fusion Block.
    Computes cross-modal contextual representations where EEG attends to MRI spatial cues,
    and MRI attends to EEG temporal cues.

    Input:
        z_eeg: (B, 128), z_mri: (B, 128)
    Output:
        z_eeg_inter: (B, 128), z_mri_inter: (B, 128)
    """

    def __init__(self, d_model: int = 128, num_heads: int = 4, dropout: float = 0.15):
        super(CrossModalInteractionBlock, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        # Multihead Cross Attention: EEG queries MRI
        self.cross_attn_eeg = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.ln_eeg1 = nn.LayerNorm(d_model)
        self.ffn_eeg = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln_eeg2 = nn.LayerNorm(d_model)

        # Multihead Cross Attention: MRI queries EEG
        self.cross_attn_mri = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.ln_mri1 = nn.LayerNorm(d_model)
        self.ffn_mri = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln_mri2 = nn.LayerNorm(d_model)

    def forward(
        self, z_eeg: torch.Tensor, z_mri: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Expand dims for MultiheadAttention sequence dimension: (B, 1, 128)
        eeg_seq = z_eeg.unsqueeze(1)
        mri_seq = z_mri.unsqueeze(1)

        # 1. EEG attends to MRI (Query=EEG, Key=MRI, Value=MRI)
        attn_out_eeg, _ = self.cross_attn_eeg(query=eeg_seq, key=mri_seq, value=mri_seq)
        eeg_res1 = self.ln_eeg1(eeg_seq + attn_out_eeg)
        eeg_inter = self.ln_eeg2(eeg_res1 + self.ffn_eeg(eeg_res1)).squeeze(1)  # (B, 128)

        # 2. MRI attends to EEG (Query=MRI, Key=EEG, Value=EEG)
        attn_out_mri, _ = self.cross_attn_mri(query=mri_seq, key=eeg_seq, value=eeg_seq)
        mri_res1 = self.ln_mri1(mri_seq + attn_out_mri)
        mri_inter = self.ln_mri2(mri_res1 + self.ffn_mri(mri_res1)).squeeze(1)  # (B, 128)

        return eeg_inter, mri_inter


# ==============================================================================
# 4. ADAPTIVE GATING NETWORK
# ==============================================================================
class AdaptiveGatingNetwork(nn.Module):
    """
    Dynamic Modality Gating Network.
    Calculates sample-wise softmax attention weights [w_eeg, w_mri] conditioned on
    the joint multimodal state, ensuring adaptive evidence weighting.

    Mathematical Formulation:
        w = Softmax(Linear(GELU(Linear([z_eeg, z_mri]))))
        w_eeg, w_mri >= 0,  w_eeg + w_mri = 1.0

    Input:
        z_eeg: (B, 128), z_mri: (B, 128)
    Output:
        modality_weights: (B, 2)
    """

    def __init__(self, d_in: int = 128, hidden_dim: int = 64, dropout: float = 0.15):
        super(AdaptiveGatingNetwork, self).__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_in * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, z_eeg: torch.Tensor, z_mri: torch.Tensor) -> torch.Tensor:
        joint = torch.cat([z_eeg, z_mri], dim=1)  # (B, 256)
        logits = self.gate_mlp(joint)              # (B, 2)
        weights = F.softmax(logits, dim=1)         # (B, 2)
        return weights


# ==============================================================================
# 5. MODEL E: NEUROFUSION FULL ADAPTIVE GATED FUSION (PROPOSED)
# ==============================================================================
class NeuroFusionAdaptiveCrossFusion(nn.Module):
    """
    Proposed Full Architecture: Adaptive Multimodal Gated Feature Fusion
    with Bidirectional Cross-Modal Co-Attention.

    Pipeline:
        1. EEG Encoder: (B, 4, 512) -> z_eeg (B, 128)
        2. MRI Encoder: (B, 1, 128, 128) -> z_mri (B, 128)
        3. Cross-Modal Interaction: Bidirectional Co-Attention -> z_eeg_inter, z_mri_inter (B, 128)
        4. Adaptive Gating: w = Softmax(MLP([z_eeg_inter, z_mri_inter])) -> (B, 2)
        5. Gated Weighted Projection: z_fused = [w_eeg * z_eeg_inter || w_mri * z_mri_inter] -> (B, 256)
        6. Classification Head: Linear(256 -> 128) -> Linear(128 -> 3)
    """

    def __init__(
        self,
        num_classes: int = Config.PAIRED_NUM_CLASSES,
        embedding_dim: int = Config.FUSION_EMBEDDING_DIM,
        dropout_rate: float = 0.25,
    ):
        super(NeuroFusionAdaptiveCrossFusion, self).__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        # Modality Encoders
        self.eeg_encoder = EEGFeatureEncoder()
        self.mri_encoder = MRIFeatureEncoder(output_dim=embedding_dim)

        # Cross-Modal Interaction
        self.cross_interaction = CrossModalInteractionBlock(d_model=embedding_dim, num_heads=4)

        # Adaptive Gating
        self.gating_network = AdaptiveGatingNetwork(d_in=embedding_dim, hidden_dim=64)

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, eeg_x: torch.Tensor, mri_x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Unimodal feature extraction
        z_eeg = self.eeg_encoder(eeg_x)  # (B, 128)
        z_mri = self.mri_encoder(mri_x)  # (B, 128)

        # 2. Cross-modal co-attention interaction
        z_eeg_inter, z_mri_inter = self.cross_interaction(z_eeg, z_mri)  # (B, 128), (B, 128)

        # 3. Dynamic modality gating weights
        weights = self.gating_network(z_eeg_inter, z_mri_inter)  # (B, 2)
        w_eeg = weights[:, 0:1]  # (B, 1)
        w_mri = weights[:, 1:2]  # (B, 1)

        # 4. Adaptive gated combination
        z_fused = torch.cat([w_eeg * z_eeg_inter, w_mri * z_mri_inter], dim=1)  # (B, 256)

        # 5. Classification
        logits = self.classifier(z_fused)  # (B, 3)

        return logits, weights

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==============================================================================
# 6. ABLATION BASELINE MODELS A, B, C, D
# ==============================================================================

# Model A: EEG-Only Classifier
class EEGOnlyClassifier(nn.Module):
    """Unimodal EEG baseline (ignores MRI input)."""

    def __init__(self, num_classes: int = Config.PAIRED_NUM_CLASSES):
        super(EEGOnlyClassifier, self).__init__()
        self.encoder = EEGFeatureEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, eeg_x: torch.Tensor, mri_x: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z_eeg = self.encoder(eeg_x)
        logits = self.classifier(z_eeg)
        return logits, None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Model B: MRI-Only Classifier
class MRIOnlyClassifier(nn.Module):
    """Unimodal Brain MRI baseline (ignores EEG input)."""

    def __init__(self, num_classes: int = Config.PAIRED_NUM_CLASSES):
        super(MRIOnlyClassifier, self).__init__()
        self.encoder = MRIFeatureEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, eeg_x: Optional[torch.Tensor], mri_x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z_mri = self.encoder(mri_x)
        logits = self.classifier(z_mri)
        return logits, None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Model C: Early Concatenation Baseline (No gating, no cross-attention)
class ConcatFusionClassifier(nn.Module):
    """Static 50/50 early concatenation baseline without adaptive gating or cross-interaction."""

    def __init__(self, num_classes: int = Config.PAIRED_NUM_CLASSES):
        super(ConcatFusionClassifier, self).__init__()
        self.eeg_encoder = EEGFeatureEncoder()
        self.mri_encoder = MRIFeatureEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, eeg_x: torch.Tensor, mri_x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z_eeg = self.eeg_encoder(eeg_x)
        z_mri = self.mri_encoder(mri_x)
        z_concat = torch.cat([z_eeg, z_mri], dim=1)  # (B, 256)
        logits = self.classifier(z_concat)
        return logits, None

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Model D: Adaptive Gated Fusion WITHOUT Cross-Modal Interaction
class AdaptiveGatedFusion(nn.Module):
    """Adaptive gating mechanism without bidirectional co-attention cross-interaction."""

    def __init__(self, num_classes: int = Config.PAIRED_NUM_CLASSES):
        super(AdaptiveGatedFusion, self).__init__()
        self.eeg_encoder = EEGFeatureEncoder()
        self.mri_encoder = MRIFeatureEncoder()
        self.gating_network = AdaptiveGatingNetwork(d_in=128, hidden_dim=64)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, eeg_x: torch.Tensor, mri_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_eeg = self.eeg_encoder(eeg_x)
        z_mri = self.mri_encoder(mri_x)

        weights = self.gating_network(z_eeg, z_mri)  # (B, 2)
        w_eeg = weights[:, 0:1]
        w_mri = weights[:, 1:2]

        z_fused = torch.cat([w_eeg * z_eeg, w_mri * z_mri], dim=1)  # (B, 256)
        logits = self.classifier(z_fused)
        return logits, weights

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==============================================================================
# MODEL FACTORY
# ==============================================================================
def create_fusion_model(model_key: str, pretrained: bool = False) -> nn.Module:
    """
    Factory function instantiating one of the 5 ablation models with optional weight transfer.

    Keys:
        'eeg_only': Model A
        'mri_only': Model B
        'concat': Model C
        'adaptive_gated': Model D
        'adaptive_cross': Model E (Full NeuroFusion model)
    """
    if model_key == "eeg_only":
        model = EEGOnlyClassifier()
    elif model_key == "mri_only":
        model = MRIOnlyClassifier()
    elif model_key == "concat":
        model = ConcatFusionClassifier()
    elif model_key == "adaptive_gated":
        model = AdaptiveGatedFusion()
    elif model_key == "adaptive_cross":
        model = NeuroFusionAdaptiveCrossFusion()
    else:
        raise ValueError(f"Unknown fusion model key: {model_key}")

    if pretrained:
        eeg_ckpt = Config.CHECKPOINTS_DIR / "best_eeg_cnn_bilstm.pt"
        mri_ckpt = Config.CHECKPOINTS_DIR / "best_mri_cnn.pt"

        if hasattr(model, "eeg_encoder") and eeg_ckpt.exists():
            model.eeg_encoder.load_pretrained_weights(eeg_ckpt)
        elif hasattr(model, "encoder") and isinstance(model, EEGOnlyClassifier) and eeg_ckpt.exists():
            model.encoder.load_pretrained_weights(eeg_ckpt)

        if hasattr(model, "mri_encoder") and mri_ckpt.exists():
            model.mri_encoder.load_pretrained_weights(mri_ckpt)
        elif hasattr(model, "encoder") and isinstance(model, MRIOnlyClassifier) and mri_ckpt.exists():
            model.encoder.load_pretrained_weights(mri_ckpt)

    return model


if __name__ == "__main__":
    print("=" * 70)
    print("NEUROFUSION ADAPTIVE MULTIMODAL ARCHITECTURAL VERIFICATION")
    print("=" * 70)

    b_eeg = torch.randn(4, 4, 512)
    b_mri = torch.randn(4, 1, 128, 128)

    models_suite = [
        ("Model A: EEG-Only Classifier", "eeg_only"),
        ("Model B: MRI-Only Classifier", "mri_only"),
        ("Model C: Early Concatenation Baseline", "concat"),
        ("Model D: Adaptive Gated Fusion (No Cross)", "adaptive_gated"),
        ("Model E: Full Adaptive Cross-Modal Fusion", "adaptive_cross"),
    ]

    for label, key in models_suite:
        m = create_fusion_model(key, pretrained=False)
        params = m.count_parameters()
        if key in ["eeg_only", "mri_only", "concat"]:
            out, w = m(b_eeg, b_mri)
            w_str = "None (Static)"
        else:
            out, w = m(b_eeg, b_mri)
            w_str = f"w_eeg={w[0, 0].item():.3f}, w_mri={w[0, 1].item():.3f}"

        # Test backpropagation
        loss = out.sum()
        loss.backward()

        print(f"{label:42s} | Params: {params:8,d} | Out: {list(out.shape)} | Weights: {w_str}")

    print("=" * 70)
    print("All 5 fusion architectures passed tensor dimension and backprop verification.")
    print("=" * 70)

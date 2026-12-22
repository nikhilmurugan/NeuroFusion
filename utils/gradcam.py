"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for NeuroFusion Brain MRI.
Provides visual model interpretability by highlighting image regions that most strongly
influence the 2D-CNN classification decisions.

Scientific Note:
Grad-CAM heatmaps reflect algorithmic feature saliency on synthetic illustration patterns.
They do not delineate real biological tumors or clinically validated pathology.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import Config


class GradCAM:
    """
    Grad-CAM implementation for PyTorch 2D CNN models.

    Args:
        model: Trained PyTorch nn.Module.
        target_layer: The convolutional layer to inspect (defaults to model.conv4).
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else getattr(model, "conv4", None)

        if self.target_layer is None:
            raise ValueError("Target layer for Grad-CAM could not be resolved from model.")

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        # Register forward and backward hooks
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Compute Grad-CAM heatmap for a single input tensor.

        Args:
            input_tensor: Tensor of shape (1, 1, H, W)
            target_class: Optional target class index. If None, uses model argmax.

        Returns:
            heatmap: 2D numpy array of shape (H, W) in [0.0, 1.0]
            pred_class: Predicted class index
            confidence: Softmax probability of target class
        """
        self.model.eval()
        self.model.zero_grad()

        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        # Forward pass
        logits = self.model(input_tensor)
        probabilities = F.softmax(logits, dim=1)

        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        confidence = float(probabilities[0, target_class].item())

        # Backward pass on target class score
        score = logits[0, target_class]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations were not captured by hooks.")

        # Global average pooling of gradients: weights alpha_k
        # Gradients: (1, channels, H_f, W_f)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of forward activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # (1, 1, H_f, W_f)

        # Apply ReLU: only positive contributions towards class
        cam = F.relu(cam)

        # Resize CAM to match original image dimensions (128, 128)
        _, _, h, w = input_tensor.shape
        cam_resized = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)

        cam_np = cam_resized.squeeze().cpu().numpy()

        # Min-max normalize to [0, 1]
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            heatmap = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            heatmap = np.zeros_like(cam_np)

        return heatmap, target_class, confidence


def overlay_gradcam(
    original_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap onto a grayscale base image.

    Args:
        original_img: 2D numpy array (128x128) in [0, 255] or [0, 1]
        heatmap: 2D numpy array (128x128) in [0, 1]
        alpha: Blending weight for heatmap overlay
        colormap_name: Matplotlib colormap name

    Returns:
        RGB blended image array in [0, 255] uint8
    """
    # Normalize original image to [0, 1]
    if original_img.max() > 1.0:
        base = original_img.astype(np.float32) / 255.0
    else:
        base = original_img.astype(np.float32)

    # Convert base grayscale to RGB
    base_rgb = np.stack([base, base, base], axis=-1)

    # Apply colormap to heatmap
    cmap = plt.get_cmap(colormap_name)
    heatmap_colored = cmap(heatmap)[:, :, :3]  # Drop alpha channel

    # Blend
    blended = (1.0 - alpha) * base_rgb + alpha * heatmap_colored
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

    return blended


def generate_gradcam_gallery(
    model: nn.Module,
    test_dataset: Any,
    class_names: Dict[int, str],
    device: torch.device,
    save_path: Optional[Path] = None,
    samples_per_class: int = 1,
) -> None:
    """
    Generate an explainability gallery showcasing Grad-CAM saliency maps
    for holdout test samples across all classes.
    """
    gradcam = GradCAM(model)

    # Select representative samples per class
    class_samples = {c: [] for c in range(len(class_names))}
    for idx in range(len(test_dataset)):
        tensor, label = test_dataset[idx]
        lbl_id = int(label.item())
        if len(class_samples[lbl_id]) < samples_per_class:
            img_name = test_dataset.image_names[idx]
            class_samples[lbl_id].append((tensor, lbl_id, img_name))
        if all(len(v) >= samples_per_class for v in class_samples.values()):
            break

    total_rows = len(class_names) * samples_per_class
    fig, axes = plt.subplots(total_rows, 3, figsize=(10, 3.2 * total_rows), dpi=150)
    if total_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    row = 0
    for c_id in sorted(class_names.keys()):
        for tensor, true_label, img_name in class_samples[c_id]:
            # Load raw un-normalized image for visualization
            raw_path = Config.MRI_IMAGES_DIR / img_name
            with Image.open(raw_path) as raw_img:
                raw_arr = np.array(raw_img.convert("L"))

            # Generate heatmap
            input_t = tensor.unsqueeze(0).to(device)
            heatmap, pred_class, conf = gradcam.generate_heatmap(input_t)
            overlay = overlay_gradcam(raw_arr, heatmap, alpha=0.45)

            true_name = class_names[true_label]
            pred_name = class_names[pred_class]
            is_correct = (true_label == pred_class)
            status_str = "Correct" if is_correct else "Mismatch"

            # Col 1: Original Image
            axes[row, 0].imshow(raw_arr, cmap="gray")
            axes[row, 0].set_title(f"Original Synthetic Image\nTrue: {true_name}", fontsize=10, fontweight="bold")
            axes[row, 0].axis("off")

            # Col 2: Heatmap
            im2 = axes[row, 1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
            axes[row, 1].set_title(f"Grad-CAM Heatmap\nLayer: conv4 (16×16)", fontsize=10, fontweight="bold")
            axes[row, 1].axis("off")

            # Col 3: Overlay
            axes[row, 2].imshow(overlay)
            axes[row, 2].set_title(f"Saliency Overlay ({status_str})\nPred: {pred_name} ({conf * 100:.1f}%)", 
                                   fontsize=10, fontweight="bold", color="#166534" if is_correct else "#b91c1c")
            axes[row, 2].axis("off")

            row += 1

    plt.suptitle("NeuroFusion Milestone 03: Brain MRI Grad-CAM Model Interpretability\n(Visualizing Convolutional Feature Saliency on Synthetic Illustrations)",
                 fontsize=12, fontweight="bold", y=1.005)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved Grad-CAM gallery to: {save_path}")

    plt.close()

"""
Brain MRI Deep Learning Training Pipeline for NeuroFusion.
Trains the custom MRICNN architecture using leak-free stratified partitions,
AdamW optimization, ReduceLROnPlateau scheduling, and early stopping checkpointing.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.config import Config
from datasets.mri_dataset import get_mri_dataloaders
from models.mri_cnn import MRICNN


def set_seed(seed: int = Config.SEED):
    """Set random seeds across libraries for strict reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train model for one epoch over the training partition."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(y)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += len(y)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on the validation partition without computing gradients."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        running_loss += loss.item() * len(y)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += len(y)

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def plot_mri_learning_curves(
    history: Dict[str, List[float]],
    best_epoch: int,
    save_path: Path,
):
    """Plot and save dual-axis loss and accuracy learning trajectories."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=Config.FIGURE_DPI)

    # Subplot 1: Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#0284c7", lw=2.2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#ef4444", lw=2.2, linestyle="--")
    axes[0].scatter([best_epoch], [history["val_loss"][best_epoch - 1]], color="#10b981", s=90, zorder=5, label=f"Best Checkpoint (Ep {best_epoch})")
    axes[0].set_title("Training & Validation Loss — MRICNN", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Subplot 2: Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", color="#0284c7", lw=2.2)
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", color="#10b981", lw=2.2, linestyle="--")
    axes[1].scatter([best_epoch], [history["val_acc"][best_epoch - 1]], color="#10b981", s=90, zorder=5, label=f"Best Checkpoint (Ep {best_epoch})")
    axes[1].set_title("Classification Accuracy (%) — MRICNN", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("NeuroFusion Milestone 03: Brain MRI 2D-CNN Optimization Trajectories", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved learning curves to: {save_path}")


def train_mri_pipeline(
    max_epochs: int = Config.MRI_EPOCHS,
    patience: int = Config.MRI_EARLY_STOPPING_PATIENCE,
    learning_rate: float = Config.MRI_LEARNING_RATE,
    weight_decay: float = Config.MRI_WEIGHT_DECAY,
    batch_size: int = Config.MRI_BATCH_SIZE,
    seed: int = Config.SEED,
) -> Dict[str, Any]:
    """Execute complete end-to-end MRI CNN training and validation pipeline."""
    Config.ensure_directories()
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(" NEUROFUSION MILESTONE 03: BRAIN MRI 2D-CNN TRAINING PIPELINE")
    print("=" * 70)
    print(f" Hardware Device: {device}")
    print(f" Random Seed:     {seed}")
    print(f" Max Epochs:      {max_epochs} | Early Stopping Patience: {patience}")
    print(f" Learning Rate:   {learning_rate} | Weight Decay: {weight_decay}")
    print(f" Batch Size:      {batch_size}")
    print("=" * 70)

    # 1. Load DataLoaders
    train_loader, val_loader, test_loader, prep_data = get_mri_dataloaders(
        batch_size=batch_size, seed=seed, num_workers=0
    )

    print(f" Training Samples:   {len(train_loader.dataset)} ({len(train_loader)} batches)")
    print(f" Validation Samples: {len(val_loader.dataset)} ({len(val_loader)} batches)")
    print(f" Holdout Test:       {len(test_loader.dataset)} ({len(test_loader)} batches)")

    # 2. Instantiate Model
    model = MRICNN(
        in_channels=Config.MRI_CHANNELS,
        num_classes=Config.MRI_NUM_CLASSES,
        dropout_rate=0.25,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f" Model Parameters:   {total_params:,} (100% trainable)")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "learning_rates": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state_dict = None

    start_train_time = time.time()

    print("\n--- Starting Epoch Trajectory ---")
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate_validation(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        t1 = time.time()

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["learning_rates"].append(float(current_lr))

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            marker = " [* Best Checkpoint]"
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Epoch {epoch:2d}/{max_epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}% | Time: {t1-t0:.2f}s | (Early stopping triggered)")
                break

        print(f"Epoch {epoch:2d}/{max_epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}% | Time: {t1-t0:.2f}s{marker}")

    total_duration = time.time() - start_train_time
    print("-" * 70)
    print(f"[SUCCESS] Training completed in {total_duration:.2f} seconds.")
    print(f"Optimal Checkpoint: Epoch {best_epoch} with Val Loss: {best_val_loss:.6f}, Val Acc: {best_val_acc:.2f}%")

    # 3. Save Best Checkpoint
    checkpoint_path = Config.CHECKPOINTS_DIR / "best_mri_cnn.pt"
    torch.save({
        "epoch": best_epoch,
        "model_state_dict": best_state_dict,
        "val_loss": best_val_loss,
        "val_acc": best_val_acc,
        "hyperparameters": {
            "in_channels": Config.MRI_CHANNELS,
            "num_classes": Config.MRI_NUM_CLASSES,
            "dropout_rate": 0.25,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "seed": seed,
        },
        "total_parameters": total_params,
        "training_time_seconds": total_duration,
    }, checkpoint_path)
    print(f"[INFO] Saved best model checkpoint to: {checkpoint_path}")

    # 4. Save History JSON
    history_path = Config.RESULTS_MRI_DIR / "mri_cnn_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "MRICNN",
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "total_duration_seconds": total_duration,
            "history": history,
        }, f, indent=2)
    print(f"[INFO] Saved training history to: {history_path}")

    # 5. Plot Learning Curves
    curves_path = Config.RESULTS_MRI_DIR / "mri_cnn_learning_curves.png"
    plot_mri_learning_curves(history, best_epoch, curves_path)

    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_duration": total_duration,
        "checkpoint_path": checkpoint_path,
        "history": history,
    }


if __name__ == "__main__":
    train_mri_pipeline()

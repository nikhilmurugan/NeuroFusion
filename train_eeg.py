"""
EEG Training Pipeline for NeuroFusion.
Trains EEG 1D-CNN and EEG CNN-BiLSTM architectures using PyTorch with early stopping,
AdamW optimization, learning-rate scheduling, and reproducible checkpoints.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from config.config import Config
from datasets.eeg_dataset import get_eeg_dataloaders
from models.eeg_cnn import EEG1DCNN
from models.eeg_cnn_bilstm import EEGCNNBiLSTM


def set_seed(seed: int = Config.SEED):
    """Set random seeds across libraries for strict reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train model for a single epoch across all batches."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()

        # Gradient clipping for training stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * len(y_batch)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model on validation or test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)

        running_loss += loss.item() * len(y_batch)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def plot_learning_curves(
    history: Dict[str, list],
    model_name: str,
    save_path: Path,
):
    """Generate and save dual-panel loss and accuracy learning curve figure."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    # Loss plot
    axes[0].plot(epochs, history["train_loss"], "o-", color="#2563eb", linewidth=1.8, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "s--", color="#dc2626", linewidth=1.8, label="Val Loss")
    best_epoch = np.argmin(history["val_loss"]) + 1
    axes[0].axvline(best_epoch, color="#059669", linestyle=":", alpha=0.8, label=f"Best Ep ({best_epoch})")
    axes[0].set_title(f"{model_name} — Cross-Entropy Loss", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=10)
    axes[0].set_ylabel("Loss", fontsize=10)
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Accuracy plot
    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], "o-", color="#2563eb", linewidth=1.8, label="Train Acc")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], "s--", color="#dc2626", linewidth=1.8, label="Val Acc")
    axes[1].axvline(best_epoch, color="#059669", linestyle=":", alpha=0.8, label=f"Best Ep ({best_epoch})")
    axes[1].set_title(f"{model_name} — Classification Accuracy", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=10)
    axes[1].set_ylabel("Accuracy (%)", fontsize=10)
    axes[1].set_ylim(0, 105)
    axes[1].legend(loc="lower right", frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(f"Training & Validation Trajectory — {model_name}", fontsize=13, fontweight="bold", y=1.00)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=Config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def train_model(
    model: nn.Module,
    model_key: str,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = Config.EEG_EPOCHS,
    lr: float = Config.EEG_LEARNING_RATE,
    weight_decay: float = Config.EEG_WEIGHT_DECAY,
    patience: int = Config.EEG_EARLY_STOPPING_PATIENCE,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Train a given architecture with validation tracking, early stopping,
    and checkpoint persistence.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "learning_rates": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_weights = None
    epochs_no_improve = 0

    print(f"\n>>> Starting training for {model_name} on {device} (Max Epochs: {epochs}, Patience: {patience})")
    print(f"    Trainable Parameters: {model.count_parameters():,}")
    print("-" * 75)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        history["learning_rates"].append(current_lr)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))

        ep_duration = time.time() - ep_start

        # Check for best model
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            best_tag = " [BEST SAVED]"
        else:
            epochs_no_improve += 1
            best_tag = ""

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{ep_duration:4.1f}s] | "
            f"Train Loss: {train_loss:.4f} - Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} - Acc: {val_acc*100:5.2f}% (lr={current_lr:.1e}){best_tag}"
        )

        # Early stopping condition
        if epochs_no_improve >= patience:
            print(f"[*] Early stopping triggered after {patience} epochs without validation loss improvement.")
            break

    total_training_time = time.time() - start_time
    print("-" * 75)
    print(f"[+] Training finished in {total_training_time:.2f} seconds.")
    print(f"[+] Best Validation Epoch: {best_epoch} (Loss: {best_val_loss:.4f}, Acc: {best_val_acc*100:.2f}%)")

    # Save best checkpoint with PyTorch weights
    Config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Config.CHECKPOINTS_DIR / f"best_{model_key}.pt"
    checkpoint_payload = {
        "architecture": model_name,
        "model_key": model_key,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "total_epochs_trained": len(history["train_loss"]),
        "training_time_seconds": round(total_training_time, 2),
        "model_state_dict": best_weights,
        "parameters_count": model.count_parameters(),
        "history": history,
        "config": {
            "batch_size": train_loader.batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "seed": Config.SEED,
        },
    }
    torch.save(checkpoint_payload, checkpoint_path)
    print(f"[+] Checkpoint saved to: {checkpoint_path}")

    # Save training history JSON (excluding raw tensor weights)
    history_payload = {
        "architecture": model_name,
        "model_key": model_key,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "total_epochs_trained": len(history["train_loss"]),
        "training_time_seconds": round(total_training_time, 2),
        "parameters_count": model.count_parameters(),
        "history": history,
        "config": {
            "batch_size": train_loader.batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "seed": Config.SEED,
        },
    }
    history_path = Config.RESULTS_EEG_DIR / f"{model_key}_history.json"
    with open(history_path, "w") as f:
        json.dump(history_payload, f, indent=2)

    # Save learning curve plots
    curves_path = Config.RESULTS_EEG_DIR / f"{model_key}_learning_curves.png"
    plot_learning_curves(history, model_name, curves_path)
    print(f"[+] Learning curves saved to: {curves_path}")

    return history_payload


def run_eeg_training_pipeline(
    model_choice: str = "both",
    epochs: int = Config.EEG_EPOCHS,
    batch_size: int = Config.EEG_BATCH_SIZE,
    lr: float = Config.EEG_LEARNING_RATE,
) -> Dict[str, Any]:
    """Run full training pipeline for selected model architectures."""
    set_seed(Config.SEED)
    Config.ensure_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, prep = get_eeg_dataloaders(
        batch_size=batch_size, seed=Config.SEED
    )

    results = {}

    if model_choice in ["cnn", "both"]:
        cnn_model = EEG1DCNN(in_channels=Config.EEG_NUM_CHANNELS, num_classes=Config.EEG_NUM_CLASSES)
        results["eeg_cnn"] = train_model(
            model=cnn_model,
            model_key="eeg_cnn",
            model_name="EEG 1D-CNN",
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            lr=lr,
            device=device,
        )

    if model_choice in ["bilstm", "both"]:
        # Reset seed for fair comparison
        set_seed(Config.SEED)
        bilstm_model = EEGCNNBiLSTM(
            in_channels=Config.EEG_NUM_CHANNELS,
            num_classes=Config.EEG_NUM_CLASSES,
        )
        results["eeg_cnn_bilstm"] = train_model(
            model=bilstm_model,
            model_key="eeg_cnn_bilstm",
            model_name="EEG CNN-BiLSTM",
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            lr=lr,
            device=device,
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroFusion EEG Deep Learning Models")
    parser.add_argument("--model", type=str, choices=["cnn", "bilstm", "both"], default="both",
                        help="Architecture to train ('cnn', 'bilstm', or 'both')")
    parser.add_argument("--epochs", type=int, default=Config.EEG_EPOCHS, help="Maximum epochs")
    parser.add_argument("--batch-size", type=int, default=Config.EEG_BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=Config.EEG_LEARNING_RATE, help="Initial learning rate")
    args = parser.parse_args()

    run_eeg_training_pipeline(
        model_choice=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

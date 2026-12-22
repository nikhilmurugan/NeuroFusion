"""
Training Pipeline for NeuroFusion Milestone 04: Adaptive Multimodal Feature Fusion.
Trains and compares all 5 models on the identical paired subject split:
- Model A: EEG-Only Classifier
- Model B: MRI-Only Classifier
- Model C: Early Concatenation Baseline
- Model D: Adaptive Gated Fusion (without cross-interaction)
- Model E: NeuroFusion Adaptive Gated Fusion with Bidirectional Cross-Modal Co-Attention

Hardware-conscious implementation designed for CPU/8GB RAM execution with early stopping,
learning-rate scheduling, gradient clipping, and checkpoints.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config.config import Config
from datasets.paired_dataset import get_paired_dataloaders
from models.adaptive_fusion import create_fusion_model


def set_seed(seed: int = Config.SEED):
    """Ensure strict deterministic execution."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def train_single_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    model_key: str,
) -> Tuple[float, float, float, float, float]:
    """Train model for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    eeg_weights_sum = 0.0
    mri_weights_sum = 0.0
    max_grad_norm = 0.0

    for eeg_x, mri_x, targets, _ in train_loader:
        eeg_x = eeg_x.to(device)
        mri_x = mri_x.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits, weights = model(eeg_x, mri_x)
        loss = criterion(logits, targets)

        loss.backward()

        # Track and clip gradient norm for numerical stability
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        max_grad_norm = max(max_grad_norm, float(grad_norm))

        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

        if weights is not None:
            eeg_weights_sum += weights[:, 0].sum().item()
            mri_weights_sum += weights[:, 1].sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    mean_w_eeg = (eeg_weights_sum / total) if total > 0 and eeg_weights_sum > 0 else 0.5
    mean_w_mri = (mri_weights_sum / total) if total > 0 and mri_weights_sum > 0 else 0.5

    return epoch_loss, epoch_acc, mean_w_eeg, mean_w_mri, max_grad_norm


def validate_single_epoch(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    """Evaluate model on validation partition."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    eeg_weights_sum = 0.0
    mri_weights_sum = 0.0

    with torch.no_grad():
        for eeg_x, mri_x, targets, _ in val_loader:
            eeg_x = eeg_x.to(device)
            mri_x = mri_x.to(device)
            targets = targets.to(device)

            logits, weights = model(eeg_x, mri_x)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += batch_size

            if weights is not None:
                eeg_weights_sum += weights[:, 0].sum().item()
                mri_weights_sum += weights[:, 1].sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    mean_w_eeg = (eeg_weights_sum / total) if total > 0 and eeg_weights_sum > 0 else 0.5
    mean_w_mri = (mri_weights_sum / total) if total > 0 and mri_weights_sum > 0 else 0.5

    return epoch_loss, epoch_acc, mean_w_eeg, mean_w_mri


def train_model(
    model_key: str,
    model_name: str,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int = Config.FUSION_EPOCHS,
    patience: int = Config.FUSION_EARLY_STOPPING_PATIENCE,
    lr: float = Config.FUSION_LEARNING_RATE,
    weight_decay: float = Config.FUSION_WEIGHT_DECAY,
) -> Dict[str, Any]:
    """Train a single model architecture with early stopping and checkpointing."""
    print("\n" + "=" * 70)
    print(f"TRAINING {model_name.upper()} ({model_key})")
    print("=" * 70)

    # Instantiate model with pretrained weight transfer where applicable
    model = create_fusion_model(model_key, pretrained=True).to(device)
    params_count = model.count_parameters()
    print(f"Trainable Parameters: {params_count:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "w_eeg": [],
        "w_mri": [],
        "lr": [],
        "grad_norm": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    checkpoint_file = Config.CHECKPOINTS_DIR / f"best_fusion_{model_key}.pt"
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        tr_loss, tr_acc, tr_w_eeg, tr_w_mri, grad_norm = train_single_epoch(
            model, train_loader, criterion, optimizer, device, model_key
        )
        va_loss, va_acc, va_w_eeg, va_w_mri = validate_single_epoch(
            model, val_loader, criterion, device
        )
        scheduler.step(va_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(float(tr_loss))
        history["train_acc"].append(float(tr_acc))
        history["val_loss"].append(float(va_loss))
        history["val_acc"].append(float(va_acc))
        history["w_eeg"].append(float(va_w_eeg))
        history["w_mri"].append(float(va_w_mri))
        history["lr"].append(float(current_lr))
        history["grad_norm"].append(float(grad_norm))

        ep_duration = time.time() - ep_start

        # Console logging
        w_info = f" | Weights: [EEG={va_w_eeg:.3f}, MRI={va_w_mri:.3f}]" if model_key in ["adaptive_gated", "adaptive_cross"] else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{ep_duration:4.1f}s] - "
            f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc * 100:5.1f}% | "
            f"Val Loss: {va_loss:.4f}, Acc: {va_acc * 100:5.1f}%{w_info} | "
            f"LR: {current_lr:.1e}"
        )

        # Checkpoint saving on best validation loss
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_key": model_key,
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "val_loss": best_val_loss,
                    "val_acc": best_val_acc,
                    "parameters_count": params_count,
                    "history": history,
                },
                checkpoint_file,
            )
            print(f"  --> Checkpoint saved: {checkpoint_file.name} (Val Loss: {va_loss:.4f}, Val Acc: {va_acc * 100:.1f}%)")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping triggered at epoch {epoch} (no val loss improvement for {patience} epochs).")
                break

    total_training_time = time.time() - start_time
    print(
        f"Training Complete for {model_name}: "
        f"Best Epoch: {best_epoch} | Best Val Loss: {best_val_loss:.4f} | "
        f"Best Val Acc: {best_val_acc * 100:.1f}% | Time: {total_training_time:.1f}s"
    )

    return {
        "model_key": model_key,
        "model_name": model_name,
        "parameters": params_count,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "total_training_time_seconds": float(total_training_time),
        "checkpoint_file": checkpoint_file.name,
        "history": history,
    }


def train_all_fusion_models():
    """Execute training pipeline for all 5 ablation models."""
    Config.ensure_directories()
    set_seed(Config.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("NEUROFUSION MILESTONE 04: MULTIMODAL ABLATION SUITE TRAINING")
    print("=" * 70)
    print(f"Execution Device:  {device}")
    print(f"Random Seed:       {Config.SEED}")
    print(f"Batch Size:        {Config.FUSION_BATCH_SIZE}")
    print(f"Max Epochs:        {Config.FUSION_EPOCHS}")
    print(f"Checkpoints Dir:   {Config.CHECKPOINTS_DIR}")
    print(f"Results Fusion:    {Config.RESULTS_FUSION_DIR}")

    train_loader, val_loader, _, prep_data = get_paired_dataloaders(
        batch_size=Config.FUSION_BATCH_SIZE, seed=Config.SEED
    )

    models_to_train = [
        ("eeg_only", "Model A: EEG-Only Classifier"),
        ("mri_only", "Model B: MRI-Only Classifier"),
        ("concat", "Model C: Early Concatenation Baseline"),
        ("adaptive_gated", "Model D: Adaptive Gated Fusion (No Cross)"),
        ("adaptive_cross", "Model E: Full Adaptive Cross-Modal Fusion"),
    ]

    all_histories = {}
    for key, name in models_to_train:
        result = train_model(
            model_key=key,
            model_name=name,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=Config.FUSION_EPOCHS,
            patience=Config.FUSION_EARLY_STOPPING_PATIENCE,
            lr=Config.FUSION_LEARNING_RATE,
            weight_decay=Config.FUSION_WEIGHT_DECAY,
        )
        all_histories[key] = result

    # Save comprehensive training histories
    history_file = Config.RESULTS_FUSION_DIR / "fusion_training_histories.json"
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(all_histories, f, indent=2)

    print("\n" + "=" * 70)
    print(f"ALL 5 MODELS TRAINED SUCCESSFULLY — SAVED HISTORIES TO: {history_file}")
    print("=" * 70)


if __name__ == "__main__":
    train_all_fusion_models()

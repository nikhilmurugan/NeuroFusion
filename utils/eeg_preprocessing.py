"""
EEG Preprocessing Module for NeuroFusion.
Implements leak-free stratified splitting, training-derived normalization,
and reproducibility tracking for 4-channel EEG time-series.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple, Union, Optional

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from config.config import Config
from utils.data_loader import load_eeg_dataset


def validate_raw_eeg(signals: np.ndarray, labels: np.ndarray) -> None:
    """Validate EEG array shapes, dtypes, and numerical integrity."""
    expected_shape = (Config.EEG_TOTAL_SAMPLES, Config.EEG_NUM_CHANNELS, Config.EEG_TIME_POINTS)
    if signals.shape != expected_shape:
        raise ValueError(f"Expected EEG signals shape {expected_shape}, got {signals.shape}")
    if labels.shape != (Config.EEG_TOTAL_SAMPLES,):
        raise ValueError(f"Expected EEG labels shape {(Config.EEG_TOTAL_SAMPLES,)}, got {labels.shape}")

    if np.isnan(signals).any():
        raise ValueError("EEG signals array contains NaN values.")
    if np.isinf(signals).any():
        raise ValueError("EEG signals array contains infinite values.")
    if np.isnan(labels).any():
        raise ValueError("EEG labels array contains NaN values.")


def perform_stratified_split(
    labels: np.ndarray,
    train_ratio: float = Config.EEG_TRAIN_RATIO,
    val_ratio: float = Config.EEG_VAL_RATIO,
    test_ratio: float = Config.EEG_TEST_RATIO,
    seed: int = Config.SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform a two-stage stratified split (70% train, 15% val, 15% test).
    Guarantees exact class balance preservation across all partitions.
    
    Returns:
        train_idx, val_idx, test_idx: numpy arrays of sample indices.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    assert np.isclose(total_ratio, 1.0), f"Split ratios must sum to 1.0, got {total_ratio}"

    n_samples = len(labels)
    indices = np.arange(n_samples)

    # First split: train vs (val + test)
    val_test_ratio = val_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_test_ratio, random_state=seed)
    train_idx, val_test_idx = next(sss1.split(indices, labels))

    # Second split: partition val_test into equal val and test (each 15% of total)
    val_share_of_temp = val_ratio / val_test_ratio  # 0.15 / 0.30 = 0.50
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - val_share_of_temp), random_state=seed)
    sub_val_idx, sub_test_idx = next(sss2.split(val_test_idx, labels[val_test_idx]))

    val_idx = val_test_idx[sub_val_idx]
    test_idx = val_test_idx[sub_test_idx]

    # Sort indices for reproducibility
    train_idx.sort()
    val_idx.sort()
    test_idx.sort()

    return train_idx, val_idx, test_idx


def compute_normalization_stats(train_signals: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Compute channel-wise mean and standard deviation strictly from training signals.
    Prevents data leakage into validation and test sets.
    
    Args:
        train_signals: shape (N_train, channels, time_points)
    Returns:
        Dict with 'channel_means' of shape (1, channels, 1) and 'channel_stds' of shape (1, channels, 1)
    """
    # Compute mean and std over sample (axis 0) and time (axis 2) dimensions for each channel
    channel_means = train_signals.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    channel_stds = train_signals.std(axis=(0, 2), keepdims=True).astype(np.float32)

    # Guard against zero variance
    channel_stds[channel_stds < 1e-8] = 1.0

    return {
        "channel_means": channel_means,
        "channel_stds": channel_stds,
    }


def apply_normalization(
    signals: np.ndarray,
    channel_means: np.ndarray,
    channel_stds: np.ndarray,
) -> np.ndarray:
    """Standardize signals using pre-computed channel means and standard deviations."""
    norm_signals = (signals - channel_means) / channel_stds
    return norm_signals.astype(np.float32)


def prepare_eeg_data(
    save_artifacts: bool = True,
    seed: int = Config.SEED,
) -> Dict[str, Any]:
    """
    Orchestrate full EEG preprocessing pipeline:
    1. Load raw dataset.
    2. Validate dimensions and numbers.
    3. Perform stratified 70:15:15 split.
    4. Fit normalization parameters on train split only.
    5. Transform train, val, test arrays.
    6. Save split indices and metadata configuration to disk.

    Returns:
        Dict containing preprocessed splits, labels, stats, and indices.
    """
    Config.ensure_directories()
    signals, labels, metadata, _ = load_eeg_dataset()

    validate_raw_eeg(signals, labels)

    train_idx, val_idx, test_idx = perform_stratified_split(labels, seed=seed)

    # Partition raw arrays
    X_train_raw = signals[train_idx]
    y_train = labels[train_idx]

    X_val_raw = signals[val_idx]
    y_val = labels[val_idx]

    X_test_raw = signals[test_idx]
    y_test = labels[test_idx]

    # Fit normalization strictly on training set
    norm_stats = compute_normalization_stats(X_train_raw)
    means = norm_stats["channel_means"]
    stds = norm_stats["channel_stds"]

    # Apply training normalization to all splits
    X_train = apply_normalization(X_train_raw, means, stds)
    X_val = apply_normalization(X_val_raw, means, stds)
    X_test = apply_normalization(X_test_raw, means, stds)

    # Class distribution audit
    train_dist = {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    val_dist = {int(k): int(v) for k, v in zip(*np.unique(y_val, return_counts=True))}
    test_dist = {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

    summary = {
        "seed": seed,
        "total_samples": len(signals),
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "test_samples": len(test_idx),
        "train_class_distribution": train_dist,
        "val_class_distribution": val_dist,
        "test_class_distribution": test_dist,
        "channel_means": means.squeeze().tolist(),
        "channel_stds": stds.squeeze().tolist(),
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
    }

    if save_artifacts:
        artifact_path = Config.REPORTS_DIR / "eeg_preprocessing_config.json"
        with open(artifact_path, "w") as f:
            json.dump(summary, f, indent=2)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "norm_stats": norm_stats,
        "summary": summary,
    }


if __name__ == "__main__":
    result = prepare_eeg_data(save_artifacts=True)
    s = result["summary"]
    print("=" * 60)
    print("EEG PREPROCESSING PIPELINE COMPLETED")
    print("=" * 60)
    print(f"Total Samples: {s['total_samples']}")
    print(f"Train Samples: {s['train_samples']} {s['train_class_distribution']}")
    print(f"Val Samples:   {s['val_samples']} {s['val_class_distribution']}")
    print(f"Test Samples:  {s['test_samples']} {s['test_class_distribution']}")
    print(f"Channel Means (fit on train): {s['channel_means']}")
    print(f"Channel Stds  (fit on train): {s['channel_stds']}")
    print("=" * 60)

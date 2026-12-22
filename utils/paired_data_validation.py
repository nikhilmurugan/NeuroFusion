"""
Paired Multimodal Dataset Validation & Subject-Level Stratified Preprocessing.
Ensures zero data leakage, strict subject-level isolation, and training-only normalization
for the paired synthetic multimodal dataset (Milestone 04).
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from config.config import Config


def validate_paired_dataset() -> Dict[str, Any]:
    """
    Exhaustively audit the paired synthetic dataset for structural and numerical integrity.
    """
    metadata_path = Config.PAIRED_DIR / "paired_metadata.csv"
    eeg_signals_path = Config.PAIRED_DIR / "eeg_signals.npy"
    eeg_labels_path = Config.PAIRED_DIR / "eeg_labels.npy"
    images_dir = Config.PAIRED_IMAGES_DIR

    assert metadata_path.exists(), f"Missing metadata: {metadata_path}"
    assert eeg_signals_path.exists(), f"Missing EEG signals: {eeg_signals_path}"
    assert eeg_labels_path.exists(), f"Missing EEG labels: {eeg_labels_path}"
    assert images_dir.exists(), f"Missing MRI images directory: {images_dir}"

    df = pd.read_csv(metadata_path)
    eeg_signals = np.load(eeg_signals_path)
    eeg_labels = np.load(eeg_labels_path)

    # 1. Total subject count check
    total_subjects = len(df)
    if total_subjects != Config.PAIRED_TOTAL_SUBJECTS:
        raise ValueError(f"Expected {Config.PAIRED_TOTAL_SUBJECTS} subjects, found {total_subjects}")

    # 2. Check subject ID uniqueness
    unique_sub_ids = df["subject_id"].unique()
    if len(unique_sub_ids) != total_subjects:
        raise ValueError(f"Duplicate subject IDs detected! Unique: {len(unique_sub_ids)}, Total: {total_subjects}")

    # 3. Check EEG dimensions and numerical stability
    expected_eeg_shape = (total_subjects, Config.EEG_NUM_CHANNELS, Config.EEG_TIME_POINTS)
    if eeg_signals.shape != expected_eeg_shape:
        raise ValueError(f"Expected EEG shape {expected_eeg_shape}, found {eeg_signals.shape}")

    if np.isnan(eeg_signals).any():
        raise ValueError("NaN values detected in paired EEG signals array.")
    if np.isinf(eeg_signals).any():
        raise ValueError("Infinite values detected in paired EEG signals array.")

    # 4. Check labels consistency
    if len(eeg_labels) != total_subjects:
        raise ValueError(f"EEG labels length ({len(eeg_labels)}) does not match subjects ({total_subjects})")

    meta_labels = df["label"].values
    if not np.array_equal(eeg_labels, meta_labels):
        raise ValueError("Mismatch between eeg_labels.npy and paired_metadata.csv 'label' column!")

    # 5. Class balance check
    unique_classes, counts = np.unique(eeg_labels, return_counts=True)
    expected_per_class = total_subjects // Config.PAIRED_NUM_CLASSES
    class_distribution = {Config.PAIRED_CLASSES[int(c)]: int(cnt) for c, cnt in zip(unique_classes, counts)}
    for c, cnt in zip(unique_classes, counts):
        if cnt != expected_per_class:
            raise ValueError(f"Class {c} has {cnt} subjects, expected {expected_per_class}")

    # 6. Verify image existence, format, and corruption checks
    corrupted_images = 0
    valid_images = 0
    for _, row in df.iterrows():
        img_name = row["mri_image_name"]
        img_path = images_dir / img_name
        if not img_path.exists():
            raise FileNotFoundError(f"Missing paired MRI image: {img_path}")

        try:
            with Image.open(img_path) as img:
                if img.size != (Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT):
                    raise ValueError(f"Unexpected image size for {img_name}: {img.size}")
                if img.mode != "L":
                    raise ValueError(f"Unexpected image mode for {img_name}: {img.mode} (expected 'L')")
                # Force read pixel buffer to guarantee image is not truncated
                img.verify()
            valid_images += 1
        except Exception as e:
            corrupted_images += 1
            raise RuntimeError(f"Corrupted image file {img_name}: {e}")

    report = {
        "status": "PASS",
        "total_subjects": total_subjects,
        "unique_subjects": len(unique_sub_ids),
        "eeg_shape": list(eeg_signals.shape),
        "eeg_numerical_valid": True,
        "labels_match_metadata": True,
        "class_distribution": class_distribution,
        "mri_images_verified": valid_images,
        "corrupted_images": corrupted_images,
        "multimodal_pairing_valid": True,
    }

    # Save validation report
    val_report_path = Config.REPORTS_DIR / "paired_data_validation_report.json"
    with open(val_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def perform_subject_stratified_split(
    labels: np.ndarray,
    train_ratio: float = Config.PAIRED_TRAIN_RATIO,
    val_ratio: float = Config.PAIRED_VAL_RATIO,
    test_ratio: float = Config.PAIRED_TEST_RATIO,
    seed: int = Config.SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform subject-level stratified 70:15:15 split (420 train, 90 val, 90 test).
    Guarantees no subject appears across multiple partitions.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    assert np.isclose(total_ratio, 1.0), f"Ratios must sum to 1.0, got {total_ratio}"

    n_samples = len(labels)
    indices = np.arange(n_samples)

    # First split: train (70%) vs holdout (30%)
    holdout_ratio = val_ratio + test_ratio  # 0.30
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss1.split(indices, labels))

    # Second split: holdout (30%) split equally into val (15%) and test (15%)
    holdout_labels = labels[holdout_idx]
    relative_test_ratio = test_ratio / holdout_ratio  # 0.15 / 0.30 = 0.50
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=relative_test_ratio, random_state=seed)
    val_sub_idx, test_sub_idx = next(sss2.split(holdout_idx, holdout_labels))

    val_idx = holdout_idx[val_sub_idx]
    test_idx = holdout_idx[test_sub_idx]

    # Verify mutual exclusivity
    assert len(set(train_idx).intersection(set(val_idx))) == 0
    assert len(set(train_idx).intersection(set(test_idx))) == 0
    assert len(set(val_idx).intersection(set(test_idx))) == 0
    assert len(train_idx) + len(val_idx) + len(test_idx) == n_samples

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def compute_paired_training_normalization_stats(
    train_eeg_raw: np.ndarray,
    train_image_names: List[str],
    images_dir: Path = Config.PAIRED_IMAGES_DIR,
) -> Dict[str, Any]:
    """
    Calculate normalization statistics strictly from the training partition.
    - EEG: channel-wise mean and std over axes (0, 2)
    - MRI: pixel mean and std over training images
    """
    # 1. EEG channel stats
    eeg_means = train_eeg_raw.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    eeg_stds = train_eeg_raw.std(axis=(0, 2), keepdims=True).astype(np.float32)
    eeg_stds[eeg_stds < 1e-8] = 1.0

    # 2. MRI pixel stats
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    total_pixels = len(train_image_names) * Config.MRI_IMAGE_WIDTH * Config.MRI_IMAGE_HEIGHT

    for name in train_image_names:
        p = images_dir / name
        with Image.open(p) as img:
            arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
            pixel_sum += float(np.sum(arr))
            pixel_sq_sum += float(np.sum(arr ** 2))

    mri_mean = pixel_sum / total_pixels
    mri_var = (pixel_sq_sum / total_pixels) - (mri_mean ** 2)
    mri_std = float(np.sqrt(max(mri_var, 1e-8)))

    return {
        "eeg_channel_means": eeg_means,
        "eeg_channel_stds": eeg_stds,
        "mri_pixel_mean": float(mri_mean),
        "mri_pixel_std": float(mri_std),
    }


def prepare_paired_data(
    save_artifacts: bool = True,
    seed: int = Config.SEED,
) -> Dict[str, Any]:
    """
    Orchestrate full paired multimodal preprocessing and subject-level stratification.
    """
    Config.ensure_directories()
    val_report = validate_paired_dataset()

    df = pd.read_csv(Config.PAIRED_DIR / "paired_metadata.csv")
    eeg_signals_raw = np.load(Config.PAIRED_DIR / "eeg_signals.npy")
    labels = np.load(Config.PAIRED_DIR / "eeg_labels.npy")

    # Perform subject-level split
    train_idx, val_idx, test_idx = perform_subject_stratified_split(labels, seed=seed)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Compute normalization strictly from training partition
    norm_stats = compute_paired_training_normalization_stats(
        train_eeg_raw=eeg_signals_raw[train_idx],
        train_image_names=train_df["mri_image_name"].tolist(),
        images_dir=Config.PAIRED_IMAGES_DIR,
    )

    # Apply training normalization to EEG signals
    eeg_means = norm_stats["eeg_channel_means"]
    eeg_stds = norm_stats["eeg_channel_stds"]

    X_eeg_train = (eeg_signals_raw[train_idx] - eeg_means) / eeg_stds
    X_eeg_val = (eeg_signals_raw[val_idx] - eeg_means) / eeg_stds
    X_eeg_test = (eeg_signals_raw[test_idx] - eeg_means) / eeg_stds

    y_train = labels[train_idx]
    y_val = labels[val_idx]
    y_test = labels[test_idx]

    # Class distributions
    train_dist = {Config.PAIRED_CLASSES[int(k)]: int(v) for k, v in zip(*np.unique(y_train, return_counts=True))}
    val_dist = {Config.PAIRED_CLASSES[int(k)]: int(v) for k, v in zip(*np.unique(y_val, return_counts=True))}
    test_dist = {Config.PAIRED_CLASSES[int(k)]: int(v) for k, v in zip(*np.unique(y_test, return_counts=True))}

    summary = {
        "seed": seed,
        "total_subjects": len(df),
        "train_subjects": len(train_idx),
        "val_subjects": len(val_idx),
        "test_subjects": len(test_idx),
        "train_class_distribution": train_dist,
        "val_class_distribution": val_dist,
        "test_class_distribution": test_dist,
        "eeg_channel_means": eeg_means.squeeze().tolist(),
        "eeg_channel_stds": eeg_stds.squeeze().tolist(),
        "mri_pixel_mean": norm_stats["mri_pixel_mean"],
        "mri_pixel_std": norm_stats["mri_pixel_std"],
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_subject_ids": train_df["subject_id"].tolist(),
        "val_subject_ids": val_df["subject_id"].tolist(),
        "test_subject_ids": test_df["subject_id"].tolist(),
    }

    if save_artifacts:
        prep_path = Config.REPORTS_DIR / "paired_preprocessing_config.json"
        with open(prep_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "X_eeg_train": X_eeg_train.astype(np.float32),
        "X_eeg_val": X_eeg_val.astype(np.float32),
        "X_eeg_test": X_eeg_test.astype(np.float32),
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "norm_stats": norm_stats,
        "summary": summary,
    }


if __name__ == "__main__":
    result = prepare_paired_data(save_artifacts=True)
    s = result["summary"]
    print("=" * 70)
    print("PAIRED MULTIMODAL DATASET VALIDATION & PREPROCESSING SUCCESSFUL")
    print("=" * 70)
    print(f"Total Subjects:       {s['total_subjects']}")
    print(f"Train Partition:      {s['train_subjects']} subjects | {s['train_class_distribution']}")
    print(f"Val Partition:        {s['val_subjects']} subjects | {s['val_class_distribution']}")
    print(f"Test Partition:       {s['test_subjects']} subjects | {s['test_class_distribution']}")
    print(f"MRI Train Norm Stats: Mean={s['mri_pixel_mean']:.6f}, Std={s['mri_pixel_std']:.6f}")
    print(f"EEG Train Means:      {s['eeg_channel_means']}")
    print(f"EEG Train Stds:       {s['eeg_channel_stds']}")
    print("=" * 70)

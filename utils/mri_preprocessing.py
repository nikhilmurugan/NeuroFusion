"""
MRI Preprocessing Module for NeuroFusion.
Implements leak-free stratified splitting, training-derived pixel normalization,
and reproducibility tracking for synthetic 128x128 grayscale MRI-like images.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from config.config import Config
from utils.data_loader import load_mri_metadata, get_mri_dir


def validate_mri_dataset(
    df: pd.DataFrame, images_dir: Optional[Path] = None
) -> None:
    """Validate MRI metadata, file accessibility, image modes, and pixel bounds."""
    if images_dir is None:
        images_dir = Config.MRI_IMAGES_DIR

    expected_total = Config.MRI_TOTAL_SAMPLES
    if len(df) != expected_total:
        raise ValueError(f"Expected {expected_total} MRI metadata records, got {len(df)}")

    required_cols = {"image_name", "label", "label_id"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Metadata must contain columns {required_cols}, found {df.columns}")

    # Check class distributions
    unique_labels, counts = np.unique(df["label_id"].values, return_counts=True)
    if len(unique_labels) != Config.MRI_NUM_CLASSES:
        raise ValueError(f"Expected {Config.MRI_NUM_CLASSES} classes, found {len(unique_labels)}")

    expected_per_class = expected_total // Config.MRI_NUM_CLASSES
    for lbl, count in zip(unique_labels, counts):
        if count != expected_per_class:
            raise ValueError(f"Class {lbl} has {count} samples, expected {expected_per_class}")

    # Verify each image file
    for _, row in df.iterrows():
        img_path = images_dir / row["image_name"]
        if not img_path.exists():
            raise FileNotFoundError(f"Missing MRI image file: {img_path}")
        with Image.open(img_path) as img:
            if img.size != (Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT):
                raise ValueError(f"Unexpected image dimensions for {row['image_name']}: {img.size}")


def perform_mri_stratified_split(
    labels: np.ndarray,
    train_ratio: float = Config.MRI_TRAIN_RATIO,
    val_ratio: float = Config.MRI_VAL_RATIO,
    test_ratio: float = Config.MRI_TEST_RATIO,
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

    # First split: train (70%) vs holdout (30%)
    holdout_ratio = val_ratio + test_ratio
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss1.split(indices, labels))

    # Second split: holdout (30%) split equally into val (15%) and test (15%)
    holdout_labels = labels[holdout_idx]
    relative_test_ratio = test_ratio / holdout_ratio  # 0.15 / 0.30 = 0.50
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=relative_test_ratio, random_state=seed)
    val_sub_idx, test_sub_idx = next(sss2.split(holdout_idx, holdout_labels))

    val_idx = holdout_idx[val_sub_idx]
    test_idx = holdout_idx[test_sub_idx]

    # Verification: Mutual exclusivity and complete coverage
    assert len(train_idx) + len(val_idx) + len(test_idx) == n_samples
    assert len(set(train_idx).intersection(set(val_idx))) == 0
    assert len(set(train_idx).intersection(set(test_idx))) == 0
    assert len(set(val_idx).intersection(set(test_idx))) == 0

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def compute_mri_training_normalization_stats(
    image_names: List[str], images_dir: Optional[Path] = None
) -> Dict[str, float]:
    """
    Compute pixel-level mean and standard deviation strictly on the training partition.
    Images are scaled to [0.0, 1.0] before computing running statistics.

    Returns:
        Dict with 'mean' and 'std'.
    """
    if images_dir is None:
        images_dir = Config.MRI_IMAGES_DIR

    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    total_pixels = len(image_names) * Config.MRI_IMAGE_WIDTH * Config.MRI_IMAGE_HEIGHT

    for name in image_names:
        img_path = images_dir / name
        with Image.open(img_path) as img:
            arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
            pixel_sum += float(np.sum(arr))
            pixel_sq_sum += float(np.sum(arr ** 2))

    mean = pixel_sum / total_pixels
    variance = (pixel_sq_sum / total_pixels) - (mean ** 2)
    std = float(np.sqrt(max(variance, 1e-8)))

    return {"mean": float(mean), "std": float(std)}


def prepare_mri_data(
    save_artifacts: bool = True,
    seed: int = Config.SEED,
) -> Dict[str, Any]:
    """
    Orchestrate full MRI preprocessing pipeline:
    1. Load metadata and validate dataset.
    2. Perform stratified 70:15:15 split.
    3. Calculate pixel mean and std strictly from training partition.
    4. Save preprocessing configuration and split indices to disk.

    Returns:
        Dict containing split metadata, indices, normalization stats, and summary.
    """
    Config.ensure_directories()
    df = load_mri_metadata()
    images_dir = Config.MRI_IMAGES_DIR

    validate_mri_dataset(df, images_dir)

    labels = df["label_id"].values
    image_names = df["image_name"].values

    train_idx, val_idx, test_idx = perform_mri_stratified_split(labels, seed=seed)

    train_names = image_names[train_idx].tolist()
    val_names = image_names[val_idx].tolist()
    test_names = image_names[test_idx].tolist()

    train_labels = labels[train_idx]
    val_labels = labels[val_idx]
    test_labels = labels[test_idx]

    # Fit normalization strictly on training partition
    norm_stats = compute_mri_training_normalization_stats(train_names, images_dir)

    # Class distribution audit
    train_dist = {Config.MRI_CLASSES[k]: int(v) for k, v in zip(*np.unique(train_labels, return_counts=True))}
    val_dist = {Config.MRI_CLASSES[k]: int(v) for k, v in zip(*np.unique(val_labels, return_counts=True))}
    test_dist = {Config.MRI_CLASSES[k]: int(v) for k, v in zip(*np.unique(test_labels, return_counts=True))}

    summary = {
        "seed": seed,
        "total_samples": len(df),
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "test_samples": len(test_idx),
        "train_class_distribution": train_dist,
        "val_class_distribution": val_dist,
        "test_class_distribution": test_dist,
        "train_pixel_mean": norm_stats["mean"],
        "train_pixel_std": norm_stats["std"],
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
    }

    if save_artifacts:
        artifact_path = Config.REPORTS_DIR / "mri_preprocessing_config.json"
        with open(artifact_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return {
        "df": df,
        "train_names": train_names,
        "val_names": val_names,
        "test_names": test_names,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "test_labels": test_labels,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "norm_stats": norm_stats,
        "summary": summary,
    }


if __name__ == "__main__":
    result = prepare_mri_data(save_artifacts=True)
    s = result["summary"]
    print("=" * 65)
    print("MRI PREPROCESSING PIPELINE INITIALIZED")
    print("=" * 65)
    print(f"Total Samples: {s['total_samples']}")
    print(f"Train Split:   {s['train_samples']} samples | Distribution: {s['train_class_distribution']}")
    print(f"Val Split:     {s['val_samples']} samples | Distribution: {s['val_class_distribution']}")
    print(f"Test Split:    {s['test_samples']} samples | Distribution: {s['test_class_distribution']}")
    print(f"Train Pixel Normalization: mean={s['train_pixel_mean']:.6f}, std={s['train_pixel_std']:.6f}")
    print("=" * 65)

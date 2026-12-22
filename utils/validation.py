"""
Validation suite for NeuroFusion EEG and Brain MRI synthetic datasets.
Performs verification without modifying existing files.
"""

import sys
from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from config.config import Config
from utils.data_loader import get_eeg_dir, get_mri_dir, load_eeg_dataset, load_mri_metadata


def validate_eeg_dataset(
    eeg_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Validate the synthetic EEG dataset against project specifications.

    Checks:
    - Array dimensions & shapes
    - Data types
    - Missing or NaN values
    - Infinite values
    - Label distribution & consistency with metadata
    - Channel distribution & time dimensions
    - Signal amplitude statistics (min, max, mean, std, 25%, 50%, 75%)
    - Sampling frequency and signal duration
    """
    path = get_eeg_dir(eeg_dir)
    signals, labels, metadata, preview = load_eeg_dataset(path)

    # 1. Dimensions and shapes
    signals_shape = list(signals.shape)
    labels_shape = list(labels.shape)
    is_3d = len(signals_shape) == 3
    num_samples = signals_shape[0] if is_3d else 0
    num_channels = signals_shape[1] if is_3d else 0
    time_points = signals_shape[2] if is_3d else 0

    shape_valid = (
        is_3d
        and num_samples == Config.EEG_TOTAL_SAMPLES
        and num_channels == Config.EEG_NUM_CHANNELS
        and time_points == Config.EEG_TIME_POINTS
        and labels_shape == [Config.EEG_TOTAL_SAMPLES]
    )

    # 2. Data types
    signals_dtype = str(signals.dtype)
    labels_dtype = str(labels.dtype)
    dtype_valid = ("float" in signals_dtype) and ("int" in labels_dtype)

    # 3. Missing/NaN & Inf values
    nan_count = int(np.isnan(signals).sum())
    inf_count = int(np.isinf(signals).sum())
    values_clean = (nan_count == 0) and (inf_count == 0)

    # 4. Label distribution
    unique_labels, counts = np.unique(labels, return_counts=True)
    label_distribution = {
        Config.EEG_CLASSES.get(int(k), f"class_{k}"): int(v)
        for k, v in zip(unique_labels, counts)
    }
    label_ids_valid = set(unique_labels.tolist()) == set(Config.EEG_CLASSES.keys())
    is_balanced = len(set(counts.tolist())) == 1

    # Check alignment between signals, labels array, and metadata CSV
    meta_label_dist = metadata["label"].value_counts().to_dict()
    meta_alignment = bool(
        len(metadata) == num_samples
        and (metadata["label_id"].values == labels).all()
    )

    # 5. Channel distribution & signal duration
    sampling_rate_reported = int(metadata["sampling_rate_hz"].iloc[0]) if "sampling_rate_hz" in metadata else Config.EEG_SAMPLING_RATE_HZ
    duration_reported = float(metadata["duration_seconds"].iloc[0]) if "duration_seconds" in metadata else Config.EEG_DURATION_SECONDS
    computed_duration = time_points / sampling_rate_reported

    duration_valid = (
        sampling_rate_reported == Config.EEG_SAMPLING_RATE_HZ
        and np.isclose(computed_duration, Config.EEG_DURATION_SECONDS)
    )

    # 6. Amplitude statistics per channel and overall
    stats_overall = {
        "min": float(np.min(signals)),
        "max": float(np.max(signals)),
        "mean": float(np.mean(signals)),
        "std": float(np.std(signals)),
        "p25": float(np.percentile(signals, 25)),
        "median": float(np.median(signals)),
        "p75": float(np.percentile(signals, 75)),
    }

    channel_stats = {}
    for c in range(num_channels):
        ch_data = signals[:, c, :]
        channel_stats[f"channel_{c+1}"] = {
            "min": float(np.min(ch_data)),
            "max": float(np.max(ch_data)),
            "mean": float(np.mean(ch_data)),
            "std": float(np.std(ch_data)),
        }

    all_passed = bool(
        shape_valid
        and dtype_valid
        and values_clean
        and label_ids_valid
        and is_balanced
        and meta_alignment
        and duration_valid
    )

    report = {
        "modality": "EEG",
        "dataset_path": str(path),
        "status": "PASSED" if all_passed else "FAILED",
        "all_checks_passed": all_passed,
        "signals_shape": signals_shape,
        "labels_shape": labels_shape,
        "signals_dtype": signals_dtype,
        "labels_dtype": labels_dtype,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "label_distribution": label_distribution,
        "is_balanced": is_balanced,
        "metadata_rows": len(metadata),
        "metadata_aligned_with_labels": meta_alignment,
        "sampling_rate_hz": sampling_rate_reported,
        "signal_duration_seconds": computed_duration,
        "amplitude_stats_overall": stats_overall,
        "amplitude_stats_per_channel": channel_stats,
    }
    return report


def validate_mri_dataset(
    mri_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Validate the synthetic Brain MRI-like dataset against project specifications.

    Checks:
    - Image count (expected: 800)
    - Image dimensions (expected: 128x128)
    - Image mode (expected: 'L' / grayscale) and pixel range [0, 255]
    - Missing or unreadable / corrupted files
    - Label distribution & consistency with metadata
    - Duplicate filenames
    """
    path = get_mri_dir(mri_dir)
    images_dir = path / "images"
    metadata = load_mri_metadata(path)

    # 1. Image count on disk
    disk_images = sorted(list(images_dir.glob("*.png")))
    total_images_disk = len(disk_images)
    disk_filenames = [p.name for p in disk_images]

    # 2. Duplicate filenames
    duplicate_names = [k for k, v in Counter(disk_filenames).items() if v > 1]
    has_duplicates = len(duplicate_names) > 0

    # 3. Metadata alignment
    meta_filenames = metadata["image_name"].tolist()
    meta_duplicates = [k for k, v in Counter(meta_filenames).items() if v > 1]
    missing_on_disk = set(meta_filenames) - set(disk_filenames)
    unlisted_on_disk = set(disk_filenames) - set(meta_filenames)

    # 4. File integrity, mode, size, and pixel range
    unreadable_files = []
    modes_found = set()
    sizes_found = set()
    min_pixels = []
    max_pixels = []

    for img_path in disk_images:
        try:
            with Image.open(img_path) as img:
                modes_found.add(img.mode)
                sizes_found.add(img.size)
                arr = np.array(img)
                min_pixels.append(int(arr.min()))
                max_pixels.append(int(arr.max()))
        except Exception as e:
            unreadable_files.append({"file": img_path.name, "error": str(e)})

    # 5. Label distribution
    label_distribution = metadata["label"].value_counts().to_dict()
    is_balanced = len(set(label_distribution.values())) == 1

    # Checks summary
    count_valid = total_images_disk == Config.MRI_TOTAL_SAMPLES and len(metadata) == Config.MRI_TOTAL_SAMPLES
    dimensions_valid = sizes_found == {(Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT)}
    mode_valid = modes_found == {"L"}
    no_corrupted = len(unreadable_files) == 0
    no_duplicates = (not has_duplicates) and (len(meta_duplicates) == 0)
    aligned = len(missing_on_disk) == 0 and len(unlisted_on_disk) == 0

    all_passed = bool(
        count_valid
        and dimensions_valid
        and mode_valid
        and no_corrupted
        and no_duplicates
        and aligned
        and is_balanced
    )

    report = {
        "modality": "MRI_like",
        "dataset_path": str(path),
        "status": "PASSED" if all_passed else "FAILED",
        "all_checks_passed": all_passed,
        "total_images_on_disk": total_images_disk,
        "metadata_rows": len(metadata),
        "unique_image_modes": list(modes_found),
        "unique_image_sizes": [list(s) for s in sizes_found],
        "pixel_range_overall": {
            "min": min(min_pixels) if min_pixels else None,
            "max": max(max_pixels) if max_pixels else None,
        },
        "unreadable_files_count": len(unreadable_files),
        "unreadable_files": unreadable_files,
        "duplicate_filenames_on_disk": duplicate_names,
        "missing_files_from_metadata": list(missing_on_disk),
        "label_distribution": label_distribution,
        "is_balanced": is_balanced,
    }
    return report


def run_full_validation(output_report_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Run full validation suite for both EEG and MRI modalities and save report."""
    Config.ensure_directories()
    eeg_report = validate_eeg_dataset()
    mri_report = validate_mri_dataset()

    full_report = {
        "project": "NeuroFusion",
        "milestone": "Project Initialization & Dataset Validation",
        "overall_status": "PASSED" if (eeg_report["all_checks_passed"] and mri_report["all_checks_passed"]) else "FAILED",
        "eeg_validation": eeg_report,
        "mri_validation": mri_report,
    }

    report_path = (
        Path(output_report_path)
        if output_report_path
        else Config.REPORTS_DIR / "dataset_validation_report.json"
    )
    def _json_default(obj):
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2, default=_json_default)

    return full_report


if __name__ == "__main__":
    report = run_full_validation()
    print("=" * 60)
    print(f"NEUROFUSION DATASET VALIDATION REPORT: {report['overall_status']}")
    print("=" * 60)
    print("EEG Status:", report["eeg_validation"]["status"])
    print("EEG Shape:", report["eeg_validation"]["signals_shape"])
    print("EEG Label Dist:", report["eeg_validation"]["label_distribution"])
    print("-" * 60)
    print("MRI Status:", report["mri_validation"]["status"])
    print("MRI Image Count:", report["mri_validation"]["total_images_on_disk"])
    print("MRI Modes:", report["mri_validation"]["unique_image_modes"])
    print("MRI Sizes:", report["mri_validation"]["unique_image_sizes"])
    print("MRI Label Dist:", report["mri_validation"]["label_distribution"])
    print("=" * 60)

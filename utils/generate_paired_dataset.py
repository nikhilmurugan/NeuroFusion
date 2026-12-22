"""
Controlled Paired Synthetic Multimodal Dataset Generator for NeuroFusion (Milestone 04).
Generates 600 simulated subjects with paired 4-channel EEG time-series and 128x128 grayscale MRI-like images
derived from a shared latent experimental state across three balanced classes:
- baseline_pattern (0): 200 subjects
- simulated_pattern_A (1): 200 subjects
- simulated_pattern_B (2): 200 subjects

Scientific Note:
This is a controlled synthetic proof-of-concept benchmark for multimodal adaptive fusion research.
It does not represent clinical patient records or biological diagnostic data.
"""

from pathlib import Path
import sys
from typing import Dict, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from config.config import Config


def generate_eeg_for_state(
    state_class: int,
    rng: np.random.RandomState,
    sampling_rate: int = Config.EEG_SAMPLING_RATE_HZ,
    time_points: int = Config.EEG_TIME_POINTS,
    num_channels: int = Config.EEG_NUM_CHANNELS,
) -> np.ndarray:
    """
    Generate 4-channel EEG time-series conditioned on shared latent state.
    Returns:
        np.ndarray of shape (4, 512), dtype float32
    """
    duration = time_points / sampling_rate  # 4.0 seconds
    t = np.linspace(0, duration, time_points, endpoint=False)
    eeg = np.zeros((num_channels, time_points), dtype=np.float32)

    # 1. Background 1/f-like pink noise baseline across all channels
    for ch in range(num_channels):
        white = rng.randn(time_points)
        # Approximate 1/f noise via cumulative sum smoothing
        pink = np.convolve(white, np.exp(-np.linspace(0, 3, 25)), mode="same")
        pink = (pink - pink.mean()) / (pink.std() + 1e-6) * 0.25
        eeg[ch] += pink.astype(np.float32)

    if state_class == 0:
        # Class 0: baseline_pattern -> Stable alpha rhythm (9-11 Hz)
        alpha_freq = rng.uniform(9.5, 10.5)
        phase_offset = rng.uniform(0, 2 * np.pi, size=num_channels)
        for ch in range(num_channels):
            alpha = 0.55 * np.sin(2 * np.pi * alpha_freq * t + phase_offset[ch])
            # Minor channel-specific noise
            noise = rng.normal(0, 0.12, size=time_points)
            eeg[ch] += (alpha + noise).astype(np.float32)

    elif state_class == 1:
        # Class 1: simulated_pattern_A -> Anterior focal theta bursts (5-7 Hz) on Ch 0 & 1
        theta_freq = rng.uniform(5.5, 6.8)
        burst_envelope = np.exp(-((t - rng.uniform(1.5, 2.5)) ** 2) / 0.5)  # Focal burst
        for ch in range(num_channels):
            if ch in [0, 1]:  # Anterior channels: strong theta burst + sharp transient
                theta = 0.95 * np.sin(2 * np.pi * theta_freq * t) * (0.6 + 0.8 * burst_envelope)
                # Sharp wave discharge component
                sharp = 0.40 * np.sin(2 * np.pi * 3 * theta_freq * t) * burst_envelope
                noise = rng.normal(0, 0.15, size=time_points)
                eeg[ch] += (theta + sharp + noise).astype(np.float32)
            else:  # Posterior channels: mild background alpha
                alpha = 0.35 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, np.pi))
                noise = rng.normal(0, 0.12, size=time_points)
                eeg[ch] += (alpha + noise).astype(np.float32)

    elif state_class == 2:
        # Class 2: simulated_pattern_B -> High-frequency beta bursts (18-24 Hz) across all channels
        beta_freq = rng.uniform(19.0, 23.0)
        for ch in range(num_channels):
            # Bilateral synchronous fast oscillation
            beta = 0.70 * np.sin(2 * np.pi * beta_freq * t + rng.uniform(-0.3, 0.3))
            # Harmonic component
            harmonic = 0.30 * np.sin(2 * np.pi * 2 * beta_freq * t)
            # High-frequency jitter
            jitter = rng.normal(0, 0.22, size=time_points)
            eeg[ch] += (beta + harmonic + jitter).astype(np.float32)

    return eeg


def generate_mri_for_state(
    state_class: int,
    rng: np.random.RandomState,
    width: int = Config.MRI_IMAGE_WIDTH,
    height: int = Config.MRI_IMAGE_HEIGHT,
) -> Image.Image:
    """
    Generate 128x128 grayscale MRI-like image conditioned on shared latent state.
    Returns:
        PIL.Image in mode 'L'
    """
    # 1. Base image background (dark)
    img_arr = np.zeros((height, width), dtype=np.float32)
    center_x, center_y = width // 2, height // 2

    # 2. Elliptical brain parenchyma
    y, x = np.ogrid[:height, :width]
    # Ellipse radii with slight inter-subject variance
    rx = 48.0 + rng.uniform(-1.5, 1.5)
    ry = 54.0 + rng.uniform(-1.5, 1.5)
    ellipse_dist = ((x - center_x) / rx) ** 2 + ((y - center_y) / ry) ** 2

    parenchyma_mask = ellipse_dist <= 1.0
    # Brain tissue intensity gradient
    img_arr[parenchyma_mask] = 110.0 + 25.0 * (1.0 - ellipse_dist[parenchyma_mask])

    # 3. Ventricles (bilateral lower-intensity central cavities)
    v_left_dist = ((x - (center_x - 10)) / 5.0) ** 2 + ((y - center_y) / 16.0) ** 2
    v_right_dist = ((x - (center_x + 10)) / 5.0) ** 2 + ((y - center_y) / 16.0) ** 2
    ventricle_mask = (v_left_dist <= 1.0) | (v_right_dist <= 1.0)
    img_arr[ventricle_mask] = 35.0 + rng.uniform(-3, 3)

    # 4. Modality-specific expression of shared latent class
    if state_class == 0:
        # Class 0: baseline_pattern -> Smooth baseline, no focal or peripheral lesions
        pass

    elif state_class == 1:
        # Class 1: simulated_pattern_A -> Anterior focal hyperintensity (aligned with frontal theta in EEG)
        # Position in anterior/frontal quadrant (e.g. x in [42, 54], y in [38, 50])
        lesion_x = center_x + rng.uniform(-14, -4)
        lesion_y = center_y + rng.uniform(-22, -10)
        lesion_r = rng.uniform(8.0, 12.0)
        lesion_dist = np.sqrt((x - lesion_x) ** 2 + (y - lesion_y) ** 2)
        lesion_mask = lesion_dist <= lesion_r
        # Hyperintense core with gaussian falloff
        intensity_boost = 95.0 * np.exp(-(lesion_dist ** 2) / (2 * (lesion_r / 1.8) ** 2))
        img_arr[lesion_mask] += intensity_boost[lesion_mask]

    elif state_class == 2:
        # Class 2: simulated_pattern_B -> Peripheral bilateral dural/cortical hyperintense rim
        # (aligned with diffuse high-frequency beta activity in EEG)
        rim_inner = 0.78
        rim_outer = 1.02
        rim_mask = (ellipse_dist >= rim_inner) & (ellipse_dist <= rim_outer)
        rim_intensity = 80.0 + 15.0 * rng.randn(*img_arr[rim_mask].shape)
        img_arr[rim_mask] += np.clip(rim_intensity, 40, 110)

    # 5. Add stochastic parenchymal noise
    noise = rng.normal(0, 4.0, (height, width))
    img_arr[parenchyma_mask] += noise[parenchyma_mask]

    # Clip to [0, 255] and convert to uint8 PIL Image
    img_arr = np.clip(img_arr, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(img_arr, mode="L")

    # Gentle Gaussian smoothing to produce natural anatomical-like textures
    img = img.filter(ImageFilter.GaussianBlur(radius=0.7))
    return img


def generate_paired_dataset(
    num_subjects: int = Config.PAIRED_TOTAL_SUBJECTS,
    seed: int = Config.SEED,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Generate and save the complete paired multimodal synthetic dataset.
    Returns:
        eeg_signals: (600, 4, 512)
        labels: (600,)
        metadata_df: DataFrame of subject records
    """
    Config.ensure_directories()
    rng = np.random.RandomState(seed)

    print("=" * 70)
    print("NEUROFUSION MILESTONE 04: PAIRED SYNTHETIC MULTIMODAL DATASET GENERATION")
    print("=" * 70)
    print(f"Total Subjects:       {num_subjects}")
    print(f"Number of Classes:    {Config.PAIRED_NUM_CLASSES}")
    print(f"Subjects per Class:   {num_subjects // Config.PAIRED_NUM_CLASSES}")
    print(f"EEG Specification:    {Config.EEG_NUM_CHANNELS} channels × {Config.EEG_TIME_POINTS} time-points @ {Config.EEG_SAMPLING_RATE_HZ} Hz")
    print(f"MRI Specification:    {Config.MRI_IMAGE_WIDTH} × {Config.MRI_IMAGE_HEIGHT} Grayscale")
    print(f"Target Directory:     {Config.PAIRED_DIR}")

    eeg_signals = np.zeros(
        (num_subjects, Config.EEG_NUM_CHANNELS, Config.EEG_TIME_POINTS),
        dtype=np.float32,
    )
    labels = np.zeros(num_subjects, dtype=np.int64)
    metadata_records = []

    subjects_per_class = num_subjects // Config.PAIRED_NUM_CLASSES
    sub_counter = 0

    for cls_idx in range(Config.PAIRED_NUM_CLASSES):
        cls_name = Config.PAIRED_CLASSES[cls_idx]
        print(f"  Generating Class {cls_idx} ('{cls_name}')... ({subjects_per_class} subjects)")

        for _ in range(subjects_per_class):
            sub_id = f"sub_{sub_counter + 1:04d}"
            mri_filename = f"{sub_id}_mri.png"

            # 1. Generate EEG signal conditioned on state
            eeg_sample = generate_eeg_for_state(cls_idx, rng)
            eeg_signals[sub_counter] = eeg_sample
            labels[sub_counter] = cls_idx

            # 2. Generate MRI-like image conditioned on shared state
            mri_img = generate_mri_for_state(cls_idx, rng)
            mri_save_path = Config.PAIRED_IMAGES_DIR / mri_filename
            mri_img.save(mri_save_path)

            # 3. Record subject metadata
            metadata_records.append({
                "subject_id": sub_id,
                "label": cls_idx,
                "label_name": cls_name,
                "eeg_sample_id": sub_counter,
                "mri_image_name": mri_filename,
                "eeg_channels": Config.EEG_NUM_CHANNELS,
                "eeg_time_points": Config.EEG_TIME_POINTS,
                "eeg_sampling_rate_hz": Config.EEG_SAMPLING_RATE_HZ,
                "mri_width": Config.MRI_IMAGE_WIDTH,
                "mri_height": Config.MRI_IMAGE_HEIGHT,
            })

            sub_counter += 1

    metadata_df = pd.DataFrame(metadata_records)

    # Save arrays and metadata
    np.save(Config.PAIRED_DIR / "eeg_signals.npy", eeg_signals)
    np.save(Config.PAIRED_DIR / "eeg_labels.npy", labels)
    metadata_df.to_csv(Config.PAIRED_DIR / "paired_metadata.csv", index=False)

    # Save README documentation inside datasets/paired_synthetic/
    readme_content = f"""# NeuroFusion Paired Synthetic Multimodal Dataset (Milestone 04)

## Overview
This directory contains a controlled paired synthetic dataset generated specifically for
evaluating the NeuroFusion **Adaptive Multimodal Feature Fusion** architecture.

> **CRITICAL SCIENTIFIC DISCLAIMER:**
> This is a synthetic proof-of-concept research benchmark designed for algorithmic experimentation.
> It does NOT represent human clinical patient records, anatomical scans, or biological diagnostics.

## Dataset Specifications
- **Total Simulated Subjects:** {num_subjects}
- **Shared Experimental Classes:** {Config.PAIRED_NUM_CLASSES}
  - `0: baseline_pattern` ({subjects_per_class} subjects) — Stable alpha rhythm & homogeneous parenchymal baseline.
  - `1: simulated_pattern_A` ({subjects_per_class} subjects) — Anterior focal theta bursts & anterior focal hyperintensity.
  - `2: simulated_pattern_B` ({subjects_per_class} subjects) — High-frequency beta bursts & peripheral cortical rim hyperintensity.
- **Modality 1: EEG Signals**
  - Shape: ({num_subjects}, {Config.EEG_NUM_CHANNELS}, {Config.EEG_TIME_POINTS})
  - Sampling Frequency: {Config.EEG_SAMPLING_RATE_HZ} Hz (4.0 seconds duration)
  - Data Type: float32
- **Modality 2: Brain MRI-like Images**
  - Resolution: {Config.MRI_IMAGE_WIDTH} × {Config.MRI_IMAGE_HEIGHT}
  - Mode: Grayscale (8-bit 'L')
  - Stored under: `mri_images/`
- **Pairing Guarantee:**
  - Every row in `paired_metadata.csv` associates one subject ID with exactly one EEG signal array index and one MRI image filename.

## Separation from Unimodal Datasets
This dataset is strictly isolated from the independent `EEG/` (720 samples) and `MRI_like/` (800 images) datasets.
Existing unimodal datasets remain untouched.
"""
    with open(Config.PAIRED_DIR / "README.md", "w", encoding="utf-8") as f:
        f.write(readme_content)

    print("\nDataset Generation Complete:")
    print(f"  Saved EEG Signals:   {Config.PAIRED_DIR / 'eeg_signals.npy'} (Shape: {eeg_signals.shape})")
    print(f"  Saved Shared Labels: {Config.PAIRED_DIR / 'eeg_labels.npy'} (Shape: {labels.shape})")
    print(f"  Saved MRI Images:    {Config.PAIRED_IMAGES_DIR} ({num_subjects} PNG files)")
    print(f"  Saved Metadata:      {Config.PAIRED_DIR / 'paired_metadata.csv'} ({len(metadata_df)} rows)")
    print(f"  Saved Documentation: {Config.PAIRED_DIR / 'README.md'}")
    print("=" * 70)

    return eeg_signals, labels, metadata_df


if __name__ == "__main__":
    generate_paired_dataset()

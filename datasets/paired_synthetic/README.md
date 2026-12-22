# NeuroFusion Paired Synthetic Multimodal Dataset (Milestone 04)

## Overview
This directory contains a controlled paired synthetic dataset generated specifically for
evaluating the NeuroFusion **Adaptive Multimodal Feature Fusion** architecture.

> **CRITICAL SCIENTIFIC DISCLAIMER:**
> This is a synthetic proof-of-concept research benchmark designed for algorithmic experimentation.
> It does NOT represent human clinical patient records, anatomical scans, or biological diagnostics.

## Dataset Specifications
- **Total Simulated Subjects:** 600
- **Shared Experimental Classes:** 3
  - `0: baseline_pattern` (200 subjects) — Stable alpha rhythm & homogeneous parenchymal baseline.
  - `1: simulated_pattern_A` (200 subjects) — Anterior focal theta bursts & anterior focal hyperintensity.
  - `2: simulated_pattern_B` (200 subjects) — High-frequency beta bursts & peripheral cortical rim hyperintensity.
- **Modality 1: EEG Signals**
  - Shape: (600, 4, 512)
  - Sampling Frequency: 128 Hz (4.0 seconds duration)
  - Data Type: float32
- **Modality 2: Brain MRI-like Images**
  - Resolution: 128 × 128
  - Mode: Grayscale (8-bit 'L')
  - Stored under: `mri_images/`
- **Pairing Guarantee:**
  - Every row in `paired_metadata.csv` associates one subject ID with exactly one EEG signal array index and one MRI image filename.

## Separation from Unimodal Datasets
This dataset is strictly isolated from the independent `EEG/` (720 samples) and `MRI_like/` (800 images) datasets.
Existing unimodal datasets remain untouched.

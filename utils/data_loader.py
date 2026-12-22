"""
Data loader utilities for NeuroFusion datasets.
Provides clean and safe data access with fallback mechanisms.
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from config.config import Config


def get_eeg_dir(base_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the EEG directory path."""
    if base_dir:
        p = Path(base_dir)
        if p.exists():
            return p
    if Config.EEG_DIR.exists() and (Config.EEG_DIR / "eeg_signals.npy").exists():
        return Config.EEG_DIR
    fallback = Config.PROJECT_ROOT / "datasets" / "NeuroFusion_Synthetic_Datasets" / "EEG"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"EEG directory could not be located at {Config.EEG_DIR} or {fallback}")


def get_mri_dir(base_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the MRI directory path."""
    if base_dir:
        p = Path(base_dir)
        if p.exists():
            return p
    if Config.MRI_DIR.exists() and (Config.MRI_DIR / "images").exists():
        return Config.MRI_DIR
    fallback = Config.PROJECT_ROOT / "datasets" / "NeuroFusion_Synthetic_Datasets" / "MRI_like"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"MRI directory could not be located at {Config.MRI_DIR} or {fallback}")


def load_eeg_dataset(
    eeg_dir: Optional[Union[str, Path]] = None
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Load EEG signals, labels, metadata, and preview data.

    Returns:
        signals: np.ndarray of shape (N, C, T) = (720, 4, 512), float32
        labels: np.ndarray of shape (N,) = (720,), int64
        metadata: pd.DataFrame with sample metadata
        preview: pd.DataFrame with sample preview readings
    """
    path = get_eeg_dir(eeg_dir)
    signals = np.load(path / "eeg_signals.npy")
    labels = np.load(path / "eeg_labels.npy")
    metadata = pd.read_csv(path / "eeg_metadata.csv")
    preview = pd.read_csv(path / "eeg_preview.csv")
    return signals, labels, metadata, preview


def load_mri_metadata(mri_dir: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load MRI metadata DataFrame."""
    path = get_mri_dir(mri_dir)
    return pd.read_csv(path / "mri_metadata.csv")


def load_mri_image(
    image_name: str, mri_dir: Optional[Union[str, Path]] = None
) -> Image.Image:
    """
    Load a single MRI image as a PIL Image in grayscale ('L') mode.

    Args:
        image_name: filename (e.g., 'normal_0000.png')
        mri_dir: optional MRI root directory
    """
    path = get_mri_dir(mri_dir) / "images" / image_name
    if not path.exists():
        raise FileNotFoundError(f"Image not found at {path}")
    return Image.open(path).convert("L")

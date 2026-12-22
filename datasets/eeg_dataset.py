"""
PyTorch Dataset and DataLoader implementations for NeuroFusion EEG modality.
"""

from pathlib import Path
import sys
from typing import Dict, Tuple, Optional, Any

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from config.config import Config
from utils.eeg_preprocessing import prepare_eeg_data


class EEGDataset(Dataset):
    """
    PyTorch Dataset wrapper for multi-channel EEG signals.
    
    Args:
        signals: np.ndarray of shape (N, channels, time_points)
        labels: np.ndarray of shape (N,)
        transform: Optional callable transform applied to each signal sample.
    """

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        transform: Optional[Any] = None,
    ):
        assert len(signals) == len(labels), "Signals and labels must have the same length"
        self.signals = torch.from_numpy(signals).float()
        self.labels = torch.from_numpy(labels).long()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        signal = self.signals[idx]  # Shape: (4, 512)
        label = self.labels[idx]    # Scalar LongTensor

        if self.transform is not None:
            signal = self.transform(signal)

        return signal, label


def get_eeg_dataloaders(
    batch_size: int = Config.EEG_BATCH_SIZE,
    seed: int = Config.SEED,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Construct stratified, normalized train, validation, and test PyTorch DataLoaders.

    Returns:
        train_loader, val_loader, test_loader, prep_data_dict
    """
    prep_data = prepare_eeg_data(save_artifacts=True, seed=seed)

    train_dataset = EEGDataset(prep_data["X_train"], prep_data["y_train"])
    val_dataset = EEGDataset(prep_data["X_val"], prep_data["y_val"])
    test_dataset = EEGDataset(prep_data["X_test"], prep_data["y_test"])

    # Generator for DataLoader reproducibility
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader, prep_data


if __name__ == "__main__":
    train_loader, val_loader, test_loader, prep = get_eeg_dataloaders()
    print("=" * 60)
    print("EEG DATALOADERS INITIALIZED")
    print("=" * 60)
    print(f"Train Batches: {len(train_loader)} (Total: {len(train_loader.dataset)} samples)")
    print(f"Val Batches:   {len(val_loader)} (Total: {len(val_loader.dataset)} samples)")
    print(f"Test Batches:  {len(test_loader)} (Total: {len(test_loader.dataset)} samples)")

    batch_x, batch_y = next(iter(train_loader))
    print(f"Sample Batch X shape: {batch_x.shape}, dtype: {batch_x.dtype}")
    print(f"Sample Batch Y shape: {batch_y.shape}, dtype: {batch_y.dtype}")
    print("=" * 60)

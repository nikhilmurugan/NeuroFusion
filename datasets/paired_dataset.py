"""
PyTorch Dataset and DataLoader implementations for NeuroFusion Paired Multimodal Data.
Yields synchronized pairs of (EEG tensor, MRI tensor, label, subject_id).
Supports training-only augmentations on MRI and leak-free normalization across both modalities.
"""

from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader

from config.config import Config
from utils.paired_data_validation import prepare_paired_data


class PairedMultimodalDataset(Dataset):
    """
    PyTorch Dataset yielding paired EEG and MRI tensors for each simulated subject.

    Args:
        eeg_signals: Normalized numpy array of shape (N, 4, 512)
        image_names: List of image filenames (e.g. 'sub_0001_mri.png')
        labels: 1D array of integer labels (0 to 2)
        subject_ids: List of subject IDs (e.g. 'sub_0001')
        images_dir: Directory where MRI images are stored
        mri_mean: Training set pixel mean for z-score normalization
        mri_std: Training set pixel standard deviation for z-score normalization
        augment_mri: Whether to apply stochastic spatial augmentations to MRI
    """

    def __init__(
        self,
        eeg_signals: np.ndarray,
        image_names: List[str],
        labels: Union[np.ndarray, List[int]],
        subject_ids: List[str],
        images_dir: Optional[Path] = None,
        mri_mean: float = 0.240063,
        mri_std: float = 0.248516,
        augment_mri: bool = False,
    ):
        assert len(eeg_signals) == len(image_names) == len(labels) == len(subject_ids), (
            "All modalities and metadata must have identical length"
        )
        self.eeg_signals = torch.from_numpy(eeg_signals).float()
        self.image_names = list(image_names)
        self.labels = np.array(labels, dtype=np.int64)
        self.subject_ids = list(subject_ids)
        self.images_dir = Path(images_dir) if images_dir is not None else Config.PAIRED_IMAGES_DIR
        self.mri_mean = float(mri_mean)
        self.mri_std = float(mri_std)
        self.augment_mri = augment_mri

    def __len__(self) -> int:
        return len(self.labels)

    def _apply_mri_augmentation(self, img: Image.Image) -> Image.Image:
        """Lightweight stochastic spatial augmentations for training MRI images."""
        if random.random() < 0.5:
            img = ImageOps.mirror(img)
        if random.random() < 0.4:
            angle = random.uniform(-8.0, 8.0)
            img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
        if random.random() < 0.3:
            dx = random.randint(-3, 3)
            dy = random.randint(-3, 3)
            img = img.transform(img.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR, fillcolor=0)
        return img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        # 1. EEG Tensor: (4, 512)
        eeg_tensor = self.eeg_signals[idx]

        # 2. MRI Tensor: (1, 128, 128)
        img_path = self.images_dir / self.image_names[idx]
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("L")
            if img.size != (Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT):
                img = img.resize((Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT), Image.BILINEAR)

            if self.augment_mri:
                img = self._apply_mri_augmentation(img)

            arr = np.array(img, dtype=np.float32) / 255.0

        arr = (arr - self.mri_mean) / self.mri_std
        mri_tensor = torch.from_numpy(arr).unsqueeze(0).float()

        # 3. Label & Subject ID
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        subject_id = self.subject_ids[idx]

        return eeg_tensor, mri_tensor, label_tensor, subject_id


def get_paired_dataloaders(
    batch_size: int = Config.FUSION_BATCH_SIZE,
    seed: int = Config.SEED,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Construct stratified, leak-free train, validation, and test PyTorch DataLoaders
    for paired multimodal data.
    """
    prep = prepare_paired_data(save_artifacts=True, seed=seed)
    mri_mean = prep["norm_stats"]["mri_pixel_mean"]
    mri_std = prep["norm_stats"]["mri_pixel_std"]

    train_dataset = PairedMultimodalDataset(
        eeg_signals=prep["X_eeg_train"],
        image_names=prep["train_df"]["mri_image_name"].tolist(),
        labels=prep["y_train"],
        subject_ids=prep["train_df"]["subject_id"].tolist(),
        images_dir=Config.PAIRED_IMAGES_DIR,
        mri_mean=mri_mean,
        mri_std=mri_std,
        augment_mri=True,  # Training augmentation only
    )

    val_dataset = PairedMultimodalDataset(
        eeg_signals=prep["X_eeg_val"],
        image_names=prep["val_df"]["mri_image_name"].tolist(),
        labels=prep["y_val"],
        subject_ids=prep["val_df"]["subject_id"].tolist(),
        images_dir=Config.PAIRED_IMAGES_DIR,
        mri_mean=mri_mean,
        mri_std=mri_std,
        augment_mri=False,
    )

    test_dataset = PairedMultimodalDataset(
        eeg_signals=prep["X_eeg_test"],
        image_names=prep["test_df"]["mri_image_name"].tolist(),
        labels=prep["y_test"],
        subject_ids=prep["test_df"]["subject_id"].tolist(),
        images_dir=Config.PAIRED_IMAGES_DIR,
        mri_mean=mri_mean,
        mri_std=mri_std,
        augment_mri=False,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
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

    return train_loader, val_loader, test_loader, prep


if __name__ == "__main__":
    tr_ld, va_ld, te_ld, p_data = get_paired_dataloaders()
    print("=" * 65)
    print("PAIRED MULTIMODAL DATALOADERS CREATED")
    print("=" * 65)
    print(f"Train batches: {len(tr_ld)} ({len(tr_ld.dataset)} subjects)")
    print(f"Val batches:   {len(va_ld)} ({len(va_ld.dataset)} subjects)")
    print(f"Test batches:  {len(te_ld)} ({len(te_ld.dataset)} subjects)")

    b_eeg, b_mri, b_y, b_sub = next(iter(tr_ld))
    print(f"Batch EEG Tensor: shape={list(b_eeg.shape)} | dtype={b_eeg.dtype}")
    print(f"Batch MRI Tensor: shape={list(b_mri.shape)} | dtype={b_mri.dtype}")
    print(f"Batch Label:      shape={list(b_y.shape)}   | values={b_y[:4].tolist()}")
    print(f"Batch Sample IDs: {b_sub[:4]}")
    print("=" * 65)

"""
PyTorch Dataset and DataLoader implementations for NeuroFusion Brain MRI modality.
Supports training-only data augmentations and leak-free pixel normalization.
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
from utils.mri_preprocessing import prepare_mri_data


class MRIDataset(Dataset):
    """
    PyTorch Dataset wrapper for synthetic grayscale 128x128 Brain MRI-like images.

    Args:
        image_names: List of image filenames (e.g. 'normal_0000.png')
        labels: 1D array of integer labels (0 to 3)
        images_dir: Directory where image files are stored
        pixel_mean: Training set pixel mean for z-score normalization
        pixel_std: Training set pixel standard deviation for z-score normalization
        augment: Whether to apply stochastic training augmentations
    """

    def __init__(
        self,
        image_names: List[str],
        labels: Union[np.ndarray, List[int]],
        images_dir: Optional[Path] = None,
        pixel_mean: float = 0.127721,
        pixel_std: float = 0.159294,
        augment: bool = False,
    ):
        assert len(image_names) == len(labels), "image_names and labels must have identical length"
        self.image_names = list(image_names)
        self.labels = np.array(labels, dtype=np.int64)
        self.images_dir = Path(images_dir) if images_dir is not None else Config.MRI_IMAGES_DIR
        self.pixel_mean = float(pixel_mean)
        self.pixel_std = float(pixel_std)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_names)

    def _apply_augmentation(self, img: Image.Image) -> Image.Image:
        """Apply lightweight stochastic spatial augmentations to training images."""
        # 1. Random horizontal flip (p = 0.5)
        if random.random() < 0.5:
            img = ImageOps.mirror(img)

        # 2. Random slight rotation between -10 and +10 degrees
        if random.random() < 0.5:
            angle = random.uniform(-10.0, 10.0)
            img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)

        # 3. Random slight translation (+/- 4 pixels in x and y)
        if random.random() < 0.3:
            dx = random.randint(-4, 4)
            dy = random.randint(-4, 4)
            # Affine translation: (1, 0, -dx, 0, 1, -dy)
            img = img.transform(
                img.size,
                Image.AFFINE,
                (1, 0, -dx, 0, 1, -dy),
                resample=Image.BILINEAR,
                fillcolor=0,
            )

        return img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.images_dir / self.image_names[idx]
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("L")
            if img.size != (Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT):
                img = img.resize(
                    (Config.MRI_IMAGE_WIDTH, Config.MRI_IMAGE_HEIGHT), Image.BILINEAR
                )

            # Apply training-only augmentation
            if self.augment:
                img = self._apply_augmentation(img)

            # Convert to float32 in [0.0, 1.0]
            arr = np.array(img, dtype=np.float32) / 255.0

        # Apply training-derived z-score normalization
        arr = (arr - self.pixel_mean) / self.pixel_std

        # Shape: (1, 128, 128)
        tensor = torch.from_numpy(arr).unsqueeze(0).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return tensor, label


def get_mri_dataloaders(
    batch_size: int = Config.MRI_BATCH_SIZE,
    seed: int = Config.SEED,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Construct stratified, leak-free train, validation, and test PyTorch DataLoaders.

    Returns:
        train_loader, val_loader, test_loader, prep_data_dict
    """
    prep_data = prepare_mri_data(save_artifacts=True, seed=seed)
    norm_mean = prep_data["norm_stats"]["mean"]
    norm_std = prep_data["norm_stats"]["std"]

    train_dataset = MRIDataset(
        image_names=prep_data["train_names"],
        labels=prep_data["train_labels"],
        images_dir=Config.MRI_IMAGES_DIR,
        pixel_mean=norm_mean,
        pixel_std=norm_std,
        augment=True,  # Training data augmentation
    )

    val_dataset = MRIDataset(
        image_names=prep_data["val_names"],
        labels=prep_data["val_labels"],
        images_dir=Config.MRI_IMAGES_DIR,
        pixel_mean=norm_mean,
        pixel_std=norm_std,
        augment=False,  # No augmentation on validation
    )

    test_dataset = MRIDataset(
        image_names=prep_data["test_names"],
        labels=prep_data["test_labels"],
        images_dir=Config.MRI_IMAGES_DIR,
        pixel_mean=norm_mean,
        pixel_std=norm_std,
        augment=False,  # No augmentation on holdout test
    )

    # Deterministic generator for shuffling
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

    return train_loader, val_loader, test_loader, prep_data


if __name__ == "__main__":
    train_ld, val_ld, test_ld, data = get_mri_dataloaders()
    print("=" * 65)
    print("MRI DATALOADERS CONSTRUCTED SUCCESSFULLY")
    print("=" * 65)
    print(f"Train loader batches: {len(train_ld)} ({len(train_ld.dataset)} samples)")
    print(f"Val loader batches:   {len(val_ld)} ({len(val_ld.dataset)} samples)")
    print(f"Test loader batches:  {len(test_ld)} ({len(test_ld.dataset)} samples)")

    batch_x, batch_y = next(iter(train_ld))
    print(f"Sample Batch Tensor X: shape={list(batch_x.shape)} | dtype={batch_x.dtype}")
    print(f"Sample Batch Tensor Y: shape={list(batch_y.shape)} | dtype={batch_y.dtype}")
    print(f"Batch min={batch_x.min():.3f}, max={batch_x.max():.3f}, mean={batch_x.mean():.3f}")
    print("=" * 65)

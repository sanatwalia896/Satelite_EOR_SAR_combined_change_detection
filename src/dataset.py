"""
Dataset and DataLoader utilities for EO-SAR change detection.
Reads GeoTIFF triplets (pre-event EO, post-event SAR, change mask).
Supports lazy loading, positive-biased patch sampling, and augmentation.
"""

import os
import random
from pathlib import Path

import numpy as np
import rasterio
import albumentations as A
import torch
from torch.utils.data import Dataset, DataLoader

# Label remap: {0,1} → no-change (0), {2,3} → change (1)
REMAP_TABLE = np.array([0, 0, 1, 1], dtype=np.uint8)

# ImageNet normalisation constants (applied to EO images)
EO_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
EO_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def remap_labels(mask: np.ndarray) -> np.ndarray:
    """Remap {0,1} → 0 (no-change), {2,3} → 1 (change)."""
    return REMAP_TABLE[np.clip(mask, 0, 3).astype(np.uint8)]


def load_tif(path: str) -> np.ndarray:
    """
    Load a GeoTIFF as a numpy array.
    Returns (H, W, C) for multi-band or (H, W) for single-band.
    """
    with rasterio.open(path) as src:
        data = src.read()   # (C, H, W)
    if data.shape[0] == 1:
        return data[0]              # (H, W)
    return data.transpose(1, 2, 0) # (H, W, C)


def preprocess_sar_numpy(sar: np.ndarray) -> np.ndarray:
    """
    Numpy-level SAR preprocessing: log transform → percentile clip → z-score.
    Applied before tensor conversion (CPU, once per patch).
    """
    sar = np.log1p(np.clip(sar.astype(np.float32), 0, None))
    p1, p99 = np.percentile(sar, 1), np.percentile(sar, 99)
    sar = np.clip(sar, p1, p99)
    sar = (sar - sar.mean()) / (sar.std() + 1e-8)
    return sar


class EOSARDataset(Dataset):
    """
    Lazy-loading patch dataset for EO-SAR binary change detection.

    Expects directory layout::

        split_dir/
        ├── pre-event/   *.tif   (RGB EO images)
        ├── post-event/  *.tif   (single-band SAR images)
        └── target/      *.tif   (change masks, values 0-3)

    Args:
        split_dir:       root of the split (train / val / test)
        patch_size:      spatial size of extracted patches (pixels)
        pos_ratio:       fraction of patches guaranteed to contain change
        augment:         apply random flips / rotations
        patches_per_img: virtual multiplier — number of patches per image
        min_pos_pixels:  minimum change pixels for a patch to count as positive
        pre_folder:      sub-folder name for EO images
        post_folder:     sub-folder name for SAR images
        target_folder:   sub-folder name for mask images
    """

    def __init__(
        self,
        split_dir:       str,
        patch_size:      int   = 256,
        pos_ratio:       float = 0.7,
        augment:         bool  = True,
        patches_per_img: int   = 8,
        min_pos_pixels:  int   = 50,
        pre_folder:      str   = 'pre-event',
        post_folder:     str   = 'post-event',
        target_folder:   str   = 'target',
    ):
        self.split_dir       = Path(split_dir)
        self.patch_size      = patch_size
        self.pos_ratio       = pos_ratio
        self.augment         = augment
        self.patches_per_img = patches_per_img
        self.min_pos_pixels  = min_pos_pixels

        pre_dir    = self.split_dir / pre_folder
        post_dir   = self.split_dir / post_folder
        target_dir = self.split_dir / target_folder

        self.samples = []
        for tif_file in sorted(pre_dir.glob('*.tif')):
            name = tif_file.name
            post_file   = post_dir   / name
            target_file = target_dir / name
            if post_file.exists() and target_file.exists():
                self.samples.append((str(tif_file), str(post_file), str(target_file)))

        print(f'   Found {len(self.samples)} image triplets in {split_dir}')
        if len(self.samples) == 0:
            raise FileNotFoundError(f'No matching .tif triplets found in {split_dir}')

        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05,
                                   rotate_limit=15, p=0.3),
            ], additional_targets={'sar': 'image', 'mask': 'mask'})
        else:
            self.transform = None

    def __len__(self) -> int:
        return len(self.samples) * self.patches_per_img

    def _extract_patch(self, eo, sar, mask):
        """Extract a random patch biased toward positive (change) regions."""
        H, W = mask.shape
        P    = self.patch_size

        # Pad if image is smaller than patch size
        if H < P or W < P:
            pad_h = max(0, P - H)
            pad_w = max(0, P - W)
            eo   = np.pad(eo,   ((0, pad_h), (0, pad_w), (0, 0)))
            sar  = np.pad(sar,  ((0, pad_h), (0, pad_w)))
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)))
            H, W = mask.shape

        pos_pixels  = np.argwhere(mask == 1)
        use_positive = len(pos_pixels) > 0 and random.random() < self.pos_ratio

        for _ in range(10):  # up to 10 attempts
            if use_positive:
                idx = random.randint(0, len(pos_pixels) - 1)
                cy, cx = pos_pixels[idx]
                r0 = int(np.clip(cy - P // 2, 0, H - P))
                c0 = int(np.clip(cx - P // 2, 0, W - P))
            else:
                r0 = random.randint(0, H - P)
                c0 = random.randint(0, W - P)

            m_patch = mask[r0:r0+P, c0:c0+P]
            if use_positive and m_patch.sum() < self.min_pos_pixels:
                continue
            break

        return (
            eo[r0:r0+P, c0:c0+P],
            sar[r0:r0+P, c0:c0+P],
            m_patch,
        )

    def __getitem__(self, idx: int):
        img_idx = idx % len(self.samples)
        pre_path, post_path, target_path = self.samples[img_idx]

        eo   = load_tif(pre_path).astype(np.float32)
        sar  = load_tif(post_path).astype(np.float32)
        mask = load_tif(target_path).astype(np.uint8)

        mask = remap_labels(mask)

        # EO: scale to [0,1] then ImageNet normalise
        if eo.max() > 1.0:
            eo = eo / 255.0
        eo = (eo - EO_MEAN) / EO_STD

        # SAR: log + clip + z-score
        sar = preprocess_sar_numpy(sar)

        eo_patch, sar_patch, mask_patch = self._extract_patch(eo, sar, mask)

        if self.transform is not None:
            aug = self.transform(
                image=eo_patch.astype(np.float32),
                sar=sar_patch.astype(np.float32),
                mask=mask_patch,
            )
            eo_patch   = aug['image']
            sar_patch  = aug['sar']
            mask_patch = aug['mask']

        eo_tensor   = torch.from_numpy(eo_patch.transpose(2, 0, 1)).float()  # (3,H,W)
        sar_tensor  = torch.from_numpy(sar_patch[None]).float()              # (1,H,W)
        mask_tensor = torch.from_numpy(mask_patch[None]).float()             # (1,H,W)

        return eo_tensor, sar_tensor, mask_tensor


def build_dataloaders(
    dataset_dir:     str,
    batch_size:      int   = 4,
    patch_size:      int   = 256,
    num_workers:     int   = 2,
    pos_patch_ratio: float = 0.7,
    min_pos_pixels:  int   = 50,
    pre_folder:      str   = 'pre-event',
    post_folder:     str   = 'post-event',
    target_folder:   str   = 'target',
):
    """
    Build train and validation DataLoaders.

    Args:
        dataset_dir: root directory containing train/ and val/ splits
        batch_size:  samples per batch
        patch_size:  spatial patch size
        num_workers: DataLoader worker processes
        pos_patch_ratio: fraction of training patches biased toward change
        min_pos_pixels:  minimum positive pixels for a valid positive patch
        pre_folder:  EO sub-folder name
        post_folder: SAR sub-folder name
        target_folder: mask sub-folder name

    Returns:
        (train_loader, val_loader)
    """
    common = dict(
        patch_size=patch_size,
        min_pos_pixels=min_pos_pixels,
        pre_folder=pre_folder,
        post_folder=post_folder,
        target_folder=target_folder,
    )

    train_ds = EOSARDataset(
        split_dir=os.path.join(dataset_dir, 'train'),
        pos_ratio=pos_patch_ratio,
        augment=True,
        patches_per_img=8,
        **common,
    )
    val_ds = EOSARDataset(
        split_dir=os.path.join(dataset_dir, 'val'),
        pos_ratio=0.5,
        augment=False,
        patches_per_img=4,
        **common,
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    train_loader = DataLoader(train_ds, shuffle=True,  drop_last=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, drop_last=False, **loader_kwargs)

    print(f'✅ DataLoaders ready | Train: {len(train_ds)} patches | Val: {len(val_ds)} patches')
    return train_loader, val_loader
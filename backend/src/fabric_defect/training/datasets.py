"""Dataset utilities for training the student and the patch classifier."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


class FabricImagesDataset(Dataset):
    """Flat folder of defect-free fabric images, used to train the student."""

    def __init__(self, root: str | Path, image_size: int = 256, augment: bool = True):
        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.files = list_images(self.root)
        if not self.files:
            raise RuntimeError(f"No images under {self.root}")
        # ImageNet stats
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.files)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        if np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
        if np.random.rand() < 0.5:
            img = img[::-1, :].copy()
        return img

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = cv2.imread(str(self.files[idx]), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read {self.files[idx]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        if self.augment:
            img = self._augment(img)
        x = img.astype(np.float32) / 255.0
        x = (x - self._mean) / self._std
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x)


class PatchClassificationDataset(Dataset):
    """Folder per class:  root/{class_name}/{image}.jpg"""

    def __init__(
        self,
        root: str | Path,
        class_names: tuple[str, ...],
        image_size: int = 64,
        augment: bool = True,
    ):
        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.class_names = list(class_names)
        self.class_to_idx = {n: i for i, n in enumerate(self.class_names)}

        self.samples: list[tuple[Path, int]] = []
        for cls in self.class_names:
            cdir = self.root / cls
            if not cdir.is_dir():
                continue
            for f in list_images(cdir):
                self.samples.append((f, self.class_to_idx[cls]))
        if not self.samples:
            raise RuntimeError(f"No labelled images under {self.root}")

        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        if np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
        if np.random.rand() < 0.5:
            img = img[::-1, :].copy()
        if np.random.rand() < 0.3:
            k = np.random.randint(0, 4)
            img = np.rot90(img, k=k).copy()
        return img

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        if self.augment:
            img = self._augment(img)
        x = img.astype(np.float32) / 255.0
        x = (x - self._mean) / self._std
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x), label

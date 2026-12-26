"""PathMNIST loading and conversion between datasets and model tensors."""

from pathlib import Path

import numpy as np
from medmnist import PathMNIST
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import transforms

CLASSES = (
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth_muscle",
    "normal_mucosa",
    "stroma",
    "tumor",
)
PADDING = 2  # 28x28 images are padded to 32x32, which halves cleanly three times


def _label_to_int(label: np.ndarray) -> int:
    return int(label[0])  # a named function, so that worker processes can pickle it


def load_dataset(data_dir: str, **kwargs) -> PathMNIST:
    """Training split of PathMNIST, downloaded on first use."""
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    return PathMNIST(split="train", root=data_dir, download=True, **kwargs)


def make_train_loader(data_dir: str, batch_size: int, num_workers: int) -> DataLoader:
    """Batches of 32x32 images in [-1, 1]. Tissue has no orientation, so both flips are safe."""
    transform = transforms.Compose(
        [
            transforms.Pad(PADDING, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ]
    )
    return DataLoader(
        load_dataset(data_dir, transform=transform, target_transform=_label_to_int),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )


def to_images(samples: Tensor) -> Tensor:
    """Model output in [-1, 1] at 32x32 -> images in [0, 1] at 28x28."""
    images = (samples.clamp(-1, 1) + 1) / 2
    return images[..., PADDING:-PADDING, PADDING:-PADDING]

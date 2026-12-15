"""Image and mask preprocessing and training-only augmentations."""

from __future__ import annotations

import random
from typing import Tuple

import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SegmentationTransform:
    """Resize, augment (train only), normalize, and convert image-mask pairs to tensors."""

    def __init__(
        self,
        image_size: int = 256,
        is_train: bool = False,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        self.image_size = int(image_size)
        self.is_train = bool(is_train)
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    def _apply_augmentations(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Horizontal flip
        if random.random() < 0.5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)

        # Vertical flip
        if random.random() < 0.5:
            image = cv2.flip(image, 0)
            mask = cv2.flip(mask, 0)

        # Small rotation (-15 to +15 degrees)
        if random.random() < 0.5:
            angle = random.uniform(-15.0, 15.0)
            h, w = image.shape[:2]
            matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            image = cv2.warpAffine(
                image,
                matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            mask = cv2.warpAffine(
                mask,
                matrix,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        # Safe brightness and contrast adjustment (image only)
        if random.random() < 0.5:
            alpha = random.uniform(0.85, 1.15)  # contrast
            beta = random.uniform(-15.0, 15.0)  # brightness
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return image, mask

    def __call__(
        self, image_rgb: np.ndarray, mask_binary: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform RGB uint8 image (H, W, 3) and binary mask (H, W) into tensors."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got shape {image_rgb.shape}")

        if mask_binary.ndim == 3:
            mask_binary = mask_binary[:, :, 0]

        # Resize image with bilinear interpolation and mask with nearest-neighbour
        image_resized = cv2.resize(
            image_rgb,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        mask_resized = cv2.resize(
            mask_binary.astype(np.uint8),
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        )

        # Ensure strict binary values {0, 1}
        mask_resized = (mask_resized > 0).astype(np.uint8)

        if self.is_train:
            image_resized, mask_resized = self._apply_augmentations(image_resized, mask_resized)

        # Normalize to [0, 1] then standardize channel-wise
        img_float = image_resized.astype(np.float32) / 255.0
        img_norm = (img_float - self.mean) / self.std

        # Convert HWC -> CHW
        img_tensor = torch.from_numpy(np.transpose(img_norm, (2, 0, 1)).copy()).float()
        mask_tensor = torch.from_numpy(mask_resized[None, :, :].copy()).float()

        return img_tensor, mask_tensor


def preprocess_image_only(
    image_rgb: np.ndarray,
    image_size: int = 256,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Preprocess an inference RGB image (H, W, 3) into a (1, 3, S, S) tensor."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {image_rgb.shape}")

    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    img_float = resized.astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    img_norm = (img_float - mean_arr) / std_arr
    tensor = torch.from_numpy(np.transpose(img_norm, (2, 0, 1)).copy()).float().unsqueeze(0)
    return tensor


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to uint8 RGB numpy array (H, W, 3)."""
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    arr = np.transpose(arr, (1, 2, 0))
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    arr = np.clip((arr * std_arr + mean_arr) * 255.0, 0, 255).astype(np.uint8)
    return arr

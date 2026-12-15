"""PyTorch Dataset for Kvasir-SEG polyp segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.transforms import SegmentationTransform
from src.utils.config import PROJECT_ROOT


class PolypSegmentationDataset(Dataset):
    """Dataset returning preprocessed (image_tensor, mask_tensor) pairs from a split manifest."""

    def __init__(
        self,
        manifest_or_csv: Union[str, Path, pd.DataFrame],
        split: Optional[str] = None,
        image_size: int = 256,
        is_train: bool = False,
        transform: Optional[SegmentationTransform] = None,
        return_meta: bool = False,
    ) -> None:
        if isinstance(manifest_or_csv, pd.DataFrame):
            df = manifest_or_csv.copy()
        else:
            csv_path = Path(manifest_or_csv)
            if not csv_path.is_absolute():
                csv_path = PROJECT_ROOT / csv_path
            if not csv_path.exists():
                raise FileNotFoundError(f"Split manifest not found: {csv_path}")
            df = pd.read_csv(csv_path)

        if split is not None:
            if "split" not in df.columns:
                raise ValueError("Manifest DataFrame must contain a 'split' column when split is specified.")
            df = df[df["split"] == split].reset_index(drop=True)

        if df.empty:
            raise ValueError(f"Dataset is empty for split={split!r}.")

        self.df = df.reset_index(drop=True)
        self.transform = transform or SegmentationTransform(image_size=image_size, is_train=is_train)
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = PROJECT_ROOT / str(row["image_path"])
        msk_path = PROJECT_ROOT / str(row["mask_path"])

        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise IOError(f"Failed to read image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        msk_raw = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
        if msk_raw is None:
            raise IOError(f"Failed to read mask: {msk_path}")
        msk_bin = (msk_raw > 127).astype(np.uint8)

        img_tensor, msk_tensor = self.transform(img_rgb, msk_bin)

        if self.return_meta:
            meta: Dict[str, object] = {
                "id": str(row["id"]),
                "image_path": str(img_path),
                "mask_path": str(msk_path),
                "orig_height": int(img_rgb.shape[0]),
                "orig_width": int(img_rgb.shape[1]),
            }
            return img_tensor, msk_tensor, meta

        return img_tensor, msk_tensor

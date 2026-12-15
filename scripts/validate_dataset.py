"""Validate Kvasir-SEG image-mask pairing, readability, binary masks, and size."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_dataset import IMAGE_EXTENSIONS, detect_dataset_folders
from src.utils.config import load_config, resolve_path
from src.utils.helpers import get_logger, save_json

logger = get_logger("polypvision.validate")


def binarize_mask(mask_array: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Convert a grayscale or RGB mask image into a binary mask {0, 1}."""
    if mask_array.ndim == 3:
        mask_gray = cv2.cvtColor(mask_array, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask_array
    return (mask_gray > threshold).astype(np.uint8)


def _folder_size_mb(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for root, _, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            if fp.is_file():
                total += fp.stat().st_size
    return total / (1024 * 1024)


def _index_by_stem(folder: Path) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    if not folder.exists():
        return mapping
    for file_path in sorted(folder.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            mapping[file_path.stem] = file_path
    return mapping


def validate_dataset(
    image_dir: Optional[Path] = None,
    mask_dir: Optional[Path] = None,
    min_valid_pairs: int = 1,
    save_report: bool = True,
) -> Dict[str, Any]:
    """Validate dataset pairing, image/mask readability, binary conversion, and size.

    Returns a detailed dictionary report and raises/marks invalid when incomplete.
    """
    cfg = load_config()
    ds = cfg["dataset"]
    raw_dir = resolve_path(ds["raw_dir"])
    processed_dir = resolve_path(ds["processed_dir"])
    max_size_mb = float(ds.get("max_dataset_size_mb", 1000))

    if image_dir is None or mask_dir is None:
        # Prefer raw extracted folders; fall back to processed folders if explicitly prepared
        detected_img, detected_mask = detect_dataset_folders(raw_dir / "extracted")
        if detected_img is None or detected_mask is None:
            proc_img = processed_dir / "images"
            proc_mask = processed_dir / "masks"
            if proc_img.exists() and proc_mask.exists():
                detected_img, detected_mask = proc_img, proc_mask
        image_dir = image_dir or detected_img
        mask_dir = mask_dir or detected_mask

    if image_dir is None or mask_dir is None or not image_dir.exists() or not mask_dir.exists():
        report = {
            "valid": False,
            "error": "Dataset directories not found. Run scripts/download_dataset.py first.",
            "image_dir": str(image_dir) if image_dir else None,
            "mask_dir": str(mask_dir) if mask_dir else None,
            "total_images": 0,
            "total_masks": 0,
            "valid_pairs": 0,
            "missing_masks": [],
            "orphan_masks": [],
            "corrupted_files": [],
            "dataset_size_mb": round(_folder_size_mb(raw_dir), 2),
        }
        if save_report:
            save_json(report, resolve_path(cfg["training"]["results_dir"]) / "dataset_report.json")
        return report

    images = _index_by_stem(image_dir)
    masks = _index_by_stem(mask_dir)

    missing_masks = sorted(set(images.keys()) - set(masks.keys()))
    orphan_masks = sorted(set(masks.keys()) - set(images.keys()))
    common_stems = sorted(set(images.keys()) & set(masks.keys()))

    valid_pairs: List[Tuple[str, Path, Path]] = []
    corrupted_files: List[str] = []
    empty_masks: List[str] = []

    for stem in common_stems:
        img_path = images[stem]
        msk_path = masks[stem]

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(msk_path), cv2.IMREAD_UNCHANGED)

        if img is None or img.size == 0:
            corrupted_files.append(str(img_path))
            continue
        if msk is None or msk.size == 0:
            corrupted_files.append(str(msk_path))
            continue

        binary = binarize_mask(msk)
        unique_vals = set(np.unique(binary).tolist())
        if not unique_vals.issubset({0, 1}):
            corrupted_files.append(str(msk_path))
            continue

        if int(binary.sum()) == 0:
            empty_masks.append(stem)

        valid_pairs.append((stem, img_path, msk_path))

    dataset_size_mb = round(_folder_size_mb(raw_dir), 2)
    within_limit = dataset_size_mb <= max_size_mb

    is_valid = (
        len(valid_pairs) >= min_valid_pairs
        and len(missing_masks) == 0
        and len(corrupted_files) == 0
        and within_limit
    )

    report = {
        "valid": bool(is_valid),
        "image_dir": str(image_dir),
        "mask_dir": str(mask_dir),
        "total_images": len(images),
        "total_masks": len(masks),
        "valid_pairs": len(valid_pairs),
        "missing_masks_count": len(missing_masks),
        "missing_masks": missing_masks[:50],
        "orphan_masks_count": len(orphan_masks),
        "orphan_masks": orphan_masks[:50],
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:50],
        "empty_masks_count": len(empty_masks),
        "dataset_size_mb": dataset_size_mb,
        "within_size_limit": within_limit,
    }

    if save_report:
        save_json(report, resolve_path(cfg["training"]["results_dir"]) / "dataset_report.json")

    return report


def print_report(report: Dict[str, Any]) -> None:
    """Print a structured dataset validation summary."""
    print("=" * 60)
    print("PolypVision AI - Dataset Preparation & Validation Report")
    print("=" * 60)
    print(f"Status:            {'VALID' if report['valid'] else 'INVALID'}")
    print(f"Image folder:      {report.get('image_dir')}")
    print(f"Mask folder:       {report.get('mask_dir')}")
    print(f"Total images:      {report.get('total_images')}")
    print(f"Total masks:       {report.get('total_masks')}")
    print(f"Valid pairs:       {report.get('valid_pairs')}")
    print(f"Missing masks:     {report.get('missing_masks_count', 0)}")
    print(f"Orphan masks:      {report.get('orphan_masks_count', 0)}")
    print(f"Corrupted files:   {report.get('corrupted_files_count', 0)}")
    print(f"Empty masks:       {report.get('empty_masks_count', 0)}")
    print(f"Raw dataset size:  {report.get('dataset_size_mb', 0):.2f} MB")
    if "error" in report:
        print(f"Error:             {report['error']}")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the Kvasir-SEG dataset.")
    parser.add_argument("--min-pairs", type=int, default=100, help="Minimum required valid pairs.")
    args = parser.parse_args()

    report = validate_dataset(min_valid_pairs=args.min_pairs, save_report=True)
    print_report(report)
    if not report["valid"]:
        print("Dataset validation failed. Please fix missing/corrupted files before proceeding.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Prepare Kvasir-SEG binary masks and reproducible 70/15/15 train/val/test splits."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_dataset import IMAGE_EXTENSIONS, download_and_extract
from scripts.validate_dataset import binarize_mask, print_report, validate_dataset
from src.utils.config import ensure_project_dirs, load_config, resolve_path
from src.utils.helpers import get_logger

logger = get_logger("polypvision.prepare")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_dataset(force_download: bool = False, force_reprocess: bool = False) -> pd.DataFrame:
    """Download (if needed), validate, binarize masks, and generate 70/15/15 split manifest."""
    cfg = load_config()
    ensure_project_dirs(cfg)
    ds = cfg["dataset"]
    seed = int(cfg["project"]["seed"])

    info = download_and_extract(force=force_download)
    raw_img_dir = Path(info["image_dir"])
    raw_msk_dir = Path(info["mask_dir"])

    report = validate_dataset(image_dir=raw_img_dir, mask_dir=raw_msk_dir, min_valid_pairs=100, save_report=True)
    print_report(report)
    if not report["valid"]:
        raise RuntimeError("Dataset validation failed. Cannot prepare invalid or incomplete dataset.")

    processed_dir = resolve_path(ds["processed_dir"])
    proc_img_dir = processed_dir / "images"
    proc_msk_dir = processed_dir / "masks"
    proc_img_dir.mkdir(parents=True, exist_ok=True)
    proc_msk_dir.mkdir(parents=True, exist_ok=True)

    splits_dir = resolve_path(ds["splits_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = resolve_path(ds["split_manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Index valid pairs
    img_map: Dict[str, Path] = {
        p.stem: p for p in sorted(raw_img_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    msk_map: Dict[str, Path] = {
        p.stem: p for p in sorted(raw_msk_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    stems = sorted(set(img_map.keys()) & set(msk_map.keys()))

    records: List[Dict[str, object]] = []
    seen_hashes: Dict[str, str] = {}

    for stem in tqdm(stems, desc="Preparing binary masks", unit="pair"):
        src_img = img_map[stem]
        src_msk = msk_map[stem]

        dst_img = proc_img_dir / src_img.name
        # Store prepared binary mask as lossless PNG (values 0 and 255 -> 0 and 1 when loaded)
        dst_msk = proc_msk_dir / f"{stem}.png"

        if force_reprocess or not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        if force_reprocess or not dst_msk.exists():
            raw_msk = cv2.imread(str(src_msk), cv2.IMREAD_UNCHANGED)
            if raw_msk is None:
                raise RuntimeError(f"Unreadable mask encountered during preparation: {src_msk}")
            binary_01 = binarize_mask(raw_msk)
            # Save as 0 / 255 single-channel PNG so visual inspection & lossless reloading both work cleanly
            cv2.imwrite(str(dst_msk), (binary_01 * 255).astype(np.uint8))

        img_hash = _file_sha256(src_img)
        group_id = seen_hashes.setdefault(img_hash, stem)

        # Compute polyp area ratio for stratified/balanced reporting
        msk_img = cv2.imread(str(dst_msk), cv2.IMREAD_GRAYSCALE)
        polyp_ratio = float(np.mean(msk_img > 127)) if msk_img is not None else 0.0

        records.append(
            {
                "id": stem,
                "image_path": dst_img.relative_to(PROJECT_ROOT).as_posix(),
                "mask_path": dst_msk.relative_to(PROJECT_ROOT).as_posix(),
                "image_hash": img_hash,
                "group_id": group_id,
                "polyp_ratio": round(polyp_ratio, 6),
            }
        )

    df = pd.DataFrame(records)

    # Group by unique image hash to prevent duplicate leakage across splits
    unique_groups = df.groupby("group_id", as_index=False)["polyp_ratio"].mean()
    # Create coarse quantile bins for stratification on polyp area
    try:
        bins = pd.qcut(unique_groups["polyp_ratio"], q=4, labels=False, duplicates="drop")
    except ValueError:
        bins = None

    train_ratio = float(ds["train_ratio"])
    val_ratio = float(ds["val_ratio"])
    test_ratio = float(ds["test_ratio"])
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    temp_ratio = val_ratio + test_ratio
    train_groups, temp_groups = train_test_split(
        unique_groups,
        test_size=temp_ratio,
        random_state=seed,
        stratify=bins,
    )

    val_share_of_temp = val_ratio / temp_ratio
    try:
        temp_bins = pd.qcut(temp_groups["polyp_ratio"], q=4, labels=False, duplicates="drop")
    except ValueError:
        temp_bins = None

    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=(1.0 - val_share_of_temp),
        random_state=seed,
        stratify=temp_bins,
    )

    split_lookup: Dict[str, str] = {}
    for gid in train_groups["group_id"]:
        split_lookup[str(gid)] = "train"
    for gid in val_groups["group_id"]:
        split_lookup[str(gid)] = "val"
    for gid in test_groups["group_id"]:
        split_lookup[str(gid)] = "test"

    df["split"] = df["group_id"].map(split_lookup)
    df = df.sort_values(["split", "id"]).reset_index(drop=True)

    df.to_csv(manifest_path, index=False)
    for split_name in ("train", "val", "test"):
        df[df["split"] == split_name].to_csv(splits_dir / f"{split_name}.csv", index=False)

    counts = df["split"].value_counts().to_dict()
    logger.info(
        "Dataset prepared successfully. Split counts: train=%s, val=%s, test=%s. Manifest: %s",
        counts.get("train", 0),
        counts.get("val", 0),
        counts.get("test", 0),
        manifest_path,
    )
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Kvasir-SEG masks and 70/15/15 splits.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-reprocess", action="store_true")
    args = parser.parse_args()

    try:
        df = prepare_dataset(
            force_download=args.force_download,
            force_reprocess=args.force_reprocess,
        )
        print("\nSplit summary:")
        print(df["split"].value_counts().to_string())
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

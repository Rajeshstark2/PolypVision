"""Segmentation evaluation metrics (Dice, IoU, Precision, Recall, Sensitivity, Specificity, HD95)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PolypSegmentationDataset
from src.evaluation.boundary import compute_boundary_metrics, compute_hd95
from src.models.unet import UNet
from src.utils.config import load_config, resolve_path
from src.utils.helpers import get_device, get_logger, save_json

logger = get_logger("polypvision.evaluate")


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    include_hd95: bool = True,
    include_boundary: bool = False,
    boundary_tolerance_px: int = 3,
) -> Dict[str, float]:
    """Calculate binary segmentation metrics for a single (pred, gt) mask pair."""
    pred = (pred_mask > 0).astype(np.uint8)
    gt = (gt_mask > 0).astype(np.uint8)

    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    tp = int(np.sum((pred == 1) & (gt == 1)))
    fp = int(np.sum((pred == 1) & (gt == 0)))
    fn = int(np.sum((pred == 0) & (gt == 1)))
    tn = int(np.sum((pred == 0) & (gt == 0)))

    # Edge-case safe metric definitions
    if (2 * tp + fp + fn) == 0:
        dice = 1.0
        iou = 1.0
    else:
        dice = (2.0 * tp) / (2.0 * tp + fp + fn)
        iou = tp / (tp + fp + fn)

    if (tp + fp) == 0:
        precision = 1.0 if fn == 0 else 0.0
    else:
        precision = tp / (tp + fp)

    if (tp + fn) == 0:
        recall = 1.0 if fp == 0 else 0.0
    else:
        recall = tp / (tp + fn)

    sensitivity = recall

    if (tn + fp) == 0:
        specificity = 1.0
    else:
        specificity = tn / (tn + fp)

    metrics: Dict[str, float] = {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
    }
    if include_boundary:
        b_metrics = compute_boundary_metrics(pred, gt, tolerance_px=boundary_tolerance_px)
        metrics["boundary_precision"] = b_metrics["boundary_precision"]
        metrics["boundary_recall"] = b_metrics["boundary_recall"]
        metrics["boundary_f1"] = b_metrics["boundary_f1"]
        if include_hd95:
            metrics["hd95"] = b_metrics["hd95"]
    elif include_hd95:
        metrics["hd95"] = compute_hd95(pred, gt)
    return metrics


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
) -> tuple[UNet, Dict[str, Any]]:
    """Load and validate a trained U-Net checkpoint from disk."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    device = device or get_device()
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint format at {ckpt_path}. Expected dict containing 'model_state_dict'."
        )

    model_cfg = checkpoint.get("model_config", {})
    model = UNet(
        in_channels=int(model_cfg.get("in_channels", 3)),
        out_channels=int(model_cfg.get("out_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 32)),
        bilinear=bool(model_cfg.get("bilinear", True)),
        dropout_rate=float(model_cfg.get("dropout_rate", 0.15)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def summarize_metrics(per_image_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute mean and standard deviation across all per-image metrics."""
    metric_cols = [
        "dice",
        "iou",
        "precision",
        "recall",
        "sensitivity",
        "specificity",
        "boundary_f1",
        "boundary_precision",
        "boundary_recall",
        "hd95",
    ]
    summary: Dict[str, Any] = {"num_images": int(len(per_image_df))}
    for col in metric_cols:
        if col in per_image_df.columns:
            vals = per_image_df[col].to_numpy(dtype=np.float64)
            valid = vals[~np.isnan(vals)]
            summary[f"{col}_mean"] = float(np.mean(valid)) if len(valid) > 0 else float("nan")
            summary[f"{col}_std"] = float(np.std(valid)) if len(valid) > 0 else float("nan")
    return summary


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split: str = "test",
    threshold: float = 0.5,
    save_prefix: Optional[str] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate a saved model checkpoint on a dataset split at original mask resolution."""
    cfg = load_config()
    device = get_device()
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device=device)

    image_size = int(checkpoint.get("image_size", cfg["dataset"]["image_size"]))
    manifest_path = resolve_path(cfg["dataset"]["split_manifest"])

    dataset = PolypSegmentationDataset(
        manifest_or_csv=manifest_path,
        split=split,
        image_size=image_size,
        is_train=False,
        return_meta=True,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    rows: List[Dict[str, Any]] = []
    for images, _, meta in loader:
        images = images.to(device)
        probs = model.predict_proba(images)[0, 0].cpu().numpy()

        gt_path = Path(meta["mask_path"][0])
        gt_raw = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        if gt_raw is None:
            raise IOError(f"Unreadable ground truth mask during evaluation: {gt_path}")
        gt_bin = (gt_raw > 127).astype(np.uint8)

        # Resize probability map to exact original ground-truth resolution
        h, w = gt_bin.shape
        probs_orig = cv2.resize(probs.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        pred_bin = (probs_orig >= threshold).astype(np.uint8)

        m = compute_segmentation_metrics(
            pred_bin,
            gt_bin,
            include_hd95=True,
            include_boundary=True,
            boundary_tolerance_px=3,
        )
        rows.append(
            {
                "id": str(meta["id"][0]),
                "width": int(w),
                "height": int(h),
                "gt_polyp_pct": round(float(np.mean(gt_bin) * 100.0), 3),
                "pred_polyp_pct": round(float(np.mean(pred_bin) * 100.0), 3),
                **m,
            }
        )

    per_image_df = pd.DataFrame(rows)
    summary = summarize_metrics(per_image_df)
    summary["split"] = split
    summary["threshold"] = float(threshold)
    summary["checkpoint_path"] = str(checkpoint_path)
    summary["loss_function"] = checkpoint.get("loss_function", "unknown")
    summary["experiment_name"] = checkpoint.get("experiment_name", Path(checkpoint_path).stem)

    eval_dir = resolve_path(output_dir or cfg["training"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    prefix = save_prefix or f"{summary['experiment_name']}_{split}"

    csv_path = eval_dir / f"{prefix}_per_image.csv"
    json_path = eval_dir / f"{prefix}_summary.json"
    per_image_df.to_csv(csv_path, index=False)
    save_json(summary, json_path)

    logger.info(
        "Evaluation (%s, n=%d): Dice=%.4f±%.4f, IoU=%.4f±%.4f, Prec=%.4f, Rec=%.4f, Spec=%.4f, HD95=%.2f",
        split,
        summary["num_images"],
        summary["dice_mean"],
        summary["dice_std"],
        summary["iou_mean"],
        summary["iou_std"],
        summary["precision_mean"],
        summary["recall_mean"],
        summary["specificity_mean"],
        summary.get("hd95_mean", float("nan")),
    )

    return {
        "summary": summary,
        "per_image": per_image_df,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained PolypVision U-Net checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--prefix", type=str, default=None)
    args = parser.parse_args()

    try:
        res = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            split=args.split,
            threshold=args.threshold,
            save_prefix=args.prefix,
        )
        s = res["summary"]
        print("\nEvaluation Summary:")
        print(f"  Split:       {s['split']} ({s['num_images']} images)")
        print(f"  Dice:        {s['dice_mean']:.4f} ± {s['dice_std']:.4f}")
        print(f"  IoU:         {s['iou_mean']:.4f} ± {s['iou_std']:.4f}")
        print(f"  Precision:   {s['precision_mean']:.4f} ± {s['precision_std']:.4f}")
        print(f"  Recall/Sens: {s['recall_mean']:.4f} ± {s['recall_std']:.4f}")
        print(f"  Specificity: {s['specificity_mean']:.4f} ± {s['specificity_std']:.4f}")
        print(f"  HD95 (px):   {s['hd95_mean']:.2f} ± {s['hd95_std']:.2f}")
        print(f"  Saved CSV:   {res['csv_path']}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

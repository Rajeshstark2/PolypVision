"""Boundary quality metrics (HD95, Boundary F1, Boundary Precision/Recall) and error overlays."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def extract_binary_border(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel interior boundary from a binary mask {0, 1}."""
    m = mask.astype(bool)
    if not m.any():
        return m
    border = m ^ binary_erosion(m, border_value=0)
    return border if border.any() else m


def compute_hd95(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """Compute 95th percentile Hausdorff Distance (in pixels) between binary masks.

    Edge cases:
    - Both masks empty -> 0.0
    - Only one mask empty -> float('nan')
    """
    pred = pred_bin.astype(bool)
    gt = gt_bin.astype(bool)

    pred_any = bool(pred.any())
    gt_any = bool(gt.any())
    if not pred_any and not gt_any:
        return 0.0
    if pred_any != gt_any:
        return float("nan")

    pred_border = extract_binary_border(pred)
    gt_border = extract_binary_border(gt)

    dt_gt = distance_transform_edt(~gt_border)
    dt_pred = distance_transform_edt(~pred_border)

    dist_pred_to_gt = dt_gt[pred_border]
    dist_gt_to_pred = dt_pred[gt_border]
    all_distances = np.concatenate([dist_pred_to_gt, dist_gt_to_pred])
    return float(np.percentile(all_distances, 95))


def compute_boundary_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tolerance_px: int = 3,
) -> Dict[str, float]:
    """Compute Boundary Precision, Boundary Recall, Boundary F1, and HD95.

    A predicted boundary pixel matches ground truth if its Euclidean distance to the
    nearest ground-truth boundary pixel is <= tolerance_px (and vice versa for recall).
    """
    if tolerance_px < 0:
        raise ValueError("tolerance_px must be non-negative.")

    pred = (pred_mask > 0).astype(bool)
    gt = (gt_mask > 0).astype(bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    pred_any = bool(pred.any())
    gt_any = bool(gt.any())

    if not pred_any and not gt_any:
        return {
            "boundary_precision": 1.0,
            "boundary_recall": 1.0,
            "boundary_f1": 1.0,
            "hd95": 0.0,
            "boundary_tolerance_px": float(tolerance_px),
        }
    if pred_any != gt_any:
        return {
            "boundary_precision": 0.0,
            "boundary_recall": 0.0,
            "boundary_f1": 0.0,
            "hd95": float("nan"),
            "boundary_tolerance_px": float(tolerance_px),
        }

    pred_border = extract_binary_border(pred)
    gt_border = extract_binary_border(gt)

    dt_gt = distance_transform_edt(~gt_border)
    dt_pred = distance_transform_edt(~pred_border)

    pred_matched = int(np.sum(dt_gt[pred_border] <= tolerance_px))
    gt_matched = int(np.sum(dt_pred[gt_border] <= tolerance_px))

    n_pred = int(np.sum(pred_border))
    n_gt = int(np.sum(gt_border))

    b_prec = pred_matched / max(1, n_pred)
    b_rec = gt_matched / max(1, n_gt)
    if (b_prec + b_rec) == 0.0:
        b_f1 = 0.0
    else:
        b_f1 = (2.0 * b_prec * b_rec) / (b_prec + b_rec)

    dist_pred_to_gt = dt_gt[pred_border]
    dist_gt_to_pred = dt_pred[gt_border]
    hd95 = float(np.percentile(np.concatenate([dist_pred_to_gt, dist_gt_to_pred]), 95))

    return {
        "boundary_precision": float(b_prec),
        "boundary_recall": float(b_rec),
        "boundary_f1": float(b_f1),
        "hd95": hd95,
        "boundary_tolerance_px": float(tolerance_px),
    }


def compute_region_error_counts(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> Dict[str, int]:
    """Return pixel counts for Correct Overlap (TP), Missed GT (FN), and Extra Prediction (FP)."""
    pred = pred_mask > 0
    gt = gt_mask > 0
    return {
        "tp_pixels": int(np.sum(pred & gt)),
        "fn_pixels": int(np.sum((~pred) & gt)),
        "fp_pixels": int(np.sum(pred & (~gt))),
        "tn_pixels": int(np.sum((~pred) & (~gt))),
    }


def render_boundary_error_overlay(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    alpha: float = 0.50,
    tp_color: Tuple[int, int, int] = (22, 163, 74),    # Correct overlap (Green)
    fn_color: Tuple[int, int, int] = (217, 119, 6),    # Missed ground truth (Amber)
    fp_color: Tuple[int, int, int] = (220, 38, 38),    # Extra predicted region (Crimson)
) -> np.ndarray:
    """Render a deterministic comparison overlay encoding TP, missed GT (FN), and extra prediction (FP).

    Also draws crisp contours for ground truth (amber) and prediction (crimson/white) to highlight
    boundary alignment errors without claiming to be a separate AI prediction.
    """
    if image_rgb.shape[:2] != pred_mask.shape[:2] or image_rgb.shape[:2] != gt_mask.shape[:2]:
        raise ValueError("Image, prediction mask, and ground-truth mask must share identical HxW.")

    pred = pred_mask > 0
    gt = gt_mask > 0
    tp = pred & gt
    fn = (~pred) & gt
    fp = pred & (~gt)

    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = image_rgb.astype(np.float32).copy()

    for mask_region, color in ((tp, tp_color), (fn, fn_color), (fp, fp_color)):
        if np.any(mask_region):
            c_arr = np.array(color, dtype=np.float32)
            out[mask_region] = (1.0 - alpha) * out[mask_region] + alpha * c_arr

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    gt_contours, _ = cv2.findContours((gt.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pred_contours, _ = cv2.findContours((pred.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if gt_contours:
        cv2.drawContours(out_u8, gt_contours, -1, (253, 224, 71), thickness=2, lineType=cv2.LINE_AA)
    if pred_contours:
        cv2.drawContours(out_u8, pred_contours, -1, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)

    return out_u8

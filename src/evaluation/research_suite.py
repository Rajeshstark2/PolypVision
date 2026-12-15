"""Research evaluation suite: small-polyp stratification, controlled robustness, and external datasets."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from scripts.download_dataset import IMAGE_EXTENSIONS, detect_dataset_folders
from scripts.validate_dataset import binarize_mask
from src.data.transforms import preprocess_image_only
from src.training.evaluate import compute_segmentation_metrics, load_model_from_checkpoint
from src.utils.config import PROJECT_ROOT, load_config, resolve_path
from src.utils.helpers import get_device, save_json


# -----------------------------------------------------------------------------
# Part 6 — Small-Polyp Analysis (strictly grouped by ground-truth mask area)
# -----------------------------------------------------------------------------
def categorize_polyp_size(
    gt_polyp_pct: float,
    small_max_pct: float = 5.0,
    medium_max_pct: float = 20.0,
) -> str:
    """Assign Small / Medium / Large size label using ground-truth polyp area percentage."""
    if gt_polyp_pct < small_max_pct:
        return "Small"
    if gt_polyp_pct <= medium_max_pct:
        return "Medium"
    return "Large"


def compute_small_polyp_breakdown(
    per_image_df: pd.DataFrame,
    small_max_pct: float = 5.0,
    medium_max_pct: float = 20.0,
) -> List[Dict[str, Any]]:
    """Aggregate evaluation metrics by ground-truth polyp size category."""
    if small_max_pct <= 0 or medium_max_pct <= small_max_pct:
        raise ValueError("Thresholds must satisfy 0 < small_max_pct < medium_max_pct.")
    if "gt_polyp_pct" not in per_image_df.columns:
        raise ValueError("per_image_df must include 'gt_polyp_pct' from ground-truth annotations.")

    df = per_image_df.copy()
    df["size_group"] = df["gt_polyp_pct"].apply(
        lambda pct: categorize_polyp_size(float(pct), small_max_pct, medium_max_pct)
    )

    groups_order = [
        ("Small", f"< {small_max_pct:.1f}% GT area"),
        ("Medium", f"{small_max_pct:.1f}% – {medium_max_pct:.1f}% GT area"),
        ("Large", f"> {medium_max_pct:.1f}% GT area"),
    ]

    rows: List[Dict[str, Any]] = []
    for group_name, rule_desc in groups_order:
        sub = df[df["size_group"] == group_name]
        if sub.empty:
            rows.append(
                {
                    "group": group_name,
                    "rule": rule_desc,
                    "count": 0,
                    "dice_mean": None,
                    "dice_std": None,
                    "iou_mean": None,
                    "iou_std": None,
                    "precision_mean": None,
                    "recall_mean": None,
                    "boundary_f1_mean": None,
                    "hd95_mean": None,
                }
            )
            continue

        def _stat(col: str) -> Tuple[Optional[float], Optional[float]]:
            if col not in sub.columns:
                return None, None
            arr = sub[col].to_numpy(dtype=np.float64)
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return None, None
            return float(np.mean(valid)), float(np.std(valid))

        dice_m, dice_s = _stat("dice")
        iou_m, iou_s = _stat("iou")
        prec_m, _ = _stat("precision")
        rec_m, _ = _stat("recall")
        bf1_m, _ = _stat("boundary_f1")
        hd_m, _ = _stat("hd95")

        rows.append(
            {
                "group": group_name,
                "rule": rule_desc,
                "count": int(len(sub)),
                "dice_mean": dice_m,
                "dice_std": dice_s,
                "iou_mean": iou_m,
                "iou_std": iou_s,
                "precision_mean": prec_m,
                "recall_mean": rec_m,
                "boundary_f1_mean": bf1_m,
                "hd95_mean": hd_m,
            }
        )
    return rows


# -----------------------------------------------------------------------------
# Part 7 — Controlled Test-Time Robustness Testing (on in-memory copies only)
# -----------------------------------------------------------------------------
def apply_perturbation(image_rgb: np.ndarray, ptype: str, strength: float) -> np.ndarray:
    """Return a perturbed copy of an RGB uint8 image without modifying the original."""
    img = image_rgb.copy()
    if ptype == "clean":
        return img
    if ptype == "brightness":
        shifted = img.astype(np.float32) + float(strength)
        return np.clip(shifted, 0, 255).astype(np.uint8)
    if ptype == "contrast":
        # Scale around channel mean 127.5 for standard contrast adjustment
        scaled = (img.astype(np.float32) - 127.5) * float(strength) + 127.5
        return np.clip(scaled, 0, 255).astype(np.uint8)
    if ptype == "gaussian_noise":
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, float(strength), size=img.shape).astype(np.float32)
        noisy = img.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if ptype == "gaussian_blur":
        k = max(3, int(round(strength)))
        if k % 2 == 0:
            k += 1
        return cv2.GaussianBlur(img, (k, k), sigmaX=0)
    raise ValueError(f"Unsupported perturbation type: {ptype!r}")


DEFAULT_ROBUSTNESS_GRID: List[Tuple[str, str, List[float]]] = [
    ("brightness", "Brightness Shift (px)", [-40.0, -20.0, 20.0, 40.0]),
    ("contrast", "Contrast Scale (x)", [0.6, 0.8, 1.2, 1.4]),
    ("gaussian_noise", "Gaussian Noise (sigma)", [10.0, 20.0, 30.0]),
    ("gaussian_blur", "Gaussian Blur (kernel)", [3.0, 5.0, 7.0]),
]


@torch.no_grad()
def run_robustness_suite(
    checkpoint_path: str | Path,
    split: str = "test",
    threshold: float = 0.5,
    max_images: int = 40,
    perturbation_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate a checkpoint under synthetic test-time perturbations without overwriting dataset files."""
    if split not in ("test", "val"):
        raise ValueError("Robustness testing is restricted to 'test' or 'val' splits.")

    cfg = load_config()
    device = get_device()
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device=device)
    image_size = int(ckpt.get("image_size", cfg["dataset"]["image_size"]))

    manifest_path = resolve_path(cfg["dataset"]["split_manifest"])
    df = pd.read_csv(manifest_path)
    df = df[df["split"] == split].reset_index(drop=True)
    if max_images > 0:
        df = df.iloc[: min(int(max_images), len(df))]

    # Load clean RGB + GT pairs into memory once (read-only)
    samples: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for _, row in df.iterrows():
        img_bgr = cv2.imread(str(PROJECT_ROOT / str(row["image_path"])), cv2.IMREAD_COLOR)
        msk_raw = cv2.imread(str(PROJECT_ROOT / str(row["mask_path"])), cv2.IMREAD_GRAYSCALE)
        if img_bgr is None or msk_raw is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gt_bin = (msk_raw > 127).astype(np.uint8)
        samples.append((str(row["id"]), img_rgb, gt_bin))

    if not samples:
        raise RuntimeError("No readable images found for robustness evaluation.")

    def _eval_condition(ptype: str, strength: float) -> Dict[str, Any]:
        dices: List[float] = []
        ious: List[float] = []
        bf1s: List[float] = []
        for _, orig_rgb, gt_bin in samples:
            mod_rgb = apply_perturbation(orig_rgb, ptype, strength)
            tensor = preprocess_image_only(mod_rgb, image_size=image_size).to(device)
            probs = model.predict_proba(tensor)[0, 0].cpu().numpy()
            h, w = gt_bin.shape
            probs_orig = cv2.resize(probs.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            pred_bin = (probs_orig >= threshold).astype(np.uint8)
            m = compute_segmentation_metrics(pred_bin, gt_bin, include_hd95=False, include_boundary=True)
            dices.append(m["dice"])
            ious.append(m["iou"])
            bf1s.append(m["boundary_f1"])
        return {
            "dice_mean": float(np.mean(dices)),
            "dice_std": float(np.std(dices)),
            "iou_mean": float(np.mean(ious)),
            "boundary_f1_mean": float(np.mean(bf1s)),
        }

    t0 = time.perf_counter()
    baseline = _eval_condition("clean", 0.0)

    selected_types = set(perturbation_types) if perturbation_types else None
    results: List[Dict[str, Any]] = [
        {
            "perturbation": "clean",
            "label": "Clean Baseline",
            "strength": 0.0,
            "dice_mean": round(baseline["dice_mean"], 4),
            "dice_std": round(baseline["dice_std"], 4),
            "iou_mean": round(baseline["iou_mean"], 4),
            "boundary_f1_mean": round(baseline["boundary_f1_mean"], 4),
            "dice_delta": 0.0,
        }
    ]

    for ptype, label, strengths in DEFAULT_ROBUSTNESS_GRID:
        if selected_types is not None and ptype not in selected_types:
            continue
        for s in strengths:
            metrics = _eval_condition(ptype, s)
            results.append(
                {
                    "perturbation": ptype,
                    "label": label,
                    "strength": float(s),
                    "dice_mean": round(metrics["dice_mean"], 4),
                    "dice_std": round(metrics["dice_std"], 4),
                    "iou_mean": round(metrics["iou_mean"], 4),
                    "boundary_f1_mean": round(metrics["boundary_f1_mean"], 4),
                    "dice_delta": round(metrics["dice_mean"] - baseline["dice_mean"], 4),
                }
            )

    duration_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "checkpoint_path": str(checkpoint_path),
        "experiment_name": ckpt.get("experiment_name", Path(checkpoint_path).stem),
        "loss_function": ckpt.get("loss_function", "unknown"),
        "split": split,
        "threshold": float(threshold),
        "num_images": len(samples),
        "duration_sec": duration_sec,
        "synthetic_disclaimer": (
            "Synthetic image perturbations test sensitivity under controlled corruptions; "
            "they do not substitute for prospective multi-center clinical validation."
        ),
        "baseline": {k: round(v, 4) for k, v in baseline.items()},
        "results": results,
    }

    eval_dir = resolve_path(cfg["training"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    save_json(payload, eval_dir / f"{payload['experiment_name']}_{split}_robustness.json")
    return payload


# -----------------------------------------------------------------------------
# Part 10 — External Generalization Evaluation (User-Supplied Local Dataset)
# -----------------------------------------------------------------------------
@torch.no_grad()
def evaluate_external_dataset(
    checkpoint_path: str | Path,
    dataset_dir: str | Path,
    dataset_name: str = "External Dataset",
    threshold: float = 0.5,
    max_images: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a trained checkpoint on a user-supplied external polyp dataset (e.g. CVC-ClinicDB).

    Never downloads data automatically and never adds external images to Kvasir-SEG splits.
    """
    ext_root = Path(dataset_dir)
    if not ext_root.exists() or not ext_root.is_dir():
        raise FileNotFoundError(f"External dataset directory does not exist: {ext_root}")

    img_dir, msk_dir = detect_dataset_folders(ext_root)
    if img_dir is None or msk_dir is None:
        # Check direct Original / Ground Truth or images / masks subfolders even with <10 files
        for img_cand in ("images", "Original", "Images", "img"):
            for msk_cand in ("masks", "Ground Truth", "Masks", "gt"):
                p_i = ext_root / img_cand
                p_m = ext_root / msk_cand
                if p_i.is_dir() and p_m.is_dir():
                    img_dir, msk_dir = p_i, p_m
                    break
            if img_dir is not None:
                break

    if img_dir is None or msk_dir is None:
        raise ValueError(
            f"Could not detect matching image and mask subfolders inside {ext_root}. "
            "Expected subdirectories such as 'images/' and 'masks/' (or 'Original/' and 'Ground Truth/')."
        )

    imgs = {
        p.stem: p
        for p in sorted(img_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    msks = {
        p.stem: p
        for p in sorted(msk_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    common = sorted(set(imgs.keys()) & set(msks.keys()))
    if not common:
        raise ValueError(
            f"No matching image-mask filename stems found between {img_dir} and {msk_dir}."
        )
    if max_images is not None and max_images > 0:
        common = common[: int(max_images)]

    cfg = load_config()
    device = get_device()
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device=device)
    image_size = int(ckpt.get("image_size", cfg["dataset"]["image_size"]))

    rows: List[Dict[str, Any]] = []
    for stem in common:
        img_bgr = cv2.imread(str(imgs[stem]), cv2.IMREAD_COLOR)
        msk_raw = cv2.imread(str(msks[stem]), cv2.IMREAD_UNCHANGED)
        if img_bgr is None or msk_raw is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gt_bin = binarize_mask(msk_raw)

        tensor = preprocess_image_only(img_rgb, image_size=image_size).to(device)
        probs = model.predict_proba(tensor)[0, 0].cpu().numpy()
        h, w = gt_bin.shape
        probs_orig = cv2.resize(probs.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        pred_bin = (probs_orig >= threshold).astype(np.uint8)

        m = compute_segmentation_metrics(pred_bin, gt_bin, include_hd95=True, include_boundary=True)
        rows.append(
            {
                "id": stem,
                "width": int(w),
                "height": int(h),
                "gt_polyp_pct": round(float(np.mean(gt_bin) * 100.0), 3),
                "pred_polyp_pct": round(float(np.mean(pred_bin) * 100.0), 3),
                **m,
            }
        )

    if not rows:
        raise RuntimeError("No readable external image-mask pairs could be evaluated.")

    per_image_df = pd.DataFrame(rows)
    summary: Dict[str, Any] = {
        "dataset_name": dataset_name.strip() or ext_root.name,
        "dataset_dir": str(ext_root),
        "num_images": int(len(per_image_df)),
        "checkpoint_path": str(checkpoint_path),
        "experiment_name": ckpt.get("experiment_name", Path(checkpoint_path).stem),
        "loss_function": ckpt.get("loss_function", "unknown"),
        "threshold": float(threshold),
        "generalization_note": (
            "Zero-shot external evaluation measures out-of-distribution generalization from Kvasir-SEG; "
            "it does not establish clinical validity."
        ),
    }
    for col in (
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
    ):
        arr = per_image_df[col].to_numpy(dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        summary[f"{col}_mean"] = float(np.mean(valid)) if len(valid) > 0 else float("nan")
        summary[f"{col}_std"] = float(np.std(valid)) if len(valid) > 0 else float("nan")

    eval_dir = resolve_path(cfg["training"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    safe_ds = "".join(c if c.isalnum() or c in "-_" else "_" for c in summary["dataset_name"])
    csv_path = eval_dir / f"external_{safe_ds}_{summary['experiment_name']}_per_image.csv"
    per_image_df.to_csv(csv_path, index=False)

    return {
        "summary": summary,
        "per_image": per_image_df,
        "csv_path": str(csv_path),
    }

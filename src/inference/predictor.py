"""Model inference and validation utilities for PolypVision AI."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from src.data.transforms import preprocess_image_only
from src.evaluation.boundary import compute_boundary_metrics, compute_region_error_counts
from src.training.evaluate import compute_segmentation_metrics, load_model_from_checkpoint
from src.utils.config import load_config
from src.utils.helpers import get_device


def decode_image_bytes(source: Union[bytes, bytearray, str, Path]) -> np.ndarray:
    """Decode uploaded image bytes or file path into a validated RGB uint8 array (H, W, 3)."""
    try:
        if isinstance(source, (bytes, bytearray)):
            if len(source) == 0:
                raise ValueError("Uploaded image file is empty.")
            pil_img = Image.open(io.BytesIO(source))
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            pil_img = Image.open(path)

        pil_img.load()
        rgb = pil_img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
            raise ValueError(f"Unsupported or invalid image dimensions: {arr.shape}")
        return arr
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def decode_mask_bytes(
    source: Union[bytes, bytearray, str, Path],
    target_shape: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Decode an optional ground-truth mask into a binary uint8 array {0, 1}."""
    try:
        if isinstance(source, (bytes, bytearray)):
            if len(source) == 0:
                raise ValueError("Uploaded mask file is empty.")
            pil_mask = Image.open(io.BytesIO(source))
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Mask file not found: {path}")
            pil_mask = Image.open(path)

        pil_mask.load()
        gray = np.asarray(pil_mask.convert("L"), dtype=np.uint8)
        if target_shape is not None and gray.shape != target_shape:
            h, w = target_shape
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_NEAREST)
        return (gray > 127).astype(np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted ground-truth mask file: {exc}") from exc


@dataclass
class PredictionResult:
    original_rgb: np.ndarray
    prob_map: np.ndarray
    pred_mask: np.ndarray
    uncertainty_map: Optional[np.ndarray]
    entropy_map: Optional[np.ndarray]
    gt_mask: Optional[np.ndarray]
    metrics: Optional[Dict[str, float]]
    boundary_metrics: Optional[Dict[str, float]]
    region_counts: Optional[Dict[str, int]]
    polyp_area_pct: float
    mean_polyp_prob: float
    max_prob: float
    processing_time_ms: float
    uncertainty_time_ms: float
    uncertainty_supported: bool
    mean_uncertainty: float
    max_uncertainty: float
    threshold: float
    checkpoint_name: str
    checkpoint_path: str
    loss_function: str
    architecture: str
    image_size: int
    device: str
    mc_samples: int


class PolypPredictor:
    """Loads a trained U-Net checkpoint and produces calibrated predictions and metrics."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        cfg = load_config()
        self.device = get_device()
        self.checkpoint_path = str(checkpoint_path)
        self.model, self.checkpoint = load_model_from_checkpoint(checkpoint_path, device=self.device)
        self.image_size = int(self.checkpoint.get("image_size", cfg["dataset"]["image_size"]))
        self.loss_function = str(
            self.checkpoint.get("loss_display_name", self.checkpoint.get("loss_function", "unknown"))
        )
        self.architecture = str(self.checkpoint.get("architecture", "UNet"))
        self.checkpoint_name = Path(self.checkpoint_path).name
        mcfg = self.checkpoint.get("model_config", {})
        self.uncertainty_supported = float(mcfg.get("dropout_rate", 0.15)) > 0.0

    @torch.no_grad()
    def predict(
        self,
        image_rgb: np.ndarray,
        threshold: float = 0.5,
        gt_mask: Optional[np.ndarray] = None,
        compute_uncertainty: bool = False,
        mc_samples: int = 8,
        boundary_tolerance_px: int = 3,
    ) -> PredictionResult:
        """Run segmentation inference on an RGB image and align outputs to original size."""
        t0 = time.perf_counter()
        orig_h, orig_w = image_rgb.shape[:2]

        input_tensor = preprocess_image_only(image_rgb, image_size=self.image_size).to(self.device)

        self.model.eval()
        prob_small = self.model.predict_proba(input_tensor)[0, 0].cpu().numpy().astype(np.float32)

        uncertainty_map: Optional[np.ndarray] = None
        entropy_map: Optional[np.ndarray] = None
        used_mc_samples = 0
        uncertainty_time_ms = 0.0
        mean_uncertainty = 0.0
        max_uncertainty = 0.0

        if compute_uncertainty and mc_samples >= 2 and self.uncertainty_supported:
            tu0 = time.perf_counter()
            self.model.eval()
            self.model.enable_mc_dropout()
            samples = []
            for _ in range(mc_samples):
                p = self.model.predict_proba(input_tensor)[0, 0].cpu().numpy().astype(np.float32)
                samples.append(p)
            self.model.eval()
            stacked = np.stack(samples, axis=0)
            mean_small = np.mean(stacked, axis=0).astype(np.float32)
            std_small = np.std(stacked, axis=0).astype(np.float32)

            # Binary predictive entropy in bits [0, 1]
            eps = 1e-6
            p_clip = np.clip(mean_small, eps, 1.0 - eps)
            entropy_small = (
                -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
            ).astype(np.float32)

            # Use MC mean probability as the ensemble probability map when uncertainty is active
            prob_small = mean_small
            uncertainty_map = cv2.resize(
                std_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )
            entropy_map = np.clip(
                cv2.resize(entropy_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
                0.0,
                1.0,
            ).astype(np.float32)
            used_mc_samples = int(mc_samples)
            uncertainty_time_ms = (time.perf_counter() - tu0) * 1000.0
            mean_uncertainty = float(np.mean(entropy_map))
            max_uncertainty = float(np.max(entropy_map))

        # Resize sigmoid probability map cleanly to exact original image dimensions
        prob_map = np.clip(
            cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
            0.0,
            1.0,
        ).astype(np.float32)

        pred_mask = (prob_map >= float(threshold)).astype(np.uint8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        polyp_area_pct = float(np.mean(pred_mask) * 100.0)
        if np.any(pred_mask == 1):
            mean_polyp_prob = float(np.mean(prob_map[pred_mask == 1]))
        else:
            mean_polyp_prob = 0.0
        max_prob = float(np.max(prob_map))

        metrics: Optional[Dict[str, float]] = None
        boundary_metrics: Optional[Dict[str, float]] = None
        region_counts: Optional[Dict[str, int]] = None
        if gt_mask is not None:
            if gt_mask.shape != (orig_h, orig_w):
                gt_aligned = cv2.resize(
                    gt_mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )
                gt_mask = (gt_aligned > 0).astype(np.uint8)
            metrics = compute_segmentation_metrics(
                pred_mask,
                gt_mask,
                include_hd95=True,
                include_boundary=True,
                boundary_tolerance_px=boundary_tolerance_px,
            )
            boundary_metrics = compute_boundary_metrics(
                pred_mask, gt_mask, tolerance_px=boundary_tolerance_px
            )
            region_counts = compute_region_error_counts(pred_mask, gt_mask)

        return PredictionResult(
            original_rgb=image_rgb,
            prob_map=prob_map,
            pred_mask=pred_mask,
            uncertainty_map=uncertainty_map,
            entropy_map=entropy_map,
            gt_mask=gt_mask,
            metrics=metrics,
            boundary_metrics=boundary_metrics,
            region_counts=region_counts,
            polyp_area_pct=polyp_area_pct,
            mean_polyp_prob=mean_polyp_prob,
            max_prob=max_prob,
            processing_time_ms=elapsed_ms,
            uncertainty_time_ms=uncertainty_time_ms,
            uncertainty_supported=self.uncertainty_supported,
            mean_uncertainty=mean_uncertainty,
            max_uncertainty=max_uncertainty,
            threshold=float(threshold),
            checkpoint_name=self.checkpoint_name,
            checkpoint_path=self.checkpoint_path,
            loss_function=self.loss_function,
            architecture=self.architecture,
            image_size=self.image_size,
            device=self.device.type,
            mc_samples=used_mc_samples,
        )


def summarize_segmentation_finding(
    polyp_area_pct: float,
    max_prob: float,
    mean_polyp_prob: float,
) -> Dict[str, Any]:
    """Summarize whether the model detected a concentrated polyp-like region.

    Uses foreground area and probability concentration thresholds to distinguish
    coherent segmented polyps from residual low-confidence background activation.
    This is a prototype screening indicator only, not a clinical diagnosis.
    """
    polyp_detected = (
        float(polyp_area_pct) >= 0.5
        and float(max_prob) >= 0.75
        and float(mean_polyp_prob) >= 0.60
    )
    if polyp_detected:
        return {
            "polyp_detected": True,
            "status_label": "Polyp Detected (Problem Region)",
            "summary_text": (
                f"Model segmented a concentrated polyp region covering {polyp_area_pct:.2f}% "
                f"of the frame (peak probability {max_prob:.3f}, mean foreground probability {mean_polyp_prob:.3f}). "
                "Prototype segmentation output only — not a medical diagnosis."
            ),
        }
    return {
        "polyp_detected": False,
        "status_label": "Normal (No Clear Polyp Detected)",
        "summary_text": (
            f"No concentrated high-confidence polyp region was detected above screening thresholds "
            f"(residual area {polyp_area_pct:.2f}%, peak probability {max_prob:.3f}, mean {mean_polyp_prob:.3f}). "
            "Model trained on Kvasir-SEG polyp frames; prototype output only — not a medical diagnosis."
        ),
    }

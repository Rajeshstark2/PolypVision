"""Visualization helpers for masks, overlays, real probability heatmaps, and uncertainty maps."""

from __future__ import annotations

import io
from typing import Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_binary_mask_rgb(pred_mask: np.ndarray) -> np.ndarray:
    """Render binary mask (0/1) as RGB image: background black, polyp white."""
    mask_u8 = ((pred_mask > 0).astype(np.uint8)) * 255
    return np.stack([mask_u8, mask_u8, mask_u8], axis=-1)


def render_segmentation_overlay(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    alpha: float = 0.45,
    fill_color: Tuple[int, int, int] = (0, 113, 227),
    contour_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Overlay transparent segmentation region and crisp boundary on the original image."""
    if image_rgb.shape[:2] != pred_mask.shape[:2]:
        raise ValueError(
            f"Image shape {image_rgb.shape[:2]} does not match mask shape {pred_mask.shape[:2]}"
        )

    alpha = float(np.clip(alpha, 0.0, 1.0))
    mask_bool = pred_mask > 0
    out = image_rgb.astype(np.float32).copy()

    if np.any(mask_bool):
        color_arr = np.array(fill_color, dtype=np.float32)
        out[mask_bool] = (1.0 - alpha) * out[mask_bool] + alpha * color_arr

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Draw crisp 2px boundary contour around predicted polyp
    mask_u8 = (mask_bool.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(out_u8, contours, -1, contour_color, thickness=2, lineType=cv2.LINE_AA)

    return out_u8


def render_boundary_contour_image(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    pred_color: Tuple[int, int, int] = (0, 113, 227),
    gt_color: Tuple[int, int, int] = (22, 163, 74),
) -> np.ndarray:
    """Draw crisp predicted polyp boundary contour (and optional GT contour) on the original image."""
    if image_rgb.shape[:2] != pred_mask.shape[:2]:
        raise ValueError(
            f"Image shape {image_rgb.shape[:2]} does not match mask shape {pred_mask.shape[:2]}"
        )

    out_u8 = image_rgb.copy()
    if gt_mask is not None:
        gt_u8 = ((gt_mask > 0).astype(np.uint8)) * 255
        gt_contours, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if gt_contours:
            cv2.drawContours(out_u8, gt_contours, -1, gt_color, thickness=3, lineType=cv2.LINE_AA)

    pred_u8 = ((pred_mask > 0).astype(np.uint8)) * 255
    pred_contours, _ = cv2.findContours(pred_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if pred_contours:
        # Subtle outer white halo for contrast on dark mucosa, then crisp accent contour
        cv2.drawContours(out_u8, pred_contours, -1, (255, 255, 255), thickness=4, lineType=cv2.LINE_AA)
        cv2.drawContours(out_u8, pred_contours, -1, pred_color, thickness=2, lineType=cv2.LINE_AA)

    return out_u8


def render_probability_heatmap(
    image_rgb: np.ndarray,
    prob_map: np.ndarray,
    alpha: float = 0.55,
    cmap_name: str = "turbo",
    blend_with_image: bool = True,
) -> np.ndarray:
    """Render the model's sigmoid probability map [0, 1] as an RGB heatmap or blended overlay."""
    if image_rgb.shape[:2] != prob_map.shape[:2]:
        raise ValueError(
            f"Image shape {image_rgb.shape[:2]} does not match probability map shape {prob_map.shape[:2]}"
        )

    probs = np.clip(prob_map.astype(np.float32), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    heatmap_rgba = cmap(probs)
    heatmap_rgb = (heatmap_rgba[:, :, :3] * 255.0).astype(np.uint8)

    if not blend_with_image:
        return heatmap_rgb

    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def render_heatmap_with_colorbar(
    image_rgb: np.ndarray,
    prob_map: np.ndarray,
    alpha: float = 0.55,
    cmap_name: str = "turbo",
    title: str = "Sigmoid Probability Heatmap (0 to 1)",
) -> bytes:
    """Render blended probability heatmap with a calibrated 0-to-1 colorbar legend as PNG bytes."""
    blended = render_probability_heatmap(
        image_rgb=image_rgb,
        prob_map=prob_map,
        alpha=alpha,
        cmap_name=cmap_name,
        blend_with_image=True,
    )

    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=160)
    ax.imshow(blended)
    ax.set_title(title, fontsize=10, fontweight="medium", color="#1D1D1F", pad=8)
    ax.axis("off")

    sm = plt.cm.ScalarMappable(
        cmap=plt.get_cmap(cmap_name), norm=plt.Normalize(vmin=0.0, vmax=1.0)
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Polyp Probability", fontsize=9, color="#1D1D1F")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=8, colors="#424245")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_uncertainty_map(
    image_rgb: np.ndarray,
    uncertainty_map: np.ndarray,
    alpha: float = 0.55,
    cmap_name: str = "cividis",
    blend_with_image: bool = True,
    norm_max: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Render MC-Dropout predictive uncertainty (entropy [0,1] or std) as an RGB image/overlay."""
    if image_rgb.shape[:2] != uncertainty_map.shape[:2]:
        raise ValueError(
            f"Image shape {image_rgb.shape[:2]} does not match uncertainty map shape {uncertainty_map.shape[:2]}"
        )

    unc = np.maximum(uncertainty_map.astype(np.float32), 0.0)
    max_val = float(np.max(unc))
    norm_unc = np.clip(unc / max(1e-6, float(norm_max)), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    unc_rgb = (cmap(norm_unc)[:, :, :3] * 255.0).astype(np.uint8)

    if not blend_with_image:
        return unc_rgb, max_val

    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * unc_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8), max_val


def render_uncertainty_with_colorbar(
    image_rgb: np.ndarray,
    uncertainty_map: np.ndarray,
    mc_samples: int = 8,
    alpha: float = 0.55,
    cmap_name: str = "cividis",
) -> bytes:
    """Render MC-Dropout predictive entropy overlay with a calibrated 0-1 bits colorbar."""
    blended, _ = render_uncertainty_map(
        image_rgb=image_rgb,
        uncertainty_map=uncertainty_map,
        alpha=alpha,
        cmap_name=cmap_name,
        blend_with_image=True,
        norm_max=1.0,
    )

    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=160)
    ax.imshow(blended)
    ax.set_title(
        f"MC Dropout Prediction Variability ({mc_samples} passes)",
        fontsize=10,
        fontweight="medium",
        color="#1D1D1F",
        pad=8,
    )
    ax.axis("off")

    sm = plt.cm.ScalarMappable(
        cmap=plt.get_cmap(cmap_name), norm=plt.Normalize(vmin=0.0, vmax=1.0)
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Predictive Entropy (bits, model variability)", fontsize=8.5, color="#1D1D1F")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=8, colors="#424245")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_side_by_side_figure(
    original_rgb: np.ndarray,
    pred_mask: np.ndarray,
    overlay_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
) -> bytes:
    """Create a clean multi-panel PNG comparison figure."""
    panels = [
        ("Original Image", original_rgb),
    ]
    if gt_mask is not None:
        panels.append(("Ground-Truth Mask", render_binary_mask_rgb(gt_mask)))
    panels.extend(
        [
            ("Predicted Mask", render_binary_mask_rgb(pred_mask)),
            ("Segmentation Overlay", overlay_rgb),
            ("Probability Heatmap", heatmap_rgb),
        ]
    )

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.6), dpi=150)
    if n == 1:
        axes = [axes]

    for ax, (label, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(label, fontsize=9.5, color="#1D1D1F", pad=6)
        ax.axis("off")

    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

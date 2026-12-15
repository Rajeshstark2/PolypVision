"""Unit and integration tests for PolypVision AI."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_dataset import binarize_mask, validate_dataset
from src.data.dataset import PolypSegmentationDataset
from src.data.transforms import SegmentationTransform
from src.inference.predictor import PolypPredictor, decode_image_bytes, decode_mask_bytes
from src.losses.dice_loss import BCEDiceLoss, DiceLoss
from src.losses.pm_dice_loss import PMDiceLoss
from src.models.unet import UNet
from src.reporting.pdf_report import generate_analysis_pdf
from src.training.evaluate import compute_segmentation_metrics
from src.visualization.heatmaps import (
    render_binary_mask_rgb,
    render_heatmap_with_colorbar,
    render_probability_heatmap,
    render_segmentation_overlay,
)


def test_mask_binarization():
    raw_gray = np.array([[0, 50, 127], [128, 200, 255]], dtype=np.uint8)
    binary = binarize_mask(raw_gray)
    assert binary.dtype == np.uint8
    assert set(np.unique(binary).tolist()).issubset({0, 1})
    expected = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.uint8)
    assert np.array_equal(binary, expected)

    raw_rgb = np.stack([raw_gray, raw_gray, raw_gray], axis=-1)
    assert np.array_equal(binarize_mask(raw_rgb), expected)


def test_dataset_image_mask_pairing_and_loader(tmp_path: Path):
    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    for idx in range(4):
        img = np.full((64, 80, 3), 100 + idx * 10, dtype=np.uint8)
        msk = np.zeros((64, 80), dtype=np.uint8)
        msk[16:48, 20:60] = 255
        cv2.imwrite(str(img_dir / f"sample_{idx}.jpg"), img)
        cv2.imwrite(str(msk_dir / f"sample_{idx}.png"), msk)

    report = validate_dataset(image_dir=img_dir, mask_dir=msk_dir, min_valid_pairs=4, save_report=False)
    assert report["valid"] is True
    assert report["valid_pairs"] == 4
    assert report["missing_masks_count"] == 0
    assert report["corrupted_files_count"] == 0

    # Test missing mask detection
    (msk_dir / "sample_3.png").unlink()
    bad_report = validate_dataset(image_dir=img_dir, mask_dir=msk_dir, min_valid_pairs=1, save_report=False)
    assert bad_report["valid"] is False
    assert bad_report["missing_masks_count"] == 1


def test_transform_and_dataset_tensor_shapes(tmp_path: Path):
    img = np.random.randint(0, 255, size=(120, 160, 3), dtype=np.uint8)
    msk = np.zeros((120, 160), dtype=np.uint8)
    msk[30:90, 40:120] = 1

    transform = SegmentationTransform(image_size=256, is_train=False)
    img_t, msk_t = transform(img, msk)

    assert img_t.shape == (3, 256, 256)
    assert msk_t.shape == (1, 256, 256)
    assert img_t.dtype == torch.float32
    assert set(torch.unique(msk_t).tolist()).issubset({0.0, 1.0})


def test_unet_output_dimensions_and_losses():
    model = UNet(in_channels=3, out_channels=1, base_channels=16, dropout_rate=0.1)
    x = torch.randn(2, 3, 256, 256)
    logits = model(x)
    assert logits.shape == (2, 1, 256, 256)

    probs = model.predict_proba(x)
    assert probs.shape == (2, 1, 256, 256)
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0

    target = (torch.rand(2, 1, 256, 256) > 0.5).float()

    dice_loss = DiceLoss(eps=1e-4, include_background=True, squared_denominator=True)
    pm_zero = PMDiceLoss(gamma_fg=0.0, gamma_bg=0.0, eps=1e-4, include_background=True)
    # Mathematical equivalence check: gamma=0 reduces PM Dice identically to squared Dice loss
    assert torch.allclose(dice_loss(logits, target), pm_zero(logits, target), atol=1e-6)

    pm_loss = PMDiceLoss(gamma_fg=1.0, gamma_bg=1.0, eps=1e-4)
    bce_dice = BCEDiceLoss()
    l_pm = pm_loss(logits, target)
    l_bd = bce_dice(logits, target)
    assert torch.isfinite(l_pm) and float(l_pm) >= 0.0
    assert torch.isfinite(l_bd) and float(l_bd) >= 0.0

    # Backprop check
    l_pm.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_dice_iou_and_segmentation_metrics():
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[2:6, 2:6] = 1  # 16 pixels

    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[4:8, 2:6] = 1  # 16 pixels; overlap is [4:6, 2:6] = 8 pixels

    m = compute_segmentation_metrics(pred, gt, include_hd95=True)
    assert np.isclose(m["dice"], 0.5)
    assert np.isclose(m["iou"], 8.0 / 24.0)
    assert np.isclose(m["precision"], 0.5)
    assert np.isclose(m["recall"], 0.5)
    assert np.isclose(m["sensitivity"], 0.5)
    assert np.isfinite(m["hd95"])

    # Empty mask edge case: both empty -> perfect Dice/IoU = 1.0, HD95 = 0.0
    empty = np.zeros((10, 10), dtype=np.uint8)
    m_empty = compute_segmentation_metrics(empty, empty, include_hd95=True)
    assert m_empty["dice"] == 1.0
    assert m_empty["iou"] == 1.0
    assert m_empty["hd95"] == 0.0


def test_prediction_pipeline_heatmaps_and_pdf(tmp_path: Path):
    model = UNet(in_channels=3, out_channels=1, base_channels=16, dropout_rate=0.1)
    ckpt_path = tmp_path / "test_ckpt.pth"
    torch.save(
        {
            "epoch": 1,
            "experiment_name": "unit_test_exp",
            "architecture": "UNet",
            "loss_function": "pm_dice",
            "loss_display_name": "Pixel-Wise Modulated Dice Loss (PM Dice)",
            "image_size": 128,
            "model_config": {
                "in_channels": 3,
                "out_channels": 1,
                "base_channels": 16,
                "bilinear": True,
                "dropout_rate": 0.1,
            },
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    predictor = PolypPredictor(ckpt_path)
    img_rgb = np.random.randint(0, 255, size=(180, 240, 3), dtype=np.uint8)
    gt_mask = np.zeros((180, 240), dtype=np.uint8)
    gt_mask[40:120, 60:180] = 1

    res = predictor.predict(
        image_rgb=img_rgb,
        threshold=0.5,
        gt_mask=gt_mask,
        compute_uncertainty=True,
        mc_samples=3,
    )

    assert res.prob_map.shape == (180, 240)
    assert res.pred_mask.shape == (180, 240)
    assert res.uncertainty_map is not None and res.uncertainty_map.shape == (180, 240)
    assert float(res.prob_map.min()) >= 0.0 and float(res.prob_map.max()) <= 1.0
    assert res.metrics is not None and "dice" in res.metrics

    mask_vis = render_binary_mask_rgb(res.pred_mask)
    overlay_vis = render_segmentation_overlay(img_rgb, res.pred_mask, alpha=0.45)
    heatmap_vis = render_probability_heatmap(img_rgb, res.prob_map, alpha=0.55)
    colorbar_png = render_heatmap_with_colorbar(img_rgb, res.prob_map)

    assert mask_vis.shape == img_rgb.shape
    assert overlay_vis.shape == img_rgb.shape
    assert heatmap_vis.shape == img_rgb.shape
    assert colorbar_png.startswith(b"\x89PNG")

    pdf_bytes = generate_analysis_pdf(res, image_filename="unit_test.jpg")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000

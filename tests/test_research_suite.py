"""Unit and integration tests for research modules: boundary quality, uncertainty, small-polyp, robustness, external eval, and research report."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import cv2
import httpx
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from src.evaluation.boundary import (
    compute_boundary_metrics,
    compute_region_error_counts,
    render_boundary_error_overlay,
)
from src.evaluation.research_suite import (
    apply_perturbation,
    categorize_polyp_size,
    compute_small_polyp_breakdown,
    evaluate_external_dataset,
)
from src.inference.predictor import PolypPredictor
from src.models.unet import UNet
from src.reporting.research_report import generate_research_report_pdf


def test_boundary_metrics_and_error_overlay():
    gt = np.zeros((40, 40), dtype=np.uint8)
    gt[10:30, 10:30] = 1

    # Exact match -> Boundary F1 = 1.0, HD95 = 0.0
    m_exact = compute_boundary_metrics(gt, gt, tolerance_px=3)
    assert np.isclose(m_exact["boundary_f1"], 1.0)
    assert np.isclose(m_exact["hd95"], 0.0)

    # Shifted by 1 pixel -> still within 3 px tolerance
    pred_shift = np.zeros((40, 40), dtype=np.uint8)
    pred_shift[11:31, 11:31] = 1
    m_shift = compute_boundary_metrics(pred_shift, gt, tolerance_px=3)
    assert m_shift["boundary_f1"] > 0.9
    assert m_shift["hd95"] > 0.0

    counts = compute_region_error_counts(pred_shift, gt)
    assert counts["tp_pixels"] > 0
    assert counts["fn_pixels"] > 0
    assert counts["fp_pixels"] > 0

    img = np.full((40, 40, 3), 120, dtype=np.uint8)
    vis = render_boundary_error_overlay(img, pred_shift, gt, alpha=0.5)
    assert vis.shape == (40, 40, 3)
    assert vis.dtype == np.uint8


def test_mc_dropout_uncertainty_keeps_batchnorm_eval(tmp_path: Path):
    model = UNet(in_channels=3, out_channels=1, base_channels=16, dropout_rate=0.2)
    ckpt_path = tmp_path / "mc_ckpt.pth"
    torch.save(
        {
            "epoch": 1,
            "experiment_name": "mc_test",
            "architecture": "UNet",
            "loss_function": "pm_dice",
            "image_size": 64,
            "model_config": {
                "in_channels": 3,
                "out_channels": 1,
                "base_channels": 16,
                "bilinear": True,
                "dropout_rate": 0.2,
            },
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    predictor = PolypPredictor(ckpt_path)
    assert predictor.uncertainty_supported is True

    # Capture BatchNorm running_mean before inference to confirm BN stays frozen
    bn_means_before = [
        m.running_mean.clone()
        for m in predictor.model.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    ]

    img = np.random.randint(0, 255, size=(80, 96, 3), dtype=np.uint8)
    res = predictor.predict(img, compute_uncertainty=True, mc_samples=4)
    assert res.mc_samples == 4
    assert res.entropy_map is not None
    assert res.entropy_map.shape == (80, 96)
    assert float(res.entropy_map.min()) >= 0.0
    assert float(res.entropy_map.max()) <= 1.0 + 1e-5
    assert res.uncertainty_time_ms > 0.0

    bn_means_after = [
        m.running_mean.clone()
        for m in predictor.model.modules()
        if isinstance(m, torch.nn.BatchNorm2d)
    ]
    for b_before, b_after in zip(bn_means_before, bn_means_after):
        assert torch.allclose(b_before, b_after)


def test_small_polyp_grouping_uses_gt_area():
    assert categorize_polyp_size(2.1, 5.0, 20.0) == "Small"
    assert categorize_polyp_size(10.0, 5.0, 20.0) == "Medium"
    assert categorize_polyp_size(35.0, 5.0, 20.0) == "Large"

    df = pd.DataFrame(
        [
            {"id": "a", "gt_polyp_pct": 1.5, "pred_polyp_pct": 25.0, "dice": 0.4, "iou": 0.25, "precision": 0.5, "recall": 0.4, "boundary_f1": 0.3, "hd95": 10.0},
            {"id": "b", "gt_polyp_pct": 12.0, "pred_polyp_pct": 12.0, "dice": 0.7, "iou": 0.54, "precision": 0.7, "recall": 0.7, "boundary_f1": 0.6, "hd95": 5.0},
            {"id": "c", "gt_polyp_pct": 30.0, "pred_polyp_pct": 30.0, "dice": 0.8, "iou": 0.67, "precision": 0.8, "recall": 0.8, "boundary_f1": 0.75, "hd95": 4.0},
        ]
    )
    groups = compute_small_polyp_breakdown(df, small_max_pct=5.0, medium_max_pct=20.0)
    by_name = {g["group"]: g for g in groups}
    # Sample 'a' has gt_polyp_pct=1.5 -> must be in Small even though pred_polyp_pct=25.0
    assert by_name["Small"]["count"] == 1
    assert np.isclose(by_name["Small"]["dice_mean"], 0.4)
    assert by_name["Medium"]["count"] == 1
    assert by_name["Large"]["count"] == 1


def test_perturbations_do_not_mutate_input():
    orig = np.full((32, 32, 3), 120, dtype=np.uint8)
    snapshot = orig.copy()
    for ptype, strength in (
        ("brightness", 30.0),
        ("contrast", 1.3),
        ("gaussian_noise", 15.0),
        ("gaussian_blur", 5.0),
    ):
        mod = apply_perturbation(orig, ptype, strength)
        assert mod.shape == orig.shape
        assert mod.dtype == np.uint8
        assert np.array_equal(orig, snapshot)


def test_external_dataset_evaluation(tmp_path: Path):
    ext_dir = tmp_path / "CVC-ClinicDB-Mini"
    img_dir = ext_dir / "images"
    msk_dir = ext_dir / "masks"
    img_dir.mkdir(parents=True)
    msk_dir.mkdir(parents=True)

    for i in range(3):
        img = np.random.randint(10, 240, size=(96, 128, 3), dtype=np.uint8)
        msk = np.zeros((96, 128), dtype=np.uint8)
        msk[20:60, 30:80] = 255
        cv2.imwrite(str(img_dir / f"ext_{i}.png"), img)
        cv2.imwrite(str(msk_dir / f"ext_{i}.png"), msk)

    model = UNet(in_channels=3, out_channels=1, base_channels=16, dropout_rate=0.1)
    ckpt_path = tmp_path / "ext_ckpt.pth"
    torch.save(
        {
            "epoch": 1,
            "experiment_name": "ext_unit",
            "architecture": "UNet",
            "loss_function": "pm_dice",
            "image_size": 128,
            "model_config": {"in_channels": 3, "out_channels": 1, "base_channels": 16, "bilinear": True, "dropout_rate": 0.1},
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    res = evaluate_external_dataset(ckpt_path, ext_dir, dataset_name="CVC-ClinicDB-Mini")
    assert res["summary"]["num_images"] == 3
    assert res["summary"]["dataset_name"] == "CVC-ClinicDB-Mini"
    assert "boundary_f1_mean" in res["summary"]


def test_research_report_and_research_endpoints():
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_sp = await client.post(
                "/api/evaluate/small-polyp", json={"small_max_pct": 5.0, "medium_max_pct": 20.0}
            )
            assert r_sp.status_code == 200
            assert len(r_sp.json()["comparisons"]) >= 1

            r_pdf = await client.post("/api/report/research-pdf")
            assert r_pdf.status_code == 200
            assert r_pdf.content.startswith(b"%PDF")
            assert len(r_pdf.content) > 50_000

    asyncio.run(_run())

"""FastAPI backend server for PolypVision AI."""

from __future__ import annotations

import os

# Load PyTorch before OpenCV/NumPy/FastAPI dependencies to prevent Windows c10.dll conflicts.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401

import base64
import io
import json
import math
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.db import (
    delete_analysis,
    get_analysis,
    get_evaluation,
    init_db,
    list_analyses,
    list_evaluations,
    list_experiments,
    list_external_evaluations,
    list_robustness_runs,
    record_analysis,
    record_evaluation,
    record_external_evaluation,
    record_robustness_run,
    save_training_job,
    upsert_experiment,
)
from scripts.validate_dataset import validate_dataset
from src.evaluation.boundary import render_boundary_error_overlay
from src.evaluation.research_suite import (
    compute_small_polyp_breakdown,
    evaluate_external_dataset,
    run_robustness_suite,
)
from src.inference.predictor import (
    PolypPredictor,
    PredictionResult,
    decode_image_bytes,
    decode_mask_bytes,
    summarize_segmentation_finding,
)
from src.losses.pm_dice_loss import LOSS_DISPLAY_NAMES
from src.reporting.pdf_report import generate_analysis_pdf
from src.reporting.research_report import generate_research_report_pdf
from src.training.evaluate import evaluate_checkpoint
from src.training.train import TrainingConfig, is_training_active, train_model
from src.utils.config import ensure_project_dirs, load_config, resolve_path
from src.utils.helpers import get_device_info, load_json
from src.visualization.heatmaps import (
    render_binary_mask_rgb,
    render_boundary_contour_image,
    render_heatmap_with_colorbar,
    render_probability_heatmap,
    render_segmentation_overlay,
    render_uncertainty_map,
    render_uncertainty_with_colorbar,
)

# -----------------------------------------------------------------------------
# App Initialization & In-Memory Caches
# -----------------------------------------------------------------------------
ensure_project_dirs()
init_db()

app = FastAPI(
    title="PolypVision AI API",
    version="2.0.0",
    description="Colorectal Polyp Segmentation Backend using U-Net and Pixel-Wise Modulated Dice Loss.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_PREDICTOR_CACHE: Dict[str, PolypPredictor] = {}
_PREDICTOR_LOCK = threading.Lock()
_RECENT_PREDICTIONS: Dict[str, Dict[str, Any]] = {}

_JOB_LOCK = threading.Lock()
_ACTIVE_JOBS: Dict[str, Dict[str, Any]] = {}
_JOB_STOP_EVENTS: Dict[str, threading.Event] = {}
_LATEST_JOB_ID: Optional[str] = None


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    return obj


def _rgb_to_png_b64(arr_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _bytes_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _load_manifest_df() -> pd.DataFrame:
    cfg = load_config()
    manifest_path = resolve_path(cfg["dataset"]["split_manifest"])
    if not manifest_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Dataset split manifest not found. Run scripts/prepare_dataset.py first.",
        )
    return pd.read_csv(manifest_path)


def _get_predictor(checkpoint_rel_or_abs: str) -> PolypPredictor:
    ckpt_path = resolve_path(checkpoint_rel_or_abs)
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {checkpoint_rel_or_abs}")
    key = str(ckpt_path.resolve())
    with _PREDICTOR_LOCK:
        if key not in _PREDICTOR_CACHE:
            _PREDICTOR_CACHE[key] = PolypPredictor(ckpt_path)
        return _PREDICTOR_CACHE[key]


def _discover_checkpoint_paths() -> List[Path]:
    cfg = load_config()
    models_dir = resolve_path(cfg["training"]["models_dir"])
    exp_dir = resolve_path(cfg["training"]["experiments_dir"])
    found: List[Path] = []
    if models_dir.exists():
        for name in ("best_model.pth", "last_model.pth"):
            p = models_dir / name
            if p.exists():
                found.append(p)
        for p in sorted(models_dir.glob("*.pth")):
            if p not in found:
                found.append(p)
    if exp_dir.exists():
        for p in sorted(exp_dir.glob("*/best_model.pth")):
            if p not in found:
                found.append(p)
    return found


def _read_checkpoint_summary(path: Path) -> Dict[str, Any]:
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    info: Dict[str, Any] = {
        "path": rel,
        "name": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "experiment_name": path.parent.name if path.parent.name != "models" else "global",
        "architecture": "UNet",
        "loss_function": "unknown",
        "loss_display_name": "Unknown",
        "epoch": None,
        "val_dice": None,
        "image_size": 256,
    }
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            mcfg = ckpt.get("model_config", {})
            base_c = mcfg.get("base_channels", 32)
            bilin = mcfg.get("bilinear", True)
            info.update(
                {
                    "experiment_name": ckpt.get("experiment_name", info["experiment_name"]),
                    "architecture": f"UNet (base={base_c}, {'bilinear' if bilin else 'deconv'})",
                    "loss_function": ckpt.get("loss_function", "unknown"),
                    "loss_display_name": ckpt.get(
                        "loss_display_name", ckpt.get("loss_function", "unknown")
                    ),
                    "epoch": ckpt.get("epoch"),
                    "val_dice": round(float(ckpt["val_dice"]), 4)
                    if ckpt.get("val_dice") is not None
                    else None,
                    "image_size": int(ckpt.get("image_size", 256)),
                }
            )
    except Exception:
        pass
    return info


# -----------------------------------------------------------------------------
# Request Models
# -----------------------------------------------------------------------------
class TrainingStartRequest(BaseModel):
    architecture_variant: str = Field(
        default="unet_base32_bilinear",
        description="One of: unet_base16_bilinear, unet_base32_bilinear, unet_base64_bilinear, unet_base32_deconv",
    )
    loss_function: str = Field(default="pm_dice")
    epochs: int = Field(default=10, ge=1, le=200)
    batch_size: int = Field(default=8, ge=1, le=64)
    learning_rate: float = Field(default=0.001, gt=0.0, le=0.5)
    image_size: int = Field(default=256)
    early_stopping_patience: int = Field(default=7, ge=0, le=100)
    gamma_fg: float = Field(default=1.0, ge=0.0, le=10.0)
    gamma_bg: float = Field(default=1.0, ge=0.0, le=10.0)
    seeds: List[int] = Field(default=[42])
    resume_from_best: bool = False
    experiment_name: Optional[str] = None


class EvaluateRequest(BaseModel):
    checkpoint_path: str = "models/best_model.pth"
    split: str = "test"
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class SmallPolypRequest(BaseModel):
    eval_ids: Optional[List[str]] = None
    small_max_pct: float = Field(default=5.0, gt=0.1, lt=50.0)
    medium_max_pct: float = Field(default=20.0, gt=1.0, lt=95.0)


class RobustnessRequest(BaseModel):
    checkpoint_path: str = "models/best_model.pth"
    split: str = "test"
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    max_images: int = Field(default=30, ge=5, le=150)


class ExternalEvalRequest(BaseModel):
    checkpoint_path: str = "models/best_model.pth"
    dataset_dir: str
    dataset_name: str = "CVC-ClinicDB"
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    max_images: Optional[int] = Field(default=None, ge=1, le=2000)


class PdfReportRequest(BaseModel):
    analysis_id: str
    overlay_alpha: float = Field(default=0.45, ge=0.0, le=1.0)
    heatmap_alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    cmap_name: str = "turbo"


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "version": "2.0.0", "device": get_device_info()}


@app.get("/api/dataset/info")
def dataset_info() -> Dict[str, Any]:
    cfg = load_config()
    report_path = resolve_path(cfg["training"]["results_dir"]) / "dataset_report.json"
    report = load_json(report_path) if report_path.exists() else validate_dataset(save_report=True)

    manifest_path = resolve_path(cfg["dataset"]["split_manifest"])
    splits = {"train": 0, "val": 0, "test": 0}
    total_manifest = 0
    if manifest_path.exists():
        df = pd.read_csv(manifest_path)
        total_manifest = int(len(df))
        counts = df["split"].value_counts().to_dict()
        splits = {
            "train": int(counts.get("train", 0)),
            "val": int(counts.get("val", 0)),
            "test": int(counts.get("test", 0)),
        }

    return {
        "name": cfg["dataset"]["name"],
        "valid": bool(report.get("valid", False)),
        "total_images": int(report.get("total_images", 0)),
        "total_masks": int(report.get("total_masks", 0)),
        "valid_pairs": int(report.get("valid_pairs", 0)),
        "missing_masks_count": int(report.get("missing_masks_count", 0)),
        "corrupted_files_count": int(report.get("corrupted_files_count", 0)),
        "dataset_size_mb": float(report.get("dataset_size_mb", 0.0)),
        "manifest_total": total_manifest,
        "splits": splits,
    }


@app.post("/api/dataset/validate")
def dataset_validate() -> Dict[str, Any]:
    report = validate_dataset(min_valid_pairs=1, save_report=True)
    return _sanitize_json(report)


@app.get("/api/dataset/samples")
def dataset_samples(
    split: str = Query(default="all"),
    search: str = Query(default=""),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=12, ge=1, le=60),
) -> Dict[str, Any]:
    df = _load_manifest_df()
    if split != "all":
        df = df[df["split"] == split]
    if search.strip():
        q = search.strip().lower()
        df = df[df["id"].astype(str).str.lower().str.contains(q)]

    total = int(len(df))
    total_pages = max(1, math.ceil(total / page_size))
    page = min(page, total_pages)
    start = (page - 1) * page_size
    subset = df.iloc[start : start + page_size]

    items = []
    for _, row in subset.iterrows():
        img_path = PROJECT_ROOT / str(row["image_path"])
        w, h = 0, 0
        if img_path.exists():
            with Image.open(img_path) as im:
                w, h = im.size
        items.append(
            {
                "id": str(row["id"]),
                "split": str(row["split"]),
                "polyp_ratio": float(row["polyp_ratio"]),
                "width": int(w),
                "height": int(h),
                "image_url": f"/api/dataset/samples/{row['id']}/image",
                "mask_url": f"/api/dataset/samples/{row['id']}/mask",
                "overlay_url": f"/api/dataset/samples/{row['id']}/overlay",
            }
        )

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "items": items,
    }


def _find_sample_row(sample_id: str) -> pd.Series:
    df = _load_manifest_df()
    matched = df[df["id"].astype(str) == sample_id]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"Sample ID not found: {sample_id}")
    return matched.iloc[0]


@app.get("/api/dataset/samples/{sample_id}/image")
def dataset_sample_image(sample_id: str) -> FileResponse:
    row = _find_sample_row(sample_id)
    path = PROJECT_ROOT / str(row["image_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk.")
    return FileResponse(path)


@app.get("/api/dataset/samples/{sample_id}/mask")
def dataset_sample_mask(sample_id: str) -> FileResponse:
    row = _find_sample_row(sample_id)
    path = PROJECT_ROOT / str(row["mask_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Mask file missing on disk.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/dataset/samples/{sample_id}/overlay")
def dataset_sample_overlay(sample_id: str) -> Response:
    row = _find_sample_row(sample_id)
    img_rgb = decode_image_bytes(PROJECT_ROOT / str(row["image_path"]))
    mask_bin = decode_mask_bytes(PROJECT_ROOT / str(row["mask_path"]), target_shape=img_rgb.shape[:2])
    overlay = render_segmentation_overlay(img_rgb, mask_bin, alpha=0.42)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/api/checkpoints")
def list_checkpoints() -> Dict[str, Any]:
    paths = _discover_checkpoint_paths()
    return {"checkpoints": [_read_checkpoint_summary(p) for p in paths]}


@app.get("/api/model/info")
def model_info() -> Dict[str, Any]:
    """Return status and details for the single U-Net + PM Dice segmentation model."""
    cfg = load_config()
    best_path = resolve_path("models/best_model.pth")
    model_ready = best_path.exists()
    ckpt_summary = _read_checkpoint_summary(best_path) if model_ready else None

    param_count = None
    val_iou = None
    seed = int(cfg["project"]["seed"])
    if model_ready:
        try:
            ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                val_iou = (
                    round(float(ckpt["val_iou"]), 4)
                    if ckpt.get("val_iou") is not None
                    else None
                )
                tcfg = ckpt.get("training_config", {})
                if isinstance(tcfg, dict) and tcfg.get("seed") is not None:
                    seed = int(tcfg["seed"])
                from src.models.unet import UNet

                mcfg = ckpt.get("model_config", {})
                tmp_model = UNet(
                    in_channels=int(mcfg.get("in_channels", 3)),
                    out_channels=int(mcfg.get("out_channels", 1)),
                    base_channels=int(mcfg.get("base_channels", 32)),
                    bilinear=bool(mcfg.get("bilinear", True)),
                    dropout_rate=float(mcfg.get("dropout_rate", 0.15)),
                )
                param_count = tmp_model.count_parameters()
        except Exception:
            model_ready = False

    ds_info = dataset_info()
    evals = list_evaluations()
    latest_test = next((e for e in evals if e.get("split") == "test"), None)

    return _sanitize_json(
        {
            "model_ready": model_ready,
            "checkpoint_path": "models/best_model.pth" if model_ready else None,
            "architecture": ckpt_summary["architecture"] if ckpt_summary else "UNet (base=32, bilinear)",
            "loss_function": "Pixel-Wise Modulated Dice Loss (PM Dice, gamma=1.0)",
            "image_size": ckpt_summary["image_size"] if ckpt_summary else int(cfg["dataset"]["image_size"]),
            "parameter_count": param_count,
            "epoch": ckpt_summary["epoch"] if ckpt_summary else None,
            "val_dice": ckpt_summary["val_dice"] if ckpt_summary else None,
            "val_iou": val_iou,
            "seed": seed,
            "experiment_name": ckpt_summary["experiment_name"] if ckpt_summary else None,
            "dataset": {
                "name": ds_info["name"],
                "valid": ds_info["valid"],
                "valid_pairs": ds_info["valid_pairs"],
                "splits": ds_info["splits"],
            },
            "latest_test_summary": latest_test["summary"] if latest_test else None,
        }
    )


@app.post("/api/predict")
async def predict_image(
    image: Optional[UploadFile] = File(default=None),
    gt_mask: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    checkpoint_path: str = Form(default="models/best_model.pth"),
    threshold: float = Form(default=0.5),
    overlay_alpha: float = Form(default=0.45),
    heatmap_alpha: float = Form(default=0.55),
    cmap_name: str = Form(default="turbo"),
    compute_uncertainty: bool = Form(default=False),
    mc_samples: int = Form(default=8),
    boundary_tolerance_px: int = Form(default=3),
) -> Dict[str, Any]:
    if image is None and not sample_id:
        raise HTTPException(status_code=400, detail="Provide an uploaded image file or a dataset sample_id.")

    if not (0.05 <= threshold <= 0.95):
        raise HTTPException(status_code=400, detail="Threshold must be between 0.05 and 0.95.")
    if not (2 <= mc_samples <= 20):
        raise HTTPException(status_code=400, detail="mc_samples must be between 2 and 20.")
    if not (1 <= boundary_tolerance_px <= 15):
        raise HTTPException(status_code=400, detail="boundary_tolerance_px must be between 1 and 15.")

    try:
        if image is not None:
            raw_bytes = await image.read()
            image_rgb = decode_image_bytes(raw_bytes)
            filename = image.filename or "uploaded_image.png"
        else:
            row = _find_sample_row(str(sample_id))
            image_rgb = decode_image_bytes(PROJECT_ROOT / str(row["image_path"]))
            filename = f"{sample_id}.jpg"
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gt_bin: Optional[np.ndarray] = None
    if gt_mask is not None:
        try:
            gt_bytes = await gt_mask.read()
            gt_bin = decode_mask_bytes(gt_bytes, target_shape=image_rgb.shape[:2])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif sample_id and image is None:
        row = _find_sample_row(str(sample_id))
        gt_bin = decode_mask_bytes(PROJECT_ROOT / str(row["mask_path"]), target_shape=image_rgb.shape[:2])

    predictor = _get_predictor(checkpoint_path)
    pred: PredictionResult = predictor.predict(
        image_rgb=image_rgb,
        threshold=float(threshold),
        gt_mask=gt_bin,
        compute_uncertainty=bool(compute_uncertainty),
        mc_samples=int(mc_samples),
        boundary_tolerance_px=int(boundary_tolerance_px),
    )

    mask_rgb = render_binary_mask_rgb(pred.pred_mask)
    overlay_rgb = render_segmentation_overlay(pred.original_rgb, pred.pred_mask, alpha=overlay_alpha)
    heatmap_pure_rgb = render_probability_heatmap(
        pred.original_rgb, pred.prob_map, alpha=1.0, cmap_name=cmap_name, blend_with_image=False
    )
    heatmap_blended_rgb = render_probability_heatmap(
        pred.original_rgb, pred.prob_map, alpha=heatmap_alpha, cmap_name=cmap_name, blend_with_image=True
    )
    heatmap_colorbar_png = render_heatmap_with_colorbar(
        pred.original_rgb,
        pred.prob_map,
        alpha=heatmap_alpha,
        cmap_name=cmap_name,
        title="Model Sigmoid Probability Heatmap (0 to 1)",
    )

    boundary_png_rgb = render_boundary_contour_image(
        pred.original_rgb, pred.pred_mask, gt_mask=pred.gt_mask
    )

    boundary_error_b64: Optional[str] = None
    if pred.gt_mask is not None:
        boundary_overlay = render_boundary_error_overlay(
            pred.original_rgb, pred.pred_mask, pred.gt_mask, alpha=max(0.45, overlay_alpha)
        )
        boundary_error_b64 = _rgb_to_png_b64(boundary_overlay)

    uncertainty_blended_b64: Optional[str] = None
    uncertainty_pure_b64: Optional[str] = None
    uncertainty_colorbar_b64: Optional[str] = None
    if pred.entropy_map is not None:
        unc_blend, _ = render_uncertainty_map(
            pred.original_rgb,
            pred.entropy_map,
            alpha=heatmap_alpha,
            cmap_name="cividis",
            blend_with_image=True,
            norm_max=1.0,
        )
        unc_pure, _ = render_uncertainty_map(
            pred.original_rgb,
            pred.entropy_map,
            alpha=1.0,
            cmap_name="cividis",
            blend_with_image=False,
            norm_max=1.0,
        )
        unc_cbar = render_uncertainty_with_colorbar(
            pred.original_rgb,
            pred.entropy_map,
            mc_samples=pred.mc_samples,
            alpha=heatmap_alpha,
            cmap_name="cividis",
        )
        uncertainty_blended_b64 = _rgb_to_png_b64(unc_blend)
        uncertainty_pure_b64 = _rgb_to_png_b64(unc_pure)
        uncertainty_colorbar_b64 = _bytes_to_b64(unc_cbar)

    # Also provide RGBA transparent mask contour layer for instant client-side opacity scrubbing
    mask_bool = pred.pred_mask > 0
    overlay_rgba = np.zeros((pred.original_rgb.shape[0], pred.original_rgb.shape[1], 4), dtype=np.uint8)
    overlay_rgba[mask_bool] = [0, 113, 227, 255]
    contours, _ = cv2.findContours((mask_bool.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay_rgba, contours, -1, (255, 255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
    buf_rgba = io.BytesIO()
    Image.fromarray(overlay_rgba, mode="RGBA").save(buf_rgba, format="PNG")
    overlay_layer_b64 = _bytes_to_b64(buf_rgba.getvalue())

    analysis_id = uuid.uuid4().hex[:12]
    created_at = time.strftime("%Y-%m-%d %H:%M:%S")
    sanitized_metrics = _sanitize_json(pred.metrics) if pred.metrics is not None else None
    sanitized_boundary = (
        _sanitize_json(pred.boundary_metrics) if pred.boundary_metrics is not None else None
    )

    _RECENT_PREDICTIONS[analysis_id] = {
        "prediction": pred,
        "filename": filename,
    }
    if len(_RECENT_PREDICTIONS) > 25:
        oldest_key = next(iter(_RECENT_PREDICTIONS))
        _RECENT_PREDICTIONS.pop(oldest_key, None)

    # Persist generated outputs on disk so Image Library remains complete across restarts
    saved_dir_rel = f"results/saved_analyses/{analysis_id}"
    saved_dir_abs = resolve_path(saved_dir_rel)
    saved_dir_abs.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred.original_rgb).save(saved_dir_abs / "original.png", format="PNG")
    Image.fromarray(mask_rgb).save(saved_dir_abs / "mask.png", format="PNG")
    Image.fromarray(overlay_rgb).save(saved_dir_abs / "overlay.png", format="PNG")
    (saved_dir_abs / "heatmap.png").write_bytes(heatmap_colorbar_png)
    Image.fromarray(boundary_png_rgb).save(saved_dir_abs / "boundary.png", format="PNG")
    pdf_bytes_saved = generate_analysis_pdf(
        prediction=pred,
        image_filename=filename,
        overlay_alpha=overlay_alpha,
        heatmap_alpha=heatmap_alpha,
        cmap_name=cmap_name,
    )
    (saved_dir_abs / "report.pdf").write_bytes(pdf_bytes_saved)

    record_analysis(
        {
            "analysis_id": analysis_id,
            "filename": filename,
            "checkpoint_path": checkpoint_path,
            "loss_function": pred.loss_function,
            "threshold": pred.threshold,
            "polyp_area_pct": round(pred.polyp_area_pct, 3),
            "mean_polyp_prob": round(pred.mean_polyp_prob, 4),
            "max_prob": round(pred.max_prob, 4),
            "prob_min": round(float(pred.prob_map.min()), 4),
            "processing_time_ms": round(pred.processing_time_ms, 2),
            "metrics": sanitized_metrics,
            "created_at": created_at,
            "width": int(pred.original_rgb.shape[1]),
            "height": int(pred.original_rgb.shape[0]),
            "saved_dir": saved_dir_rel,
        }
    )

    return _sanitize_json(
        {
            "analysis_id": analysis_id,
            "filename": filename,
            "created_at": created_at,
            "width": int(pred.original_rgb.shape[1]),
            "height": int(pred.original_rgb.shape[0]),
            "checkpoint_name": pred.checkpoint_name,
            "checkpoint_path": checkpoint_path,
            "architecture": pred.architecture,
            "loss_function": pred.loss_function,
            "device": pred.device,
            "threshold": pred.threshold,
            "polyp_area_pct": round(pred.polyp_area_pct, 2),
            "mean_polyp_prob": round(pred.mean_polyp_prob, 4),
            "max_prob": round(pred.max_prob, 4),
            "prob_min": round(float(pred.prob_map.min()), 4),
            "processing_time_ms": round(pred.processing_time_ms, 1),
            "finding": summarize_segmentation_finding(
                pred.polyp_area_pct, pred.max_prob, pred.mean_polyp_prob
            ),
            "has_ground_truth": pred.gt_mask is not None,
            "metrics": sanitized_metrics,
            "boundary_metrics": sanitized_boundary,
            "region_counts": pred.region_counts,
            "uncertainty": {
                "enabled": bool(compute_uncertainty),
                "supported": pred.uncertainty_supported,
                "method": "Monte Carlo Dropout (BatchNorm frozen, Dropout2d active)"
                if pred.uncertainty_supported
                else "Unavailable (checkpoint trained with dropout_rate=0)",
                "mc_samples": pred.mc_samples,
                "uncertainty_time_ms": round(pred.uncertainty_time_ms, 1),
                "mean_entropy_bits": round(pred.mean_uncertainty, 4) if pred.entropy_map is not None else None,
                "max_entropy_bits": round(pred.max_uncertainty, 4) if pred.entropy_map is not None else None,
            },
            "images": {
                "original_png_b64": _rgb_to_png_b64(pred.original_rgb),
                "mask_png_b64": _rgb_to_png_b64(mask_rgb),
                "overlay_png_b64": _rgb_to_png_b64(overlay_rgb),
                "overlay_layer_rgba_b64": overlay_layer_b64,
                "boundary_png_b64": _rgb_to_png_b64(boundary_png_rgb),
                "boundary_error_png_b64": boundary_error_b64,
                "heatmap_pure_png_b64": _rgb_to_png_b64(heatmap_pure_rgb),
                "heatmap_blended_png_b64": _rgb_to_png_b64(heatmap_blended_rgb),
                "heatmap_colorbar_png_b64": _bytes_to_b64(heatmap_colorbar_png),
                "uncertainty_blended_png_b64": uncertainty_blended_b64,
                "uncertainty_pure_png_b64": uncertainty_pure_b64,
                "uncertainty_colorbar_png_b64": uncertainty_colorbar_b64,
                "gt_mask_png_b64": _rgb_to_png_b64(render_binary_mask_rgb(pred.gt_mask))
                if pred.gt_mask is not None
                else None,
            },
        }
    )


@app.post("/api/report/pdf")
def export_pdf_report(req: PdfReportRequest) -> Response:
    entry = _RECENT_PREDICTIONS.get(req.analysis_id)
    if entry is not None:
        pdf_bytes = generate_analysis_pdf(
            prediction=entry["prediction"],
            image_filename=entry["filename"],
            overlay_alpha=req.overlay_alpha,
            heatmap_alpha=req.heatmap_alpha,
            cmap_name=req.cmap_name,
        )
    else:
        saved = get_analysis(req.analysis_id)
        if saved and saved.get("saved_dir"):
            pdf_file = resolve_path(saved["saved_dir"]) / "report.pdf"
            if pdf_file.exists():
                pdf_bytes = pdf_file.read_bytes()
            else:
                raise HTTPException(status_code=404, detail="Saved PDF report not found.")
        else:
            raise HTTPException(
                status_code=404,
                detail="Analysis not found. Re-run AI Analysis to generate a PDF report.",
            )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="polypvision_{req.analysis_id}.pdf"'},
    )


@app.get("/api/analyses")
def recent_analyses(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    items = list_analyses(limit=limit)
    for item in items:
        aid = item["analysis_id"]
        item["image_urls"] = {
            "original": f"/api/analyses/{aid}/image/original",
            "mask": f"/api/analyses/{aid}/image/mask",
            "overlay": f"/api/analyses/{aid}/image/overlay",
            "heatmap": f"/api/analyses/{aid}/image/heatmap",
            "boundary": f"/api/analyses/{aid}/image/boundary",
        }
        item["pdf_url"] = f"/api/analyses/{aid}/pdf"
    return _sanitize_json({"analyses": items})


@app.get("/api/analyses/{analysis_id}/image/{kind}")
def get_saved_analysis_image(analysis_id: str, kind: str) -> FileResponse:
    if kind not in ("original", "mask", "overlay", "heatmap", "boundary"):
        raise HTTPException(status_code=400, detail="Invalid image kind.")
    item = get_analysis(analysis_id)
    if item is None or not item.get("saved_dir"):
        raise HTTPException(status_code=404, detail="Saved analysis not found.")
    img_path = resolve_path(item["saved_dir"]) / f"{kind}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Saved {kind} image not found.")
    return FileResponse(img_path, media_type="image/png")


@app.get("/api/analyses/{analysis_id}/pdf")
def get_saved_analysis_pdf(analysis_id: str) -> FileResponse:
    item = get_analysis(analysis_id)
    if item is None or not item.get("saved_dir"):
        raise HTTPException(status_code=404, detail="Saved analysis not found.")
    pdf_path = resolve_path(item["saved_dir"]) / "report.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Saved PDF report not found.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"polypvision_{analysis_id}.pdf",
    )


@app.delete("/api/analyses/{analysis_id}")
def remove_saved_analysis(analysis_id: str) -> Dict[str, Any]:
    if not delete_analysis(analysis_id):
        raise HTTPException(status_code=404, detail="Saved analysis not found.")
    _RECENT_PREDICTIONS.pop(analysis_id, None)
    return {"deleted": True, "analysis_id": analysis_id}


@app.get("/api/demo-samples/{kind}")
def get_demo_sample(kind: str) -> FileResponse:
    """Serve bundled demo colonoscopy images for Normal and Polyp Problem walkthroughs."""
    mapping = {
        "polyp": ("assets/demo_samples/polyp/cju7bgnvb1sf808717qa799ir.jpg", "image/jpeg"),
        "polyp_mask": ("assets/demo_samples/polyp/cju7bgnvb1sf808717qa799ir_mask.png", "image/png"),
        "normal": ("assets/demo_samples/normal/normal_cecum.jpg", "image/jpeg"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=400, detail="Unsupported demo sample kind.")
    rel_path, media_type = mapping[kind]
    file_path = resolve_path(rel_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Demo sample missing: {rel_path}")
    return FileResponse(file_path, media_type=media_type, filename=file_path.name)


# -----------------------------------------------------------------------------
# Training Background Job Endpoints
# -----------------------------------------------------------------------------
def _resolve_arch_variant(variant: str) -> tuple[int, bool]:
    mapping = {
        "unet_base16_bilinear": (16, True),
        "unet_base32_bilinear": (32, True),
        "unet_base64_bilinear": (64, True),
        "unet_base32_deconv": (32, False),
    }
    if variant not in mapping:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported architecture variant {variant!r}. Valid: {list(mapping.keys())}",
        )
    return mapping[variant]


@app.post("/api/training/start")
def start_training(req: TrainingStartRequest) -> Dict[str, Any]:
    global _LATEST_JOB_ID

    if req.loss_function not in LOSS_DISPLAY_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid loss function {req.loss_function!r}. Valid: {list(LOSS_DISPLAY_NAMES.keys())}",
        )
    if req.image_size not in (128, 256, 320):
        raise HTTPException(status_code=400, detail="image_size must be 128, 256, or 320.")

    active_lock = is_training_active()
    with _JOB_LOCK:
        for job in _ACTIVE_JOBS.values():
            if job["status"] == "running":
                raise HTTPException(
                    status_code=409,
                    detail=f"Training job {job['job_id']} is already running.",
                )
        if active_lock is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Another training process (PID {active_lock.get('pid')}) is active.",
            )

        base_channels, bilinear = _resolve_arch_variant(req.architecture_variant)
        seeds = [int(s) for s in (req.seeds or [42])][:5]
        if not seeds:
            seeds = [42]
        job_id = uuid.uuid4().hex[:10]
        base_group = (req.experiment_name or "").strip() or f"unet_{req.loss_function}_{time.strftime('%Y%m%d_%H%M%S')}"
        stop_event = threading.Event()
        cfg_file = load_config()

        job_state: Dict[str, Any] = {
            "job_id": job_id,
            "experiment_name": base_group,
            "status": "running",
            "config": req.model_dump(),
            "current_epoch": 0,
            "total_epochs": req.epochs * len(seeds),
            "current_batch": 0,
            "total_batches": 0,
            "latest_loss": None,
            "history": [],
            "best_val_dice": None,
            "best_checkpoint": None,
            "error_message": None,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
        }
        _ACTIVE_JOBS[job_id] = job_state
        _JOB_STOP_EVENTS[job_id] = stop_event
        _LATEST_JOB_ID = job_id
        save_training_job(job_state)

    def _worker() -> None:
        try:
            last_meta: Dict[str, Any] = {}
            for s_idx, seed_val in enumerate(seeds):
                if stop_event.is_set():
                    break
                run_name = base_group if len(seeds) == 1 else f"{base_group}_s{seed_val}"
                tcfg = TrainingConfig(
                    loss_function=req.loss_function,
                    epochs=req.epochs,
                    batch_size=req.batch_size,
                    learning_rate=req.learning_rate,
                    weight_decay=float(cfg_file["training"]["weight_decay"]),
                    early_stopping_patience=req.early_stopping_patience,
                    image_size=req.image_size,
                    base_channels=base_channels,
                    dropout_rate=float(cfg_file["model"]["dropout_rate"]),
                    bilinear=bilinear,
                    gamma_fg=req.gamma_fg,
                    gamma_bg=req.gamma_bg,
                    pm_dice_eps=float(cfg_file["training"]["pm_dice_eps"]),
                    bce_weight=float(cfg_file["training"]["bce_weight"]),
                    dice_weight=float(cfg_file["training"]["dice_weight"]),
                    seed=seed_val,
                    num_workers=0,
                    experiment_name=run_name,
                    experiment_group=base_group,
                    resume_from="models/best_model.pth" if req.resume_from_best else None,
                )

                def _on_batch(ep: int, _total_ep: int, batch: int, total_batches: int, loss_val: float) -> None:
                    with _JOB_LOCK:
                        job = _ACTIVE_JOBS[job_id]
                        job["experiment_name"] = run_name
                        job["current_epoch"] = s_idx * req.epochs + ep
                        job["current_batch"] = batch
                        job["total_batches"] = total_batches
                        job["latest_loss"] = round(float(loss_val), 6)

                def _on_epoch(ep: int, _total_ep: int, row: Dict[str, Any]) -> None:
                    with _JOB_LOCK:
                        job = _ACTIVE_JOBS[job_id]
                        job["current_epoch"] = s_idx * req.epochs + ep
                        if s_idx == 0:
                            job["history"].append(row)
                        prev_best = job.get("best_val_dice")
                        if prev_best is None or row["val_dice"] > prev_best:
                            job["best_val_dice"] = round(float(row["val_dice"]), 6)
                        save_training_job(job)

                res = train_model(
                    tcfg,
                    progress_callback=_on_epoch,
                    batch_callback=_on_batch,
                    stop_event=stop_event,
                )
                last_meta = res["meta"]
                if last_meta.get("epochs_completed", 0) > 0:
                    upsert_experiment(last_meta)
                    if res.get("test_summary"):
                        s = res["test_summary"]
                        eval_id = f"{last_meta['experiment_name']}_test"
                        cfg = load_config()
                        csv_p = resolve_path(cfg["training"]["evaluation_dir"]) / f"{eval_id}_per_image.csv"
                        record_evaluation(eval_id, s, str(csv_p), time.strftime("%Y-%m-%d %H:%M:%S"))

            with _JOB_LOCK:
                job = _ACTIVE_JOBS[job_id]
                job["status"] = "cancelled" if stop_event.is_set() else last_meta.get("status", "completed")
                job["best_val_dice"] = last_meta.get("best_val_dice", job.get("best_val_dice"))
                job["best_checkpoint"] = last_meta.get("best_checkpoint", job.get("best_checkpoint"))
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_training_job(job)
        except Exception as exc:
            with _JOB_LOCK:
                job = _ACTIVE_JOBS[job_id]
                job["status"] = "failed"
                job["error_message"] = str(exc)
                job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save_training_job(job)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    return {"job_id": job_id, "experiment_name": base_group, "status": "running"}


@app.get("/api/training/status")
def training_status_latest() -> Dict[str, Any]:
    with _JOB_LOCK:
        if _LATEST_JOB_ID and _LATEST_JOB_ID in _ACTIVE_JOBS:
            return _sanitize_json(_ACTIVE_JOBS[_LATEST_JOB_ID])

    # Fallback: show latest recorded training_history.csv if no active in-memory job
    cfg = load_config()
    hist_path = resolve_path(cfg["training"]["results_dir"]) / "training_history.csv"
    history: List[Dict[str, Any]] = []
    if hist_path.exists():
        try:
            history = pd.read_csv(hist_path).to_dict(orient="records")
        except Exception:
            history = []

    return _sanitize_json(
        {
            "job_id": None,
            "experiment_name": None,
            "status": "idle",
            "current_epoch": len(history),
            "total_epochs": len(history),
            "current_batch": 0,
            "total_batches": 0,
            "latest_loss": history[-1]["train_loss"] if history else None,
            "history": history,
            "best_val_dice": max((r["val_dice"] for r in history), default=None),
            "best_checkpoint": "models/best_model.pth"
            if resolve_path("models/best_model.pth").exists()
            else None,
            "error_message": None,
        }
    )


@app.get("/api/training/status/{job_id}")
def training_status_by_id(job_id: str) -> Dict[str, Any]:
    with _JOB_LOCK:
        if job_id not in _ACTIVE_JOBS:
            raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
        return _sanitize_json(_ACTIVE_JOBS[job_id])


@app.post("/api/training/cancel/{job_id}")
def cancel_training(job_id: str) -> Dict[str, Any]:
    with _JOB_LOCK:
        if job_id not in _ACTIVE_JOBS:
            raise HTTPException(status_code=404, detail=f"Training job not found: {job_id}")
        job = _ACTIVE_JOBS[job_id]
        if job["status"] != "running":
            return {"job_id": job_id, "status": job["status"], "message": "Job is not running."}
        ev = _JOB_STOP_EVENTS.get(job_id)
        if ev is not None:
            ev.set()
        job["status"] = "cancelling"
        return {"job_id": job_id, "status": "cancelling", "message": "Cancellation requested safely."}


# -----------------------------------------------------------------------------
# Evaluation & Experiments Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/evaluate")
def run_evaluation(req: EvaluateRequest) -> Dict[str, Any]:
    if req.split not in ("test", "val"):
        raise HTTPException(status_code=400, detail="Split must be 'test' or 'val'.")

    ckpt_path = resolve_path(req.checkpoint_path)
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {req.checkpoint_path}")

    exp_slug = ckpt_path.parent.name if ckpt_path.parent.name != "models" else ckpt_path.stem
    eval_id = f"{exp_slug}_{req.split}_{int(round(req.threshold * 100))}"

    res = evaluate_checkpoint(
        checkpoint_path=ckpt_path,
        split=req.split,
        threshold=float(req.threshold),
        save_prefix=eval_id,
    )
    record_evaluation(
        eval_id=eval_id,
        summary=res["summary"],
        csv_path=res["csv_path"],
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )

    return _sanitize_json(
        {
            "eval_id": eval_id,
            "summary": res["summary"],
            "per_image": res["per_image"].to_dict(orient="records"),
            "csv_url": f"/api/evaluations/{eval_id}/csv",
        }
    )


@app.get("/api/evaluations")
def get_evaluations() -> Dict[str, Any]:
    evals = list_evaluations()
    enriched = []
    for item in evals:
        per_image: List[Dict[str, Any]] = []
        csv_path = resolve_path(item["csv_path"]) if item.get("csv_path") else None
        if csv_path and csv_path.exists():
            try:
                per_image = pd.read_csv(csv_path).to_dict(orient="records")
            except Exception:
                per_image = []
        enriched.append(
            {
                **item,
                "per_image": per_image,
                "csv_url": f"/api/evaluations/{item['eval_id']}/csv",
            }
        )
    return _sanitize_json({"evaluations": enriched})


@app.get("/api/evaluations/{eval_id}/csv")
def download_evaluation_csv(eval_id: str) -> FileResponse:
    ev = get_evaluation(eval_id)
    if ev is None or not ev.get("csv_path"):
        raise HTTPException(status_code=404, detail=f"Evaluation not found: {eval_id}")
    csv_path = resolve_path(ev["csv_path"])
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation CSV file missing on disk.")
    return FileResponse(csv_path, media_type="text/csv", filename=csv_path.name)


@app.get("/api/experiments")
def get_experiments() -> Dict[str, Any]:
    exps = list_experiments()
    enriched: List[Dict[str, Any]] = []
    for exp in exps:
        history: List[Dict[str, Any]] = []
        if exp.get("history_csv"):
            hp = resolve_path(exp["history_csv"])
            if hp.exists():
                try:
                    history = pd.read_csv(hp).to_dict(orient="records")
                except Exception:
                    history = []
        enriched.append({**exp, "history": history})
    return _sanitize_json({"experiments": enriched})


@app.get("/api/experiments/compare")
def compare_experiments(names: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    exps = get_experiments()["experiments"]
    if names:
        wanted = {n.strip() for n in names.split(",") if n.strip()}
        exps = [e for e in exps if e["experiment_name"] in wanted]
    return _sanitize_json({"experiments": exps})


# -----------------------------------------------------------------------------
# Research Suite Endpoints: Small-Polyp, Robustness, External, Research Report
# -----------------------------------------------------------------------------
@app.post("/api/evaluate/small-polyp")
def small_polyp_analysis(req: SmallPolypRequest) -> Dict[str, Any]:
    if req.medium_max_pct <= req.small_max_pct:
        raise HTTPException(
            status_code=400, detail="medium_max_pct must be strictly greater than small_max_pct."
        )

    evals = list_evaluations()
    if req.eval_ids:
        evals = [e for e in evals if e["eval_id"] in set(req.eval_ids)]
    else:
        # Default to test split evaluations
        test_evals = [e for e in evals if e.get("split") == "test"]
        evals = test_evals if test_evals else evals[:3]

    comparisons = []
    for ev in evals:
        csv_path = resolve_path(ev["csv_path"]) if ev.get("csv_path") else None
        if not csv_path or not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        groups = compute_small_polyp_breakdown(
            df, small_max_pct=req.small_max_pct, medium_max_pct=req.medium_max_pct
        )
        comparisons.append(
            {
                "eval_id": ev["eval_id"],
                "experiment_name": ev.get("experiment_name"),
                "loss_function": ev.get("loss_function"),
                "split": ev.get("split"),
                "groups": groups,
            }
        )

    return _sanitize_json(
        {
            "small_max_pct": req.small_max_pct,
            "medium_max_pct": req.medium_max_pct,
            "comparisons": comparisons,
        }
    )


@app.post("/api/evaluate/robustness")
def run_robustness(req: RobustnessRequest) -> Dict[str, Any]:
    if req.split not in ("test", "val"):
        raise HTTPException(status_code=400, detail="Robustness split must be 'test' or 'val'.")
    ckpt_path = resolve_path(req.checkpoint_path)
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {req.checkpoint_path}")

    payload = run_robustness_suite(
        checkpoint_path=ckpt_path,
        split=req.split,
        threshold=float(req.threshold),
        max_images=int(req.max_images),
    )
    run_id = f"{payload['experiment_name']}_{req.split}_{int(round(req.threshold * 100))}_{payload['num_images']}"
    record_robustness_run(run_id, payload, time.strftime("%Y-%m-%d %H:%M:%S"))
    return _sanitize_json({"run_id": run_id, **payload})


@app.get("/api/evaluate/robustness")
def get_robustness_runs() -> Dict[str, Any]:
    return _sanitize_json({"runs": list_robustness_runs()})


@app.post("/api/evaluate/external")
def run_external_eval(req: ExternalEvalRequest) -> Dict[str, Any]:
    ckpt_path = resolve_path(req.checkpoint_path)
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {req.checkpoint_path}")

    try:
        res = evaluate_external_dataset(
            checkpoint_path=ckpt_path,
            dataset_dir=req.dataset_dir,
            dataset_name=req.dataset_name,
            threshold=float(req.threshold),
            max_images=req.max_images,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ext_id = f"ext_{uuid.uuid4().hex[:8]}"
    record_external_evaluation(
        ext_id=ext_id,
        summary=res["summary"],
        csv_path=res["csv_path"],
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    return _sanitize_json(
        {
            "ext_id": ext_id,
            "summary": res["summary"],
            "per_image": res["per_image"].to_dict(orient="records"),
        }
    )


@app.get("/api/evaluate/external")
def get_external_evals() -> Dict[str, Any]:
    return _sanitize_json({"external_evaluations": list_external_evaluations()})


@app.post("/api/report/research-pdf")
def export_research_report_pdf() -> Response:
    ds_info = dataset_info()
    exps = get_experiments()["experiments"]
    evals = list_evaluations()
    robust_runs = list_robustness_runs()
    ext_evals = list_external_evaluations()

    small_polyp_rows = None
    preferred_eval = next((e for e in evals if e.get("split") == "test"), evals[0] if evals else None)
    if preferred_eval and preferred_eval.get("csv_path"):
        csv_p = resolve_path(preferred_eval["csv_path"])
        if csv_p.exists():
            try:
                small_polyp_rows = compute_small_polyp_breakdown(pd.read_csv(csv_p))
            except Exception:
                small_polyp_rows = None

    robustness_payload = robust_runs[0]["payload"] if robust_runs else None
    pdf_bytes = generate_research_report_pdf(
        dataset_info=ds_info,
        experiments=exps,
        evaluations=evals,
        small_polyp_rows=small_polyp_rows,
        robustness_payload=robustness_payload,
        external_evaluations=ext_evals,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="polypvision_research_report.pdf"'},
    )

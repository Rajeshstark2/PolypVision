"""Training pipeline for PolypVision U-Net with checkpointing, early stopping, and experiment logging."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PolypSegmentationDataset
from src.losses.pm_dice_loss import LOSS_DISPLAY_NAMES, get_loss_function
from src.models.unet import UNet
from src.training.evaluate import compute_segmentation_metrics, evaluate_checkpoint
from src.utils.config import ensure_project_dirs, load_config, resolve_path
from src.utils.helpers import format_duration, get_device, get_logger, save_json, set_seed, timestamp_id

logger = get_logger("polypvision.train")


@dataclass
class TrainingConfig:
    loss_function: str = "pm_dice"
    epochs: int = 20
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 7
    image_size: int = 256
    base_channels: int = 32
    dropout_rate: float = 0.15
    bilinear: bool = True
    gamma_fg: float = 1.0
    gamma_bg: float = 1.0
    pm_dice_eps: float = 1e-4
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    seed: int = 42
    num_workers: int = 0
    max_train_batches: Optional[int] = None
    max_val_batches: Optional[int] = None
    experiment_name: Optional[str] = None
    experiment_group: Optional[str] = None
    resume_from: Optional[str] = None
    run_test_eval: bool = True


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class TrainingLock:
    """File-based mutex preventing accidental simultaneous training runs."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.acquired = False

    def __enter__(self) -> "TrainingLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                data = json.loads(self.lock_path.read_text(encoding="utf-8"))
                pid = int(data.get("pid", -1))
                if pid == os.getpid() or _is_pid_alive(pid):
                    raise RuntimeError(
                        f"Another training job is already active (PID {pid}, started {data.get('started_at')}). "
                        "Wait for it to finish before starting a new training run."
                    )
            except (json.JSONDecodeError, ValueError):
                pass
            # Stale lock from a crashed process
            self.lock_path.unlink(missing_ok=True)

        payload = {"pid": os.getpid(), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.lock_path.write_text(json.dumps(payload), encoding="utf-8")
        self.acquired = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.acquired and self.lock_path.exists():
            self.lock_path.unlink(missing_ok=True)
            self.acquired = False


def is_training_active() -> Optional[Dict[str, Any]]:
    """Check if a training job is currently running according to the lock file."""
    cfg = load_config()
    lock_path = resolve_path(cfg["training"]["models_dir"]) / ".training.lock"
    if not lock_path.exists():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        pid = int(data.get("pid", -1))
        if _is_pid_alive(pid):
            return data
        lock_path.unlink(missing_ok=True)
    except Exception:
        return None
    return None


def _run_validation_epoch(
    model: UNet,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    val_losses: List[float] = []
    dices: List[float] = []
    ious: List[float] = []
    precisions: List[float] = []
    recalls: List[float] = []

    with torch.no_grad():
        for b_idx, (images, masks) in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = criterion(logits, masks)
            val_losses.append(float(loss.item()))

            probs = torch.sigmoid(logits).cpu().numpy()
            gts = masks.cpu().numpy()
            for i in range(probs.shape[0]):
                pred_bin = (probs[i, 0] >= 0.5).astype(np.uint8)
                gt_bin = (gts[i, 0] > 0.5).astype(np.uint8)
                m = compute_segmentation_metrics(pred_bin, gt_bin, include_hd95=False)
                dices.append(m["dice"])
                ious.append(m["iou"])
                precisions.append(m["precision"])
                recalls.append(m["recall"])

    return {
        "val_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
        "val_dice": float(np.mean(dices)) if dices else 0.0,
        "val_iou": float(np.mean(ious)) if ious else 0.0,
        "val_precision": float(np.mean(precisions)) if precisions else 0.0,
        "val_recall": float(np.mean(recalls)) if recalls else 0.0,
    }


def _update_experiments_registry(record: Dict[str, Any], registry_path: Path) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([record])
    if registry_path.exists():
        existing = pd.read_csv(registry_path)
        existing = existing[existing["experiment_name"] != record["experiment_name"]]
        combined = pd.concat([existing, row_df], ignore_index=True)
    else:
        combined = row_df
    combined.to_csv(registry_path, index=False)


def train_model(
    train_cfg: Optional[TrainingConfig] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    batch_callback: Optional[Callable[[int, int, int, int, float], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Train a U-Net model on Kvasir-SEG and save checkpoints, history, and experiment metrics."""
    app_cfg = load_config()
    ensure_project_dirs(app_cfg)

    if train_cfg is None:
        tr = app_cfg["training"]
        train_cfg = TrainingConfig(
            loss_function=str(tr["loss_function"]),
            epochs=int(tr["epochs"]),
            batch_size=int(tr["batch_size"]),
            learning_rate=float(tr["learning_rate"]),
            weight_decay=float(tr["weight_decay"]),
            early_stopping_patience=int(tr["early_stopping_patience"]),
            image_size=int(app_cfg["dataset"]["image_size"]),
            base_channels=int(app_cfg["model"]["base_channels"]),
            dropout_rate=float(app_cfg["model"]["dropout_rate"]),
            bilinear=bool(app_cfg["model"]["bilinear"]),
            gamma_fg=float(tr.get("pm_dice_gamma_fg", 1.0)),
            gamma_bg=float(tr.get("pm_dice_gamma_bg", 1.0)),
            pm_dice_eps=float(tr.get("pm_dice_eps", 1e-4)),
            bce_weight=float(tr.get("bce_weight", 0.5)),
            dice_weight=float(tr.get("dice_weight", 0.5)),
            seed=int(app_cfg["project"]["seed"]),
            num_workers=int(tr.get("num_workers", 0)),
        )

    set_seed(train_cfg.seed)
    device = get_device()
    if device.type == "cpu":
        logger.warning(
            "CUDA GPU unavailable; training on CPU. Training may take longer than on GPU."
        )

    manifest_path = resolve_path(app_cfg["dataset"]["split_manifest"])
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at {manifest_path}. Run `python scripts/prepare_dataset.py` first."
        )

    models_dir = resolve_path(app_cfg["training"]["models_dir"])
    results_dir = resolve_path(app_cfg["training"]["results_dir"])
    experiments_dir = resolve_path(app_cfg["training"]["experiments_dir"])

    exp_name = train_cfg.experiment_name or f"unet_{train_cfg.loss_function}_{timestamp_id()}"
    exp_dir = experiments_dir / exp_name
    if exp_dir.exists() and (exp_dir / "best_model.pth").exists():
        exp_name = f"{exp_name}_{timestamp_id()}"
        exp_dir = experiments_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    lock_path = models_dir / ".training.lock"

    with TrainingLock(lock_path):
        train_ds = PolypSegmentationDataset(
            manifest_or_csv=manifest_path,
            split="train",
            image_size=train_cfg.image_size,
            is_train=True,
        )
        val_ds = PolypSegmentationDataset(
            manifest_or_csv=manifest_path,
            split="val",
            image_size=train_cfg.image_size,
            is_train=False,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg.batch_size,
            shuffle=True,
            num_workers=train_cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            num_workers=train_cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        model = UNet(
            in_channels=3,
            out_channels=1,
            base_channels=train_cfg.base_channels,
            bilinear=train_cfg.bilinear,
            dropout_rate=train_cfg.dropout_rate,
        ).to(device)

        criterion = get_loss_function(
            name=train_cfg.loss_function,
            gamma_fg=train_cfg.gamma_fg,
            gamma_bg=train_cfg.gamma_bg,
            eps=train_cfg.pm_dice_eps,
            bce_weight=train_cfg.bce_weight,
            dice_weight=train_cfg.dice_weight,
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=train_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, train_cfg.epochs),
            eta_min=max(1e-6, train_cfg.learning_rate * 0.05),
        )

        best_val_dice = -1.0
        best_val_loss = float("inf")
        best_epoch = 0

        if train_cfg.resume_from:
            resume_path = resolve_path(train_cfg.resume_from)
            if resume_path.exists():
                prev_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
                model.load_state_dict(prev_ckpt["model_state_dict"])
                logger.info(
                    "Resumed weights from %s (prev val_dice=%.4f)",
                    resume_path,
                    float(prev_ckpt.get("val_dice", 0.0)),
                )

        param_count = model.count_parameters()
        logger.info(
            "Starting training '%s' | loss=%s | seed=%d | device=%s | train=%d | val=%d | params=%d",
            exp_name,
            train_cfg.loss_function,
            train_cfg.seed,
            device.type,
            len(train_ds),
            len(val_ds),
            param_count,
        )

        epochs_no_improve = 0
        history_rows: List[Dict[str, Any]] = []

        best_ckpt_global = models_dir / "best_model.pth"
        last_ckpt_global = models_dir / "last_model.pth"
        best_ckpt_exp = exp_dir / "best_model.pth"
        last_ckpt_exp = exp_dir / "last_model.pth"
        history_csv_global = results_dir / "training_history.csv"
        history_csv_exp = exp_dir / "training_history.csv"

        total_start = time.perf_counter()
        cancelled = False

        for epoch in range(1, train_cfg.epochs + 1):
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                logger.info("Training cancellation requested before epoch %d.", epoch)
                break

            epoch_start = time.perf_counter()
            model.train()
            batch_losses: List[float] = []
            total_batches = (
                min(len(train_loader), train_cfg.max_train_batches)
                if train_cfg.max_train_batches is not None
                else len(train_loader)
            )

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg.epochs}", leave=False)
            for b_idx, (images, masks) in enumerate(pbar):
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    logger.info("Training cancelled safely during epoch %d batch %d.", epoch, b_idx)
                    break
                if train_cfg.max_train_batches is not None and b_idx >= train_cfg.max_train_batches:
                    break
                images = images.to(device)
                masks = masks.to(device)

                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()

                loss_val = float(loss.item())
                batch_losses.append(loss_val)
                pbar.set_postfix(loss=f"{loss_val:.4f}")
                if batch_callback is not None:
                    batch_callback(epoch, train_cfg.epochs, b_idx + 1, max(1, total_batches), loss_val)

            if cancelled:
                break

            train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
            val_metrics = _run_validation_epoch(
                model, val_loader, criterion, device, max_batches=train_cfg.max_val_batches
            )
            epoch_sec = time.perf_counter() - epoch_start
            scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_metrics["val_loss"], 6),
                "val_dice": round(val_metrics["val_dice"], 6),
                "val_iou": round(val_metrics["val_iou"], 6),
                "val_precision": round(val_metrics["val_precision"], 6),
                "val_recall": round(val_metrics["val_recall"], 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_time_sec": round(epoch_sec, 2),
            }
            history_rows.append(row)

            history_df = pd.DataFrame(history_rows)
            history_df.to_csv(history_csv_global, index=False)
            history_df.to_csv(history_csv_exp, index=False)

            ckpt_payload = {
                "epoch": epoch,
                "experiment_name": exp_name,
                "architecture": "UNet",
                "loss_function": train_cfg.loss_function,
                "loss_display_name": LOSS_DISPLAY_NAMES.get(
                    train_cfg.loss_function, train_cfg.loss_function
                ),
                "image_size": train_cfg.image_size,
                "model_config": {
                    "in_channels": 3,
                    "out_channels": 1,
                    "base_channels": train_cfg.base_channels,
                    "bilinear": train_cfg.bilinear,
                    "dropout_rate": train_cfg.dropout_rate,
                },
                "training_config": asdict(train_cfg),
                "val_dice": val_metrics["val_dice"],
                "val_iou": val_metrics["val_iou"],
                "val_loss": val_metrics["val_loss"],
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }

            torch.save(ckpt_payload, last_ckpt_exp)
            shutil.copy2(last_ckpt_exp, last_ckpt_global)

            improved = val_metrics["val_dice"] > best_val_dice
            if improved:
                best_val_dice = val_metrics["val_dice"]
                best_val_loss = val_metrics["val_loss"]
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(ckpt_payload, best_ckpt_exp)
                # Only update models/best_model.pth if no global checkpoint exists or this run beats it
                should_update_global = True
                if best_ckpt_global.exists():
                    try:
                        prev_ckpt = torch.load(best_ckpt_global, map_location="cpu", weights_only=False)
                        if float(prev_ckpt.get("val_dice", -1.0)) >= best_val_dice:
                            should_update_global = False
                    except Exception:
                        pass
                if should_update_global:
                    shutil.copy2(best_ckpt_exp, best_ckpt_global)
            else:
                epochs_no_improve += 1

            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_dice=%.4f | val_iou=%.4f | time=%.1fs%s",
                epoch,
                train_cfg.epochs,
                train_loss,
                val_metrics["val_loss"],
                val_metrics["val_dice"],
                val_metrics["val_iou"],
                epoch_sec,
                " [BEST]" if improved else "",
            )

            if progress_callback is not None:
                progress_callback(epoch, train_cfg.epochs, row)

            if (
                train_cfg.early_stopping_patience > 0
                and epochs_no_improve >= train_cfg.early_stopping_patience
            ):
                logger.info(
                    "Early stopping triggered at epoch %d (no val_dice improvement for %d epochs).",
                    epoch,
                    train_cfg.early_stopping_patience,
                )
                break

        total_duration_sec = time.perf_counter() - total_start

    # Evaluate the best checkpoint on the held-out test set if at least one epoch finished
    test_summary: Dict[str, Any] = {}
    if train_cfg.run_test_eval and best_ckpt_exp.exists() and len(history_rows) > 0:
        eval_res = evaluate_checkpoint(
            checkpoint_path=best_ckpt_exp,
            split="test",
            save_prefix=f"{exp_name}_test",
        )
        test_summary = eval_res["summary"]

    status_str = "cancelled" if cancelled else "completed"
    meta = {
        "experiment_name": exp_name,
        "experiment_group": train_cfg.experiment_group or exp_name,
        "seed": int(train_cfg.seed),
        "parameter_count": int(param_count),
        "status": status_str,
        "architecture": f"UNet (base={train_cfg.base_channels}, {'bilinear' if train_cfg.bilinear else 'deconv'})",
        "loss_function": train_cfg.loss_function,
        "loss_display_name": LOSS_DISPLAY_NAMES.get(
            train_cfg.loss_function, train_cfg.loss_function
        ),
        "epochs_planned": train_cfg.epochs,
        "epochs_completed": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_dice": round(best_val_dice, 6) if best_val_dice >= 0 else 0.0,
        "best_val_loss": round(best_val_loss, 6) if np.isfinite(best_val_loss) else None,
        "test_dice": round(float(test_summary.get("dice_mean", float("nan"))), 6) if test_summary else None,
        "test_iou": round(float(test_summary.get("iou_mean", float("nan"))), 6) if test_summary else None,
        "test_precision": round(float(test_summary.get("precision_mean", float("nan"))), 6) if test_summary else None,
        "test_recall": round(float(test_summary.get("recall_mean", float("nan"))), 6) if test_summary else None,
        "test_specificity": round(float(test_summary.get("specificity_mean", float("nan"))), 6) if test_summary else None,
        "test_boundary_f1": round(float(test_summary.get("boundary_f1_mean", float("nan"))), 6) if test_summary and test_summary.get("boundary_f1_mean") is not None else None,
        "test_hd95": round(float(test_summary.get("hd95_mean", float("nan"))), 4) if test_summary else None,
        "duration_sec": round(total_duration_sec, 2),
        "duration_human": format_duration(total_duration_sec),
        "device": device.type,
        "batch_size": train_cfg.batch_size,
        "learning_rate": train_cfg.learning_rate,
        "image_size": train_cfg.image_size,
        "base_channels": train_cfg.base_channels,
        "bilinear": train_cfg.bilinear,
        "gamma_fg": train_cfg.gamma_fg,
        "gamma_bg": train_cfg.gamma_bg,
        "best_checkpoint": best_ckpt_exp.relative_to(PROJECT_ROOT).as_posix() if best_ckpt_exp.exists() else None,
        "history_csv": history_csv_exp.relative_to(PROJECT_ROOT).as_posix() if history_csv_exp.exists() else None,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if len(history_rows) > 0:
        save_json(meta, exp_dir / "experiment_meta.json")
        _update_experiments_registry(meta, experiments_dir / "experiments_registry.csv")

    return {
        "meta": meta,
        "history": pd.DataFrame(history_rows),
        "best_checkpoint": str(best_ckpt_exp) if best_ckpt_exp.exists() else None,
        "global_best_checkpoint": str(best_ckpt_global) if best_ckpt_global.exists() else None,
        "test_summary": test_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PolypVision U-Net segmentation model.")
    parser.add_argument(
        "--loss",
        type=str,
        default="pm_dice",
        choices=list(LOSS_DISPLAY_NAMES.keys()),
        help="Loss function to train with.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma-fg", type=float, default=None)
    parser.add_argument("--gamma-bg", type=float, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--name", type=str, default=None, help="Experiment name.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume weights from.")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    args = parser.parse_args()

    app_cfg = load_config()
    tr = app_cfg["training"]
    tcfg = TrainingConfig(
        loss_function=args.loss,
        epochs=args.epochs if args.epochs is not None else int(tr["epochs"]),
        batch_size=args.batch_size if args.batch_size is not None else int(tr["batch_size"]),
        learning_rate=args.lr if args.lr is not None else float(tr["learning_rate"]),
        weight_decay=float(tr["weight_decay"]),
        early_stopping_patience=int(tr["early_stopping_patience"]),
        image_size=int(app_cfg["dataset"]["image_size"]),
        base_channels=args.base_channels
        if args.base_channels is not None
        else int(app_cfg["model"]["base_channels"]),
        dropout_rate=float(app_cfg["model"]["dropout_rate"]),
        bilinear=bool(app_cfg["model"]["bilinear"]),
        gamma_fg=args.gamma_fg
        if args.gamma_fg is not None
        else float(tr.get("pm_dice_gamma_fg", 1.0)),
        gamma_bg=args.gamma_bg
        if args.gamma_bg is not None
        else float(tr.get("pm_dice_gamma_bg", 1.0)),
        pm_dice_eps=float(tr.get("pm_dice_eps", 1e-4)),
        bce_weight=float(tr.get("bce_weight", 0.5)),
        dice_weight=float(tr.get("dice_weight", 0.5)),
        seed=int(app_cfg["project"]["seed"]),
        num_workers=int(tr.get("num_workers", 0)),
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        experiment_name=args.name,
        resume_from=args.resume,
    )

    try:
        result = train_model(tcfg)
        meta = result["meta"]
        print("\nTraining completed:")
        print(f"  Experiment:    {meta['experiment_name']}")
        print(f"  Best Epoch:    {meta['best_epoch']}/{meta['epochs_completed']}")
        print(f"  Best Val Dice: {meta['best_val_dice']:.4f}")
        print(f"  Test Dice:     {meta['test_dice']:.4f}")
        print(f"  Test IoU:      {meta['test_iou']:.4f}")
        print(f"  Duration:      {meta['duration_human']}")
        print(f"  Checkpoint:    {meta['best_checkpoint']}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""SQLite persistence layer for PolypVision AI experiments, jobs, evaluations, and analyses."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config, resolve_path

_DB_LOCK = threading.Lock()


def get_db_path() -> Path:
    cfg = load_config()
    results_dir = resolve_path(cfg["training"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir / "polypvision.db"


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create SQLite schema if missing and synchronize existing CSV/JSON artifacts."""
    with _DB_LOCK, get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_name TEXT PRIMARY KEY,
                status TEXT DEFAULT 'completed',
                architecture TEXT,
                loss_function TEXT,
                loss_display_name TEXT,
                epochs_planned INTEGER,
                epochs_completed INTEGER,
                best_epoch INTEGER,
                best_val_dice REAL,
                best_val_loss REAL,
                test_dice REAL,
                test_iou REAL,
                test_precision REAL,
                test_recall REAL,
                test_specificity REAL,
                test_hd95 REAL,
                duration_sec REAL,
                duration_human TEXT,
                device TEXT,
                batch_size INTEGER,
                learning_rate REAL,
                image_size INTEGER,
                base_channels INTEGER,
                gamma_fg REAL,
                gamma_bg REAL,
                best_checkpoint TEXT,
                history_csv TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS training_jobs (
                job_id TEXT PRIMARY KEY,
                experiment_name TEXT,
                status TEXT,
                config_json TEXT,
                current_epoch INTEGER DEFAULT 0,
                total_epochs INTEGER DEFAULT 0,
                current_batch INTEGER DEFAULT 0,
                total_batches INTEGER DEFAULT 0,
                latest_loss REAL,
                history_json TEXT DEFAULT '[]',
                best_val_dice REAL,
                best_checkpoint TEXT,
                error_message TEXT,
                started_at TEXT,
                finished_at TEXT
            );

            CREATE TABLE IF NOT EXISTS evaluations (
                eval_id TEXT PRIMARY KEY,
                experiment_name TEXT,
                checkpoint_path TEXT,
                loss_function TEXT,
                split TEXT,
                threshold REAL,
                num_images INTEGER,
                summary_json TEXT,
                csv_path TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                filename TEXT,
                checkpoint_path TEXT,
                loss_function TEXT,
                threshold REAL,
                polyp_area_pct REAL,
                mean_polyp_prob REAL,
                max_prob REAL,
                processing_time_ms REAL,
                has_ground_truth INTEGER,
                metrics_json TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS robustness_runs (
                run_id TEXT PRIMARY KEY,
                experiment_name TEXT,
                checkpoint_path TEXT,
                loss_function TEXT,
                split TEXT,
                num_images INTEGER,
                payload_json TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS external_evaluations (
                ext_id TEXT PRIMARY KEY,
                dataset_name TEXT,
                dataset_dir TEXT,
                experiment_name TEXT,
                checkpoint_path TEXT,
                num_images INTEGER,
                summary_json TEXT,
                csv_path TEXT,
                created_at TEXT
            );
            """
        )

        # Safe additive migrations for existing polypvision.db files
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()
        }
        for col_name, col_type in (
            ("experiment_group", "TEXT"),
            ("seed", "INTEGER"),
            ("parameter_count", "INTEGER"),
            ("test_boundary_f1", "REAL"),
        ):
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE experiments ADD COLUMN {col_name} {col_type}")

        analysis_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()
        }
        for col_name, col_type in (
            ("width", "INTEGER"),
            ("height", "INTEGER"),
            ("prob_min", "REAL"),
            ("saved_dir", "TEXT"),
        ):
            if col_name not in analysis_cols:
                conn.execute(f"ALTER TABLE analyses ADD COLUMN {col_name} {col_type}")

    sync_existing_artifacts()


def _safe_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return None
    return float(val)


def _safe_int(val: Any) -> Optional[int]:
    if val is None or pd.isna(val):
        return None
    return int(val)


def upsert_experiment(meta: Dict[str, Any]) -> None:
    with _DB_LOCK, get_conn() as conn:
        conn.execute(
            """
            INSERT INTO experiments (
                experiment_name, experiment_group, seed, parameter_count, status, architecture, loss_function, loss_display_name,
                epochs_planned, epochs_completed, best_epoch, best_val_dice, best_val_loss,
                test_dice, test_iou, test_precision, test_recall, test_specificity, test_boundary_f1, test_hd95,
                duration_sec, duration_human, device, batch_size, learning_rate,
                image_size, base_channels, gamma_fg, gamma_bg, best_checkpoint, history_csv, created_at
            ) VALUES (
                :experiment_name, :experiment_group, :seed, :parameter_count, :status, :architecture, :loss_function, :loss_display_name,
                :epochs_planned, :epochs_completed, :best_epoch, :best_val_dice, :best_val_loss,
                :test_dice, :test_iou, :test_precision, :test_recall, :test_specificity, :test_boundary_f1, :test_hd95,
                :duration_sec, :duration_human, :device, :batch_size, :learning_rate,
                :image_size, :base_channels, :gamma_fg, :gamma_bg, :best_checkpoint, :history_csv, :created_at
            )
            ON CONFLICT(experiment_name) DO UPDATE SET
                experiment_group=excluded.experiment_group,
                seed=excluded.seed,
                parameter_count=excluded.parameter_count,
                status=excluded.status,
                architecture=excluded.architecture,
                loss_function=excluded.loss_function,
                loss_display_name=excluded.loss_display_name,
                epochs_planned=excluded.epochs_planned,
                epochs_completed=excluded.epochs_completed,
                best_epoch=excluded.best_epoch,
                best_val_dice=excluded.best_val_dice,
                best_val_loss=excluded.best_val_loss,
                test_dice=excluded.test_dice,
                test_iou=excluded.test_iou,
                test_precision=excluded.test_precision,
                test_recall=excluded.test_recall,
                test_specificity=excluded.test_specificity,
                test_boundary_f1=excluded.test_boundary_f1,
                test_hd95=excluded.test_hd95,
                duration_sec=excluded.duration_sec,
                duration_human=excluded.duration_human,
                device=excluded.device,
                batch_size=excluded.batch_size,
                learning_rate=excluded.learning_rate,
                image_size=excluded.image_size,
                base_channels=excluded.base_channels,
                gamma_fg=excluded.gamma_fg,
                gamma_bg=excluded.gamma_bg,
                best_checkpoint=excluded.best_checkpoint,
                history_csv=excluded.history_csv,
                created_at=excluded.created_at
            """,
            {
                "experiment_name": str(meta.get("experiment_name")),
                "experiment_group": str(meta.get("experiment_group") or meta.get("experiment_name")),
                "seed": _safe_int(meta.get("seed")) or 42,
                "parameter_count": _safe_int(meta.get("parameter_count")),
                "status": str(meta.get("status", "completed")),
                "architecture": str(meta.get("architecture", "UNet")),
                "loss_function": str(meta.get("loss_function", "")),
                "loss_display_name": str(meta.get("loss_display_name", "")),
                "epochs_planned": _safe_int(meta.get("epochs_planned")),
                "epochs_completed": _safe_int(meta.get("epochs_completed")),
                "best_epoch": _safe_int(meta.get("best_epoch")),
                "best_val_dice": _safe_float(meta.get("best_val_dice")),
                "best_val_loss": _safe_float(meta.get("best_val_loss")),
                "test_dice": _safe_float(meta.get("test_dice")),
                "test_iou": _safe_float(meta.get("test_iou")),
                "test_precision": _safe_float(meta.get("test_precision")),
                "test_recall": _safe_float(meta.get("test_recall")),
                "test_specificity": _safe_float(meta.get("test_specificity")),
                "test_boundary_f1": _safe_float(meta.get("test_boundary_f1")),
                "test_hd95": _safe_float(meta.get("test_hd95")),
                "duration_sec": _safe_float(meta.get("duration_sec")),
                "duration_human": str(meta.get("duration_human", "")),
                "device": str(meta.get("device", "")),
                "batch_size": _safe_int(meta.get("batch_size")),
                "learning_rate": _safe_float(meta.get("learning_rate")),
                "image_size": _safe_int(meta.get("image_size")),
                "base_channels": _safe_int(meta.get("base_channels")),
                "gamma_fg": _safe_float(meta.get("gamma_fg")),
                "gamma_bg": _safe_float(meta.get("gamma_bg")),
                "best_checkpoint": meta.get("best_checkpoint"),
                "history_csv": meta.get("history_csv"),
                "created_at": str(meta.get("created_at", "")),
            },
        )


def sync_existing_artifacts() -> None:
    """Import existing experiments_registry.csv and evaluation summaries into SQLite."""
    cfg = load_config()
    reg_path = resolve_path(cfg["training"]["experiments_dir"]) / "experiments_registry.csv"
    if reg_path.exists():
        try:
            df = pd.read_csv(reg_path)
            for _, row in df.iterrows():
                upsert_experiment(row.to_dict())
        except Exception:
            pass

    eval_dir = resolve_path(cfg["training"]["evaluation_dir"])
    if eval_dir.exists():
        for summary_path in sorted(eval_dir.glob("*_summary.json")):
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                eval_id = summary_path.stem.replace("_summary", "")
                csv_path = summary_path.with_name(f"{eval_id}_per_image.csv")
                with _DB_LOCK, get_conn() as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO evaluations (
                            eval_id, experiment_name, checkpoint_path, loss_function,
                            split, threshold, num_images, summary_json, csv_path, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            eval_id,
                            str(summary.get("experiment_name", eval_id)),
                            str(summary.get("checkpoint_path", "")),
                            str(summary.get("loss_function", "")),
                            str(summary.get("split", "test")),
                            float(summary.get("threshold", 0.5)),
                            int(summary.get("num_images", 0)),
                            json.dumps(summary),
                            csv_path.relative_to(PROJECT_ROOT).as_posix() if csv_path.exists() else str(csv_path),
                            "",
                        ),
                    )
            except Exception:
                continue


def list_experiments() -> List[Dict[str, Any]]:
    with _DB_LOCK, get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM experiments ORDER BY created_at DESC, experiment_name ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def save_training_job(job: Dict[str, Any]) -> None:
    with _DB_LOCK, get_conn() as conn:
        conn.execute(
            """
            INSERT INTO training_jobs (
                job_id, experiment_name, status, config_json,
                current_epoch, total_epochs, current_batch, total_batches,
                latest_loss, history_json, best_val_dice, best_checkpoint,
                error_message, started_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                experiment_name=excluded.experiment_name,
                status=excluded.status,
                current_epoch=excluded.current_epoch,
                total_epochs=excluded.total_epochs,
                current_batch=excluded.current_batch,
                total_batches=excluded.total_batches,
                latest_loss=excluded.latest_loss,
                history_json=excluded.history_json,
                best_val_dice=excluded.best_val_dice,
                best_checkpoint=excluded.best_checkpoint,
                error_message=excluded.error_message,
                finished_at=excluded.finished_at
            """,
            (
                job["job_id"],
                job.get("experiment_name"),
                job["status"],
                json.dumps(job.get("config", {})),
                int(job.get("current_epoch", 0)),
                int(job.get("total_epochs", 0)),
                int(job.get("current_batch", 0)),
                int(job.get("total_batches", 0)),
                job.get("latest_loss"),
                json.dumps(job.get("history", [])),
                job.get("best_val_dice"),
                job.get("best_checkpoint"),
                job.get("error_message"),
                job.get("started_at"),
                job.get("finished_at"),
            ),
        )


def record_evaluation(
    eval_id: str,
    summary: Dict[str, Any],
    csv_path: str,
    created_at: str,
) -> None:
    rel_csv = csv_path
    try:
        rel_csv = Path(csv_path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        pass
    with _DB_LOCK, get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO evaluations (
                eval_id, experiment_name, checkpoint_path, loss_function,
                split, threshold, num_images, summary_json, csv_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_id,
                str(summary.get("experiment_name", eval_id)),
                str(summary.get("checkpoint_path", "")),
                str(summary.get("loss_function", "")),
                str(summary.get("split", "test")),
                float(summary.get("threshold", 0.5)),
                int(summary.get("num_images", 0)),
                json.dumps(summary),
                rel_csv,
                created_at,
            ),
        )


def list_evaluations() -> List[Dict[str, Any]]:
    with _DB_LOCK, get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM evaluations ORDER BY rowid DESC"
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["summary"] = json.loads(item.pop("summary_json") or "{}")
        out.append(item)
    return out


def get_evaluation(eval_id: str) -> Optional[Dict[str, Any]]:
    with _DB_LOCK, get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM evaluations WHERE eval_id = ?", (eval_id,)
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["summary"] = json.loads(item.pop("summary_json") or "{}")
    return item


def record_analysis(record: Dict[str, Any]) -> None:
    with _DB_LOCK, get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analyses (
                analysis_id, filename, checkpoint_path, loss_function, threshold,
                polyp_area_pct, mean_polyp_prob, max_prob, processing_time_ms,
                has_ground_truth, metrics_json, created_at, width, height, prob_min, saved_dir
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["analysis_id"],
                record["filename"],
                record["checkpoint_path"],
                record["loss_function"],
                float(record["threshold"]),
                float(record["polyp_area_pct"]),
                float(record["mean_polyp_prob"]),
                float(record["max_prob"]),
                float(record["processing_time_ms"]),
                1 if record.get("metrics") is not None else 0,
                json.dumps(record.get("metrics")) if record.get("metrics") is not None else None,
                record["created_at"],
                record.get("width"),
                record.get("height"),
                record.get("prob_min"),
                record.get("saved_dir"),
            ),
        )


def list_analyses(limit: int = 50) -> List[Dict[str, Any]]:
    with _DB_LOCK, get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM analyses WHERE saved_dir IS NOT NULL ORDER BY rowid DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        saved_dir = item.get("saved_dir")
        if not saved_dir or not (resolve_path(saved_dir) / "original.png").exists():
            continue
        raw_m = item.pop("metrics_json", None)
        item["metrics"] = json.loads(raw_m) if raw_m else None
        out.append(item)
    return out


def get_analysis(analysis_id: str) -> Optional[Dict[str, Any]]:
    with _DB_LOCK, get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,)
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    raw_m = item.pop("metrics_json", None)
    item["metrics"] = json.loads(raw_m) if raw_m else None
    return item


def delete_analysis(analysis_id: str) -> bool:
    import shutil

    item = get_analysis(analysis_id)
    if item is None:
        return False
    saved_dir = item.get("saved_dir")
    if saved_dir:
        target = resolve_path(saved_dir)
        if target.exists() and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
    with _DB_LOCK, get_conn() as conn:
        conn.execute("DELETE FROM analyses WHERE analysis_id = ?", (analysis_id,))
    return True


def record_robustness_run(run_id: str, payload: Dict[str, Any], created_at: str) -> None:
    with _DB_LOCK, get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO robustness_runs (
                run_id, experiment_name, checkpoint_path, loss_function,
                split, num_images, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(payload.get("experiment_name", "")),
                str(payload.get("checkpoint_path", "")),
                str(payload.get("loss_function", "")),
                str(payload.get("split", "test")),
                int(payload.get("num_images", 0)),
                json.dumps(payload),
                created_at,
            ),
        )


def list_robustness_runs() -> List[Dict[str, Any]]:
    with _DB_LOCK, get_conn() as conn:
        rows = conn.execute("SELECT * FROM robustness_runs ORDER BY rowid DESC").fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["payload"] = json.loads(item.pop("payload_json") or "{}")
        out.append(item)
    return out


def record_external_evaluation(
    ext_id: str, summary: Dict[str, Any], csv_path: str, created_at: str
) -> None:
    rel_csv = csv_path
    try:
        rel_csv = Path(csv_path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        pass
    with _DB_LOCK, get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO external_evaluations (
                ext_id, dataset_name, dataset_dir, experiment_name,
                checkpoint_path, num_images, summary_json, csv_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ext_id,
                str(summary.get("dataset_name", "")),
                str(summary.get("dataset_dir", "")),
                str(summary.get("experiment_name", "")),
                str(summary.get("checkpoint_path", "")),
                int(summary.get("num_images", 0)),
                json.dumps(summary),
                rel_csv,
                created_at,
            ),
        )


def list_external_evaluations() -> List[Dict[str, Any]]:
    with _DB_LOCK, get_conn() as conn:
        rows = conn.execute("SELECT * FROM external_evaluations ORDER BY rowid DESC").fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["summary"] = json.loads(item.pop("summary_json") or "{}")
        out.append(item)
    return out

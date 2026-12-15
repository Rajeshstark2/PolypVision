"""Configuration loading and path resolution for PolypVision AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

# Project root is two levels above src/utils/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        cfg: Dict[str, Any] = yaml.safe_load(handle) or {}

    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the PolypVision project root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def ensure_project_dirs(cfg: Dict[str, Any] | None = None) -> None:
    """Ensure all standard project directories exist."""
    cfg = cfg or load_config()
    ds = cfg.get("dataset", {})
    tr = cfg.get("training", {})

    dirs = [
        ds.get("raw_dir", "data/raw"),
        ds.get("processed_dir", "data/processed"),
        ds.get("splits_dir", "data/splits"),
        tr.get("models_dir", "models"),
        tr.get("results_dir", "results"),
        tr.get("experiments_dir", "results/experiments"),
        tr.get("evaluation_dir", "results/evaluation"),
        "assets",
    ]
    for d in dirs:
        resolve_path(d).mkdir(parents=True, exist_ok=True)

"""Shared utilities: reproducibility seeding, device selection, logging, formatting."""

from __future__ import annotations

import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np


def get_logger(name: str = "polypvision", log_file: str | Path | None = None) -> logging.Logger:
    """Create or retrieve a configured logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_gpu: bool = True):
    """Select CUDA device when available, otherwise fall back to CPU."""
    import torch

    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_info() -> Dict[str, Any]:
    """Return human-readable compute device diagnostics."""
    import torch

    cuda_available = torch.cuda.is_available()
    info: Dict[str, Any] = {
        "device": "cuda" if cuda_available else "cpu",
        "cuda_available": cuda_available,
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "cpu_count": os.cpu_count() or 1,
    }
    return info


def format_duration(seconds: float) -> str:
    """Format duration in seconds into a readable string."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:.0f}s"
    hours, rem_m = divmod(minutes, 60)
    return f"{int(hours)}h {int(rem_m)}m"


def timestamp_id() -> str:
    """Generate a compact filesystem-safe UTC/local timestamp identifier."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: Dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to JSON with indentation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
    return target


def load_json(path: str | Path) -> Dict[str, Any]:
    """Read a JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)

"""Download and extract the official Kvasir-SEG dataset (~44.1 MB).

Dataset citation:
Jha, D. et al. (2020). Kvasir-SEG: A Segmented Polyp Dataset.
MultiMedia Modeling, pp. 451-462. https://doi.org/10.1007/978-3-030-37734-2_37
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import ensure_project_dirs, load_config, resolve_path
from src.utils.helpers import get_logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
logger = get_logger("polypvision.download")


def _directory_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            if fp.is_file():
                total += fp.stat().st_size
    return total


def detect_dataset_folders(search_root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Automatically detect image and mask folders inside an extracted directory.

    Does not assume fixed folder names; inspects candidate folders containing
    image files and distinguishes image vs mask directories by folder naming
    and pixel characteristics if needed.
    """
    if not search_root.exists():
        return None, None

    candidate_dirs: List[Tuple[Path, List[Path]]] = []
    for root, _, files in os.walk(search_root):
        dir_path = Path(root)
        # Skip macOS metadata or bbox JSON/auxiliary folders
        if "__MACOSX" in dir_path.parts or "bbox" in dir_path.name.lower():
            continue
        img_files = [
            dir_path / f
            for f in files
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS and not f.startswith(".")
        ]
        if len(img_files) >= 10:
            candidate_dirs.append((dir_path, sorted(img_files)))

    if not candidate_dirs:
        return None, None

    image_dir: Optional[Path] = None
    mask_dir: Optional[Path] = None

    for dir_path, _ in candidate_dirs:
        name_lower = dir_path.name.lower()
        if "mask" in name_lower or "gt" in name_lower or "ground" in name_lower:
            mask_dir = dir_path
        elif "image" in name_lower or "img" in name_lower:
            image_dir = dir_path

    # Fallback heuristic based on pixel saturation/binary nature if folder names are non-standard
    if (image_dir is None or mask_dir is None) and len(candidate_dirs) >= 2:
        import cv2
        import numpy as np

        scored: List[Tuple[float, Path]] = []
        for dir_path, files in candidate_dirs:
            sample = cv2.imread(str(files[0]))
            if sample is None:
                continue
            # Masks typically have near-binary values (0 or 255) across channels
            near_binary = np.mean((sample < 20) | (sample > 235))
            scored.append((float(near_binary), dir_path))
        scored.sort(key=lambda item: item[0])
        if len(scored) >= 2:
            if image_dir is None:
                image_dir = scored[0][1]
            if mask_dir is None:
                mask_dir = scored[-1][1]

    return image_dir, mask_dir


def is_valid_zip(zip_path: Path) -> bool:
    """Verify zip archive exists, is non-empty, and passes CRC check."""
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return zf.testzip() is None and len(zf.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def download_file_resumable(url: str, dest_path: Path, max_size_mb: float = 1000.0) -> Path:
    """Download a file with HTTP Range resume support and strict size limits."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    existing_size = part_path.stat().st_size if part_path.exists() else 0
    headers: Dict[str, str] = {"User-Agent": "PolypVision-AI/1.0"}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    max_bytes = int(max_size_mb * 1024 * 1024)

    try:
        with requests.get(url, headers=headers, stream=True, timeout=30) as response:
            if response.status_code == 416:
                # Already completely downloaded in .part
                for _ in range(5):
                    try:
                        part_path.replace(dest_path)
                        break
                    except PermissionError:
                        time.sleep(0.5)
                else:
                    part_path.replace(dest_path)
                return dest_path

            response.raise_for_status()

            is_resumed = response.status_code == 206 and existing_size > 0
            mode = "ab" if is_resumed else "wb"
            if not is_resumed:
                existing_size = 0

            content_length = int(response.headers.get("Content-Length", 0))
            total_size = existing_size + content_length if content_length > 0 else 0

            if total_size > max_bytes:
                raise RuntimeError(
                    f"Download aborted: archive size ({total_size / (1024*1024):.1f} MB) "
                    f"exceeds maximum allowed limit ({max_size_mb:.0f} MB)."
                )

            logger.info(
                "Downloading Kvasir-SEG from %s (resume=%s, existing=%.2f MB)...",
                url,
                is_resumed,
                existing_size / (1024 * 1024),
            )

            downloaded = existing_size
            with open(part_path, mode) as handle, tqdm(
                total=total_size if total_size > 0 else None,
                initial=existing_size,
                unit="B",
                unit_scale=True,
                desc="kvasir-seg.zip",
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 64):
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise RuntimeError(
                            f"Download aborted: stream exceeded {max_size_mb:.0f} MB limit."
                        )
                    handle.write(chunk)
                    progress.update(len(chunk))

        part_path.replace(dest_path)
        return dest_path
    except requests.exceptions.SSLError as ssl_exc:
        # On Windows, certifi may lack an intermediate CA that the OS TLS store (Schannel) resolves via AIA.
        curl_bin = shutil.which("curl.exe") or shutil.which("curl")
        if curl_bin:
            logger.warning(
                "Python certifi SSL check failed (%s); falling back to system curl with OS TLS verification.",
                ssl_exc,
            )
            cmd = [
                curl_bin,
                "--fail",
                "--location",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--speed-limit",
                "2048",
                "--speed-time",
                "12",
                "-C",
                "-",
                "--output",
                str(part_path),
                url,
            ]
            proc = None
            for attempt in range(1, 11):
                prev_size = part_path.stat().st_size if part_path.exists() else 0
                proc = subprocess.run(cmd, check=False)
                if proc.returncode == 0 and part_path.exists():
                    break
                curr_size = part_path.stat().st_size if part_path.exists() else 0
                logger.warning(
                    "curl attempt %d/10 ended (code=%s, %.2f MB -> %.2f MB); resuming...",
                    attempt,
                    proc.returncode,
                    prev_size / (1024 * 1024),
                    curr_size / (1024 * 1024),
                )
            if proc is not None and proc.returncode == 0 and part_path.exists():
                if part_path.stat().st_size > max_bytes:
                    part_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Download aborted: archive exceeds {max_size_mb:.0f} MB limit."
                    )
                for _ in range(5):
                    try:
                        part_path.replace(dest_path)
                        break
                    except PermissionError:
                        time.sleep(0.5)
                else:
                    part_path.replace(dest_path)
                return dest_path
        manual_msg = (
            f"\nFailed to download Kvasir-SEG automatically (SSL error): {ssl_exc}\n"
            "Manual download instructions:\n"
            "  1. Visit https://datasets.simula.no/kvasir-seg/\n"
            "  2. Download kvasir-seg.zip (~44.1 MB)\n"
            f"  3. Place the archive at: {dest_path}\n"
            "  4. Re-run: python scripts/download_dataset.py\n"
        )
        raise RuntimeError(manual_msg) from ssl_exc
    except requests.RequestException as exc:
        manual_msg = (
            f"\nFailed to download Kvasir-SEG automatically: {exc}\n"
            "Manual download instructions:\n"
            "  1. Visit https://datasets.simula.no/kvasir-seg/\n"
            "  2. Download kvasir-seg.zip (~44.1 MB)\n"
            f"  3. Place the archive at: {dest_path}\n"
            "  4. Re-run: python scripts/download_dataset.py\n"
        )
        raise RuntimeError(manual_msg) from exc


def extract_dataset(zip_path: Path, extract_dir: Path, max_size_mb: float = 1000.0) -> Path:
    """Safely extract zip archive into extract_dir and verify size limit."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(max_size_mb * 1024 * 1024)

    with zipfile.ZipFile(zip_path, "r") as zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > max_bytes:
            raise RuntimeError(
                f"Extracted dataset size ({total_uncompressed / (1024*1024):.1f} MB) "
                f"exceeds maximum limit ({max_size_mb:.0f} MB)."
            )
        logger.info("Extracting %s into %s...", zip_path.name, extract_dir)
        for member in tqdm(zf.infolist(), desc="Extracting", unit="files"):
            # Guard against zip-slip path traversal
            member_path = (extract_dir / member.filename).resolve()
            if not str(member_path).startswith(str(extract_dir.resolve())):
                raise RuntimeError(f"Unsafe zip path detected: {member.filename}")
            zf.extract(member, extract_dir)

    return extract_dir


def download_and_extract(force: bool = False) -> Dict[str, str]:
    """Ensure Kvasir-SEG is downloaded and extracted under data/raw/."""
    cfg = load_config()
    ensure_project_dirs(cfg)
    ds = cfg["dataset"]

    raw_dir = resolve_path(ds["raw_dir"])
    zip_path = raw_dir / "kvasir-seg.zip"
    extract_dir = raw_dir / "extracted"
    max_size_mb = float(ds.get("max_dataset_size_mb", 1000))

    if not force:
        img_dir, mask_dir = detect_dataset_folders(extract_dir)
        if img_dir is not None and mask_dir is not None:
            size_mb = _directory_size_bytes(raw_dir) / (1024 * 1024)
            logger.info(
                "Existing extracted Kvasir-SEG found (images=%s, masks=%s, raw_size=%.2f MB). Skipping download.",
                img_dir,
                mask_dir,
                size_mb,
            )
            return {
                "zip_path": str(zip_path),
                "extract_dir": str(extract_dir),
                "image_dir": str(img_dir),
                "mask_dir": str(mask_dir),
            }

    if force or not is_valid_zip(zip_path):
        download_file_resumable(ds["url"], zip_path, max_size_mb=max_size_mb)
        if not is_valid_zip(zip_path):
            raise RuntimeError(
                f"Downloaded archive at {zip_path} is corrupted or incomplete. "
                "Delete it and re-run download_dataset.py."
            )
    else:
        logger.info("Valid archive already exists at %s. Skipping download.", zip_path)

    extract_dataset(zip_path, extract_dir, max_size_mb=max_size_mb)
    img_dir, mask_dir = detect_dataset_folders(extract_dir)
    if img_dir is None or mask_dir is None:
        raise RuntimeError(
            f"Could not automatically locate image and mask directories inside {extract_dir}."
        )

    raw_size_mb = _directory_size_bytes(raw_dir) / (1024 * 1024)
    if raw_size_mb > max_size_mb:
        raise RuntimeError(f"Raw dataset size {raw_size_mb:.1f} MB exceeds {max_size_mb:.0f} MB limit.")

    logger.info("Detected image folder: %s", img_dir)
    logger.info("Detected mask folder:  %s", mask_dir)
    logger.info("Total raw dataset size: %.2f MB", raw_size_mb)

    return {
        "zip_path": str(zip_path),
        "extract_dir": str(extract_dir),
        "image_dir": str(img_dir),
        "mask_dir": str(mask_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and extract the Kvasir-SEG dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract even if present.")
    args = parser.parse_args()

    try:
        info = download_and_extract(force=args.force)
        print("Kvasir-SEG download and extraction succeeded:")
        for key, val in info.items():
            print(f"  {key}: {val}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

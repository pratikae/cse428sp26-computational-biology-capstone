#!/usr/bin/env python3
"""
Download OCT datasets for OCTCube fine-tuning reproduction.

Selected datasets (all publicly accessible, no auth required):
  1. Glaucoma Detection (Zenodo 1481223) — 0.46 GB
  2. OIMHS Macular Hole (Figshare 23508453) — 0.98 GB
  3. DUKE14 Srinivasan 2014 (Duke BOE) — size TBD

Usage:
    python3 download_datasets.py [--dry-run]
"""

import argparse
import hashlib
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import urlretrieve, urlopen
from urllib.error import URLError

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"

DATASETS = {
    "glaucoma": {
        "url": "https://zenodo.org/api/records/1481223/files/glaucoma_detection.zip/content",
        "filename": "glaucoma_detection.zip",
        "expected_size_gb": 0.46,
        "dest_dir": RAW_DIR / "glaucoma",
        "description": "OCT volumes for glaucoma detection (Zenodo 1481223)",
    },
    "oimhs": {
        "url": "https://ndownloader.figshare.com/files/42522673",
        "filename": "OIMHS_dataset.zip",
        "expected_size_gb": 0.98,
        "dest_dir": RAW_DIR / "oimhs",
        "description": "OIMHS macular hole segmentation dataset (Figshare 23508453)",
    },
    "duke14": {
        "url": "http://www.duke.edu/~sf59/Datasets/2014_BOE_Srinivasan.zip",
        "filename": "DUKE14_Srinivasan_BOE_2014.zip",
        "expected_size_gb": None,  # unknown until download
        "dest_dir": RAW_DIR / "duke14",
        "description": "DUKE 2014 Srinivasan BOE OCT dataset (AMD/DME/Normal)",
    },
}


def human_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


class ProgressBar:
    def __init__(self, filename: str):
        self.filename = filename
        self.start = time.time()
        self.last_print = 0

    def __call__(self, blocks_done: int, block_size: int, total_size: int):
        downloaded = blocks_done * block_size
        now = time.time()
        if now - self.last_print < 2 and downloaded < total_size:
            return
        self.last_print = now
        elapsed = now - self.start
        speed = downloaded / elapsed if elapsed > 0 else 0
        if total_size > 0:
            pct = min(100, downloaded / total_size * 100)
            bar = "#" * int(pct / 2) + "-" * (50 - int(pct / 2))
            eta = (total_size - downloaded) / speed if speed > 0 else 0
            print(
                f"\r  [{bar}] {pct:5.1f}%  {human_size(downloaded)} / {human_size(total_size)}"
                f"  {human_size(int(speed))}/s  ETA {eta:.0f}s",
                end="",
                flush=True,
            )
        else:
            print(f"\r  Downloaded {human_size(downloaded)}  {human_size(int(speed))}/s", end="", flush=True)


def download_file(url: str, dest_path: Path) -> bool:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    print(f"  -> {dest_path.name}")
    try:
        progress = ProgressBar(dest_path.name)
        urlretrieve(url, tmp_path, reporthook=progress)
        print()  # newline after progress bar
        tmp_path.rename(dest_path)
        return True
    except (URLError, OSError) as e:
        print(f"\n  ERROR: {e}")
        tmp_path.unlink(missing_ok=True)
        return False


def extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting {zip_path.name} -> {dest_dir.name}/")
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        print(f"  Archive contains {len(members)} entries")
        zf.extractall(dest_dir)
        extracted = [dest_dir / m for m in members]
    print(f"  Extraction complete.")
    return extracted


def summarize_dir(path: Path, label: str):
    if not path.exists():
        print(f"  {label}: directory not found")
        return
    files = list(path.rglob("*"))
    total_bytes = sum(f.stat().st_size for f in files if f.is_file())
    exts: dict[str, int] = {}
    for f in files:
        if f.is_file():
            exts[f.suffix.lower()] = exts.get(f.suffix.lower(), 0) + 1
    print(f"\n  [{label}] {path}")
    print(f"    Total size : {human_size(total_bytes)}")
    print(f"    Files      : {sum(exts.values())}")
    print(f"    By extension: {dict(sorted(exts.items(), key=lambda x: -x[1]))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print plan without downloading")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS.keys()),
        default=list(DATASETS.keys()),
        help="Which datasets to download (default: all)",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nOCTCube dataset downloader")
    print(f"Target directory: {RAW_DIR}\n")

    results = {}
    for name in args.datasets:
        cfg = DATASETS[name]
        print(f"{'='*60}")
        print(f"Dataset : {name}")
        print(f"Desc    : {cfg['description']}")
        if cfg["expected_size_gb"]:
            print(f"Size    : ~{cfg['expected_size_gb']} GB")
        print(f"URL     : {cfg['url']}")

        zip_path = cfg["dest_dir"] / cfg["filename"]

        if args.dry_run:
            print("  [dry-run] skipping download")
            continue

        # Download
        if zip_path.exists():
            print(f"  Already downloaded: {zip_path}")
        else:
            print(f"  Downloading...")
            ok = download_file(cfg["url"], zip_path)
            if not ok:
                results[name] = "FAILED (download)"
                continue

        # Extract
        extracted_marker = cfg["dest_dir"] / ".extracted"
        if extracted_marker.exists():
            print(f"  Already extracted (found .extracted marker)")
        else:
            try:
                extract_zip(zip_path, cfg["dest_dir"])
                extracted_marker.touch()
            except zipfile.BadZipFile as e:
                print(f"  ERROR extracting: {e}")
                results[name] = "FAILED (extraction)"
                continue

        results[name] = "OK"

    # Summary
    print(f"\n{'='*60}")
    print("DOWNLOAD SUMMARY")
    print(f"{'='*60}")
    for name in args.datasets:
        if args.dry_run:
            cfg = DATASETS[name]
            size_str = f"~{cfg['expected_size_gb']} GB" if cfg["expected_size_gb"] else "size unknown"
            print(f"  {name:12s}  [dry-run]  {size_str}")
        else:
            status = results.get(name, "SKIPPED")
            print(f"  {name:12s}  {status}")
            if status == "OK":
                summarize_dir(DATASETS[name]["dest_dir"], name)

    print()


if __name__ == "__main__":
    main()

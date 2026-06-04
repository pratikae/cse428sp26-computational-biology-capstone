#!/usr/bin/env python3
"""
OCTCube preprocessing pipeline.

Steps per volume:
  1. Float conversion + percentile intensity clipping (1e-4, 0.9999 percentiles)
  2. Foreground extraction on Y-axis (depth) via OTSU threshold -> crop
  3. Z-axis interpolation to dataset-specific target
  4. Resize every slice to dataset-specific spatial dimensions

Output shapes (hard-coded):
  Glaucoma : (64, 128, 128)  -- Z stays at 64, spatial resized to 128x128
  OIMHS    : (17, 256, 256)  -- Z interpolated to 17, spatial resized to 256x256

OIMHS labels (3-class, Stage 1 dropped):
  Stage 2 -> 0  (16 volumes)
  Stage 3 -> 1  (34 volumes)
  Stage 4 -> 2  (74 volumes)

Glaucoma labels (2-class):
  Normal -> 0  (263 volumes)
  POAG   -> 1  (847 volumes)
"""

import argparse
import csv
import pathlib
import warnings
from typing import Optional

import numpy as np
import openpyxl
from PIL import Image
from scipy.ndimage import zoom
from skimage.filters import threshold_otsu

RAW_DIR = pathlib.Path(__file__).parent.parent / "data" / "raw"
OUT_DIR = pathlib.Path(__file__).parent.parent / "data" / "processed"

# Hard-coded output shapes
GLAUCOMA_TARGET_Z  = 64
GLAUCOMA_TARGET_HW = (128, 128)

OIMHS_TARGET_Z  = 17
OIMHS_TARGET_HW = (256, 256)

DUKE14_TARGET_Z  = 33
DUKE14_TARGET_HW = (128, 128)


# ---------------------------------------------------------------------------
# Core preprocessing steps
# ---------------------------------------------------------------------------

def clip_intensities(vol: np.ndarray) -> np.ndarray:
    """Percentile clip then normalise to [0, 1] float32."""
    vol = vol.astype(np.float32)
    lo = float(np.percentile(vol, 1e-4 * 100))
    hi = float(np.percentile(vol, 0.9999 * 100))
    vol = np.clip(vol, lo, hi)
    span = hi - lo
    if span > 0:
        vol = (vol - lo) / span
    return vol.astype(np.float32)


def otsu_crop_y(vol: np.ndarray) -> np.ndarray:
    """Crop Y-axis (axis 1) to foreground rows found by OTSU on the Y profile."""
    y_profile = vol.mean(axis=(0, 2))        # shape: (Y,)
    thresh = threshold_otsu(y_profile)
    fg_indices = np.where(y_profile > thresh)[0]
    if len(fg_indices) == 0:
        return vol
    y_min, y_max = int(fg_indices[0]), int(fg_indices[-1]) + 1
    return vol[:, y_min:y_max, :]


def interpolate_z(vol: np.ndarray, target_z: int) -> np.ndarray:
    """Rescale Z-axis (axis 0) to target_z slices."""
    if vol.shape[0] == target_z:
        return vol
    factor = target_z / vol.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = zoom(vol, (factor, 1.0, 1.0), order=3)
    return out.astype(np.float32)


def resize_slices(vol: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize every slice (Y, X) in the volume to target_hw using bilinear interpolation."""
    th, tw = target_hw
    out = np.zeros((vol.shape[0], th, tw), dtype=np.float32)
    for i, slc in enumerate(vol):
        # PIL expects uint8 or float; convert to uint8 for resize then back
        img = Image.fromarray((slc * 255).astype(np.uint8)).resize(
            (tw, th), Image.BILINEAR
        )
        out[i] = np.array(img, dtype=np.float32) / 255.0
    return out


def preprocess_volume(
    vol: np.ndarray,
    target_z: int,
    target_hw: tuple[int, int],
) -> np.ndarray:
    """Full pipeline: clip -> OTSU crop -> Z interpolate -> spatial resize."""
    vol = clip_intensities(vol)
    vol = otsu_crop_y(vol)
    vol = interpolate_z(vol, target_z)
    vol = resize_slices(vol, target_hw)
    return vol


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_glaucoma_volumes() -> list[tuple[str, np.ndarray, str]]:
    npy_dir = RAW_DIR / "glaucoma"
    records = []
    for f in sorted(npy_dir.glob("*.npy")):
        label = "Normal" if f.name.startswith("Normal") else "POAG"
        vol = np.load(f, allow_pickle=False).astype(np.float32)
        records.append((f.stem, vol, label))
    return records


def load_oimhs_volumes() -> list[tuple[str, np.ndarray, int]]:
    """Stack per-patient PNG B-scans. Drop Stage 1. Store original stage number as label."""
    img_root = RAW_DIR / "oimhs" / "Images"
    demo_path = RAW_DIR / "oimhs" / "Demographics of the participants.xlsx"

    wb = openpyxl.load_workbook(demo_path)
    ws = wb.active
    # Key on Eye ID (col 2), not Patient ID (col 1) — 6 patients have both
    # eyes recorded under the same Patient ID, so Eye ID is the unique folder key.
    stage_map: dict[int, int] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        _, eye_id, _, _, _, stage = row
        stage_map[int(eye_id)] = int(stage)

    valid_stages = {2, 3, 4}   # Stage 1 dropped

    records = []
    for patient_dir in sorted(img_root.iterdir(), key=lambda p: int(p.name)):
        pid = int(patient_dir.name)
        stage = stage_map.get(pid)
        if stage not in valid_stages:
            continue
        label = stage   # store original stage number (2, 3, or 4)

        pngs = sorted(patient_dir.glob("*.png"), key=lambda f: int(f.stem))
        if not pngs:
            continue

        slices = []
        for p in pngs:
            arr = np.array(Image.open(p).convert("L"), dtype=np.float32)
            # Each PNG is a side-by-side composite: left=OCT scan, right=segmentation mask.
            # Keep only the left half to avoid label leakage.
            half_w = arr.shape[1] // 2
            slices.append(arr[:, :half_w])
        vol = np.stack(slices, axis=0)   # (Z, Y, X//2)
        records.append((f"oimhs_patient{pid:03d}", vol, label))

    return records


def load_duke14_volumes() -> list[tuple[str, np.ndarray, str]]:
    """
    Load all 45 DUKE14 patients (15 AMD + 15 DME + 15 NORMAL).
    Stores class name as label ('AMD', 'DME', or 'NORMAL').

    Some patients have images wider than 512 px (768 or 1024) due to an
    annotation overlay in the right portion.  We always crop to the leftmost
    512 columns which contains the standard OCT B-scan.

    Slice filenames use a leading-zero convention: single-digit indices are
    "01"–"09" and multi-digit indices are "010"–"097".  Sorting by int(stem)
    recovers the correct anatomical order.
    """
    duke_dir = RAW_DIR / "duke14"
    records = []
    for class_name in ("AMD", "DME", "NORMAL"):
        for patient_num in range(1, 16):
            patient = f"{class_name}{patient_num}"
            tif_dir = duke_dir / patient / "TIFFs" / "8bitTIFFs"
            if not tif_dir.exists():
                print(f"  [skip] {patient}: directory not found")
                continue
            tifs = sorted(tif_dir.glob("*.tif"), key=lambda p: int(p.stem))
            if not tifs:
                print(f"  [skip] {patient}: no TIF files found")
                continue
            slices = []
            for t in tifs:
                arr = np.array(Image.open(t), dtype=np.float32)
                slices.append(arr[:, :512])   # crop to standard OCT width
            vol = np.stack(slices, axis=0)    # (Z, 496, 512)
            records.append((f"duke14_{patient}", vol, class_name))
    return records


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

DATASET_CONFIG = {
    "glaucoma": {
        "loader": load_glaucoma_volumes,
        "target_z": GLAUCOMA_TARGET_Z,
        "target_hw": GLAUCOMA_TARGET_HW,
        "expected_shape": (GLAUCOMA_TARGET_Z, *GLAUCOMA_TARGET_HW),
    },
    "oimhs": {
        "loader": load_oimhs_volumes,
        "target_z": OIMHS_TARGET_Z,
        "target_hw": OIMHS_TARGET_HW,
        "expected_shape": (OIMHS_TARGET_Z, *OIMHS_TARGET_HW),
    },
    "duke14": {
        "loader": load_duke14_volumes,
        "target_z": DUKE14_TARGET_Z,
        "target_hw": DUKE14_TARGET_HW,
        "expected_shape": (DUKE14_TARGET_Z, *DUKE14_TARGET_HW),
    },
}


def process_dataset(name: str, dry_run: bool = False, max_samples: Optional[int] = None) -> None:
    cfg = DATASET_CONFIG[name]
    out_dir = OUT_DIR / name
    expected = cfg["expected_shape"]

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Dataset        : {name}")
    print(f"Expected shape : {expected}")
    print(f"Output dir     : {out_dir}")

    records = cfg["loader"]()
    if max_samples:
        records = records[:max_samples]

    label_rows = [("filename", "label")]
    class_counts: dict[int, int] = {}
    shape_violations: list[str] = []
    skipped = 0

    for i, (stem, raw_vol, label) in enumerate(records):
        out_path = out_dir / f"{stem}.npy"

        if not dry_run and out_path.exists():
            label_rows.append((f"{stem}.npy", label))
            class_counts[label] = class_counts.get(label, 0) + 1
            skipped += 1
            continue

        processed = preprocess_volume(raw_vol, cfg["target_z"], cfg["target_hw"])

        if processed.shape != expected:
            shape_violations.append(f"{stem}: got {processed.shape}")

        class_counts[label] = class_counts.get(label, 0) + 1
        label_rows.append((f"{stem}.npy", label))

        if not dry_run:
            np.save(out_path, processed)

        print(
            f"  [{i+1:4d}/{len(records)}] {stem[:40]:40s}  "
            f"{str(raw_vol.shape):18s} -> {processed.shape}  label={label}",
            flush=True,
        )

    if not dry_run:
        with open(out_dir / "labels.csv", "w", newline="") as fh:
            csv.writer(fh).writerows(label_rows)

    print(f"\n  Total          : {len(records)}")
    print(f"  Skipped        : {skipped}")
    print(f"  Class counts   : {dict(sorted(class_counts.items()))}")

    if shape_violations:
        print(f"  SHAPE VIOLATIONS ({len(shape_violations)}):")
        for v in shape_violations:
            print(f"    {v}")
    else:
        print(f"  Shape check    : ALL {len(records) - skipped} processed volumes match {expected} [OK]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["glaucoma", "oimhs", "duke14", "all"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("OCTCube preprocessing pipeline")
    print(f"Dry run : {args.dry_run}")

    targets = ["glaucoma", "oimhs", "duke14"] if args.dataset == "all" else [args.dataset]
    for name in targets:
        process_dataset(name, dry_run=args.dry_run, max_samples=args.max_samples)

    print("\nDone.")


if __name__ == "__main__":
    main()

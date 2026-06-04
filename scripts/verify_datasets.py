#!/usr/bin/env python3
"""
Dataset integrity and shape verification for OCTCube fine-tuning.

Checks:
  - Every .npy / .png is loadable (corruption scan)
  - Glaucoma: unique shapes, class counts (263 Normal, 847 POAG)
  - OIMHS: stage counts (excl. stage 1: 16/34/74), PNG resolutions,
           slices-per-volume range (expected 17-97)
"""

import collections
import pathlib
import sys

import numpy as np
import openpyxl
from PIL import Image

RAW_DIR = pathlib.Path(__file__).parent.parent / "data" / "raw"
PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"


def check(condition: bool, msg: str) -> bool:
    print(f"  {'[PASS]' if condition else '[FAIL]'} {msg}")
    return condition


# ---------------------------------------------------------------------------
# Glaucoma
# ---------------------------------------------------------------------------

def verify_glaucoma() -> bool:
    print("=" * 60)
    print("GLAUCOMA DATASET")
    print("=" * 60)
    glaucoma_dir = RAW_DIR / "glaucoma"
    npy_files = sorted(glaucoma_dir.glob("*.npy"))

    if not npy_files:
        print("  [FAIL] No .npy files found")
        return False

    corrupted = []
    shapes: dict[tuple, int] = collections.Counter()
    labels: dict[str, int] = collections.Counter()

    for f in npy_files:
        try:
            arr = np.load(f, allow_pickle=False)
            shapes[arr.shape] += 1
        except Exception as e:
            corrupted.append((f.name, str(e)))
            continue
        if f.name.startswith("Normal"):
            labels["Normal"] += 1
        elif f.name.startswith("POAG"):
            labels["POAG"] += 1
        else:
            labels["Unknown"] += 1

    all_ok = True

    all_ok &= check(len(corrupted) == 0,
                    f"No corrupted .npy files ({len(npy_files)} checked)")
    if corrupted:
        for name, err in corrupted[:5]:
            print(f"       ↳ {name}: {err}")

    all_ok &= check(labels["Normal"] == 263,
                    f"Normal count: {labels['Normal']} (expected 263)")
    all_ok &= check(labels["POAG"] == 847,
                    f"POAG count:   {labels['POAG']} (expected 847)")
    all_ok &= check(labels.get("Unknown", 0) == 0,
                    f"No unknown-label files (found {labels.get('Unknown', 0)})")

    print(f"\n  Unique shapes:")
    for shape, count in sorted(shapes.items()):
        print(f"    {str(shape):20s}  ×{count}")

    all_ok &= check(len(shapes) == 1,
                    f"All volumes share a single shape ({len(shapes)} distinct shape(s))")

    print(f"\n  Total volumes : {sum(shapes.values())}")
    return all_ok


# ---------------------------------------------------------------------------
# OIMHS
# ---------------------------------------------------------------------------

def verify_oimhs() -> bool:
    print("\n" + "=" * 60)
    print("OIMHS DATASET")
    print("=" * 60)
    img_root = RAW_DIR / "oimhs" / "Images"
    demo_path = RAW_DIR / "oimhs" / "Demographics of the participants.xlsx"

    all_ok = True

    # --- Metadata ---
    wb = openpyxl.load_workbook(demo_path)
    ws = wb.active
    stage_counts: dict[int, int] = collections.Counter()
    for row in ws.iter_rows(min_row=2, values_only=True):
        pid, _, _, _, _, stage = row
        stage_counts[int(stage)] += 1

    print("\n  Stage counts (all patients):")
    for s in sorted(stage_counts):
        print(f"    Stage {s}: {stage_counts[s]}")

    all_ok &= check(stage_counts[2] == 16,
                    f"Stage 2 count: {stage_counts[2]} (expected 16)")
    all_ok &= check(stage_counts[3] == 34,
                    f"Stage 3 count: {stage_counts[3]} (expected 34)")
    all_ok &= check(stage_counts[4] == 74,
                    f"Stage 4 count: {stage_counts[4]} (expected 74)")

    # --- PNG integrity + resolutions ---
    patients = sorted(img_root.iterdir(), key=lambda p: int(p.name))
    slice_counts: list[int] = []
    resolutions: set[tuple] = set()
    corrupted_png: list[str] = []

    print(f"\n  Scanning {len(patients)} patient folders for PNG integrity...")
    for patient_dir in patients:
        pngs = sorted(patient_dir.glob("*.png"), key=lambda f: int(f.stem))
        slice_counts.append(len(pngs))
        for png in pngs:
            try:
                img = Image.open(png)
                img.verify()            # catches truncated / corrupted files
                resolutions.add(img.size)   # (W, H) in PIL
            except Exception as e:
                corrupted_png.append(f"{png.parent.name}/{png.name}: {e}")

    total_pngs = sum(slice_counts)
    all_ok &= check(len(corrupted_png) == 0,
                    f"No corrupted .png files ({total_pngs} checked)")
    if corrupted_png:
        for msg in corrupted_png[:5]:
            print(f"       ↳ {msg}")

    min_slices, max_slices = min(slice_counts), max(slice_counts)
    all_ok &= check(min_slices >= 17,
                    f"Min slices per volume: {min_slices} (expected ≥ 17)")
    all_ok &= check(max_slices <= 97,
                    f"Max slices per volume: {max_slices} (expected ≤ 97)")

    print(f"\n  Slice count distribution per patient:")
    dist = collections.Counter(slice_counts)
    for count in sorted(dist):
        print(f"    {count:3d} slices: {dist[count]} patient(s)")

    print(f"\n  Unique PNG resolutions (W × H):")
    for w, h in sorted(resolutions):
        print(f"    {w} × {h}")
    all_ok &= check(len(resolutions) == 1,
                    f"All PNGs share a single resolution ({len(resolutions)} distinct)")

    print(f"\n  Total .png files : {total_pngs}")
    print(f"  Total patients   : {len(patients)}")
    return all_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\nOCTCube Dataset Verification Report")
    print("=" * 60)

    glaucoma_ok = verify_glaucoma()
    oimhs_ok = verify_oimhs()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    check(glaucoma_ok, "Glaucoma dataset")
    check(oimhs_ok,    "OIMHS dataset")

    overall = glaucoma_ok and oimhs_ok
    print(f"\n  Overall: {'ALL CHECKS PASSED' if overall else 'SOME CHECKS FAILED'}")
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()

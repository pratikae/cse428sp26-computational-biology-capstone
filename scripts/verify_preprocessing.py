#!/usr/bin/env python3
"""
Mathematical verification of OCTCube preprocessing output.

Asserts:
  1. Shape    — every processed .npy matches the required shape exactly
  2. Classes  — label CSV counts match expected class distribution exactly
  3. Intensity — global min/max across 50 random volumes is within [0.0, 1.0]
  4. Visual   — saves sample slice grid to data/processed/sample_slices.png
"""

import csv
import pathlib
import random
import sys
import collections

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROCESSED = pathlib.Path(__file__).parent.parent / "data" / "processed"

GLAUCOMA_SHAPE    = (64, 128, 128)
OIMHS_SHAPE       = (17, 256, 256)
EXPECTED_GLAUCOMA = {"Normal": 263, "POAG": 847}
EXPECTED_OIMHS    = {2: 16, 3: 34, 4: 74}   # original stage numbers

PASS = "[PASS]"
FAIL = "[FAIL]"

failures: list[str] = []

def ok(msg: str) -> None:
    print(f"  {PASS} {msg}")

def fail(msg: str) -> None:
    print(f"  {FAIL} {msg}")
    failures.append(msg)


# ---------------------------------------------------------------------------
# 1. Shape assertions
# ---------------------------------------------------------------------------
def check_shapes(dataset: str, expected_shape: tuple) -> list[pathlib.Path]:
    print(f"\n{'='*60}")
    print(f"SHAPE CHECK — {dataset}  (expected {expected_shape})")
    print(f"{'='*60}")
    npy_files = sorted((PROCESSED / dataset).glob("*.npy"))
    if not npy_files:
        fail(f"No .npy files found in data/processed/{dataset}/")
        return []

    bad: list[str] = []
    for f in npy_files:
        arr = np.load(f, mmap_mode="r")
        if arr.shape != expected_shape:
            bad.append(f"  {f.name}: got {arr.shape}")

    if bad:
        fail(f"{len(bad)}/{len(npy_files)} files have wrong shape:")
        for b in bad[:10]:
            print(b)
    else:
        ok(f"All {len(npy_files)} volumes match {expected_shape}")

    return npy_files


# ---------------------------------------------------------------------------
# 2. Class assertions
# ---------------------------------------------------------------------------
def check_classes_glaucoma() -> None:
    print(f"\n{'='*60}")
    print("CLASS CHECK — glaucoma")
    print(f"{'='*60}")
    csv_path = PROCESSED / "glaucoma" / "labels.csv"
    if not csv_path.exists():
        fail("labels.csv not found in data/processed/glaucoma/")
        return

    counts: dict[str, int] = collections.Counter()
    with open(csv_path) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            counts[row["label"]] += 1

    print(f"  Found classes: {dict(counts)}")
    for cls, expected_n in EXPECTED_GLAUCOMA.items():
        actual = counts.get(cls, 0)
        if actual == expected_n:
            ok(f"Class '{cls}': {actual} == {expected_n}")
        else:
            fail(f"Class '{cls}': got {actual}, expected {expected_n}")

    unexpected = set(counts.keys()) - set(EXPECTED_GLAUCOMA.keys())
    if unexpected:
        fail(f"Unexpected classes in CSV: {unexpected}")
    else:
        ok(f"No unexpected classes")


def check_classes_oimhs() -> None:
    print(f"\n{'='*60}")
    print("CLASS CHECK — oimhs")
    print(f"{'='*60}")
    csv_path = PROCESSED / "oimhs" / "labels.csv"
    if not csv_path.exists():
        fail("labels.csv not found in data/processed/oimhs/")
        return

    counts: dict[int, int] = collections.Counter()
    with open(csv_path) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            counts[int(row["label"])] += 1

    print(f"  Found classes: {dict(sorted(counts.items()))}")
    for stage, expected_n in EXPECTED_OIMHS.items():
        actual = counts.get(stage, 0)
        if actual == expected_n:
            ok(f"Stage {stage}: {actual} == {expected_n}")
        else:
            fail(f"Stage {stage}: got {actual}, expected {expected_n}")

    unexpected = set(counts.keys()) - set(EXPECTED_OIMHS.keys())
    if unexpected:
        fail(f"Unexpected stage values in CSV: {unexpected}")
    else:
        ok(f"No unexpected stage values")


# ---------------------------------------------------------------------------
# 3. Intensity check (50 random volumes)
# ---------------------------------------------------------------------------
def check_intensities(
    glaucoma_files: list[pathlib.Path],
    oimhs_files: list[pathlib.Path],
) -> None:
    print(f"\n{'='*60}")
    print("INTENSITY CHECK — 50 random volumes")
    print(f"{'='*60}")
    all_files = glaucoma_files + oimhs_files
    sample = random.sample(all_files, min(50, len(all_files)))

    global_min =  float("inf")
    global_max = -float("inf")
    violations: list[str] = []

    for f in sample:
        arr = np.load(f).astype(np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        if lo < 0.0 or hi > 1.0:
            violations.append(f"  {f.name}: min={lo:.6f}, max={hi:.6f}")
        global_min = min(global_min, lo)
        global_max = max(global_max, hi)

    print(f"  Sampled      : {len(sample)} volumes")
    print(f"  Global min   : {global_min:.6f}")
    print(f"  Global max   : {global_max:.6f}")

    if violations:
        fail(f"{len(violations)} volumes have values outside [0.0, 1.0]:")
        for v in violations:
            print(v)
    else:
        ok(f"All {len(sample)} sampled volumes are within [0.0, 1.0]")


# ---------------------------------------------------------------------------
# 4. Visual output
# ---------------------------------------------------------------------------
def save_visual(
    glaucoma_files: list[pathlib.Path],
    oimhs_files: list[pathlib.Path],
) -> None:
    print(f"\n{'='*60}")
    print("VISUAL OUTPUT")
    print(f"{'='*60}")

    g_file = random.choice(glaucoma_files)
    o_file = random.choice(oimhs_files)

    g_vol = np.load(g_file)   # (64, 128, 128)
    o_vol = np.load(o_file)   # (17, 256, 256)

    # Pick 3 evenly-spaced slices from each volume
    def pick_slices(vol: np.ndarray, n: int = 3) -> list[int]:
        z = vol.shape[0]
        return [int(z * (i + 1) / (n + 1)) for i in range(n)]

    g_idxs = pick_slices(g_vol)
    o_idxs = pick_slices(o_vol)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.suptitle("Preprocessing Visual Verification — OTSU Foreground Extraction", fontsize=13)

    for col, idx in enumerate(g_idxs):
        ax = axes[0, col]
        ax.imshow(g_vol[idx], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Glaucoma  slice {idx}\n{g_file.name[:30]}", fontsize=8)
        ax.axis("off")

    for col, idx in enumerate(o_idxs):
        ax = axes[1, col]
        ax.imshow(o_vol[idx], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"OIMHS  slice {idx}\n{o_file.name[:30]}", fontsize=8)
        ax.axis("off")

    out_path = PROCESSED / "sample_slices.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    ok(f"Visual saved to data/processed/sample_slices.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    random.seed(42)
    print("\nOCTCube Preprocessing Verification")

    glaucoma_files = check_shapes("glaucoma", GLAUCOMA_SHAPE)
    oimhs_files    = check_shapes("oimhs",    OIMHS_SHAPE)

    check_classes_glaucoma()
    check_classes_oimhs()
    check_intensities(glaucoma_files, oimhs_files)
    save_visual(glaucoma_files, oimhs_files)

    print(f"\n{'='*60}")
    print("FINAL RESULT")
    print(f"{'='*60}")
    if failures:
        print(f"  {FAIL} {len(failures)} assertion(s) failed:")
        for f in failures:
            print(f"    • {f}")
        sys.exit(1)
    else:
        print(f"  {PASS} All assertions passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()

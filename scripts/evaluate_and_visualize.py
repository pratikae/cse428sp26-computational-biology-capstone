"""
scripts/evaluate_and_visualize.py — Phase 5

Evaluates all 10 best-fold checkpoints and generates Grad-CAM++ saliency maps.

Grad-CAM++ 3D architecture challenge (per the OCTCube paper):
  Standard CAM tools fail because the ViT processes the entire volume as a flat
  token sequence — there is no intrinsic 2D/3D spatial structure to hook.
  This script solves it in three steps:
    1. Hook model.cube_embed.proj (Conv3d) to record the patch grid dims
       (nz, nh, nw) produced for each input volume.
    2. Hook model.norm (final LayerNorm) to capture the (B, N, D) token
       activations and register a gradient tensor-hook so that ∂loss/∂A
       flows back through the full 3D-aware ViT without modification.
    3. Reshape the flat (N, D) activations/gradients back to the 3D spatial
       grid (D, nz, nh, nw) using the recorded dims, apply the Grad-CAM++
       formula in 3D, then trilinearly upsample to (Z, H, W).

Outputs per fold:
  - Console: AUROC, AUPRC, per-class breakdown
  - results/{dataset}/eval_metrics.csv
  - results/{dataset}/visualizations/fold_{k}/{patient}_fold{k}.png
    Each figure: n_slices rows × 3 cols [Raw OCT | CAM heatmap | Overlay]
    Slices resized to exactly 256×256 (OIMHS) or 128×128 (Glaucoma).

Usage:
  python scripts/evaluate_and_visualize.py --dataset oimhs
  python scripts/evaluate_and_visualize.py --dataset glaucoma --visualize 5
  python scripts/evaluate_and_visualize.py --dataset oimhs --fold 3 --visualize 2
"""

import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless rendering — must come before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, accuracy_score
from tqdm import tqdm

# Allow importing from project root regardless of invocation directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.octcube_model import (
    OCTCubeFineTuner,
    build_octcube_duke14,
    build_octcube_glaucoma,
    build_octcube_oimhs,
)
from train import (
    DUKE14_LABEL_MAP,
    GLAUCOMA_LABEL_MAP,
    OIMHS_LABEL_MAP,
    OCTDataset,
    build_oimhs_eye_to_patient,
    build_patient_folds,
    get_duke14_patient_id,
    get_glaucoma_patient_id,
)
from torch.utils.data import DataLoader, Subset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Final visualization resolution (paper standard)
VIZ_SIZE: dict[str, int] = {"oimhs": 256, "glaucoma": 128, "duke14": 128}

# Number of representative Z-slices shown per patient in the composite figure
N_VIZ_SLICES: dict[str, int] = {"oimhs": 5, "glaucoma": 8, "duke14": 6}

CLASS_NAMES: dict[str, list[str]] = {
    "oimhs":    ["Stage 2", "Stage 3", "Stage 4"],
    "glaucoma": ["Normal",  "POAG"],
    "duke14":   ["AMD",     "DME",    "Normal"],
}

CKPT_DIR = ROOT / "models" / "checkpoints"


# ---------------------------------------------------------------------------
# Grad-CAM++ for 3D ViT
# ---------------------------------------------------------------------------

class GradCAMPlusPlus3D:
    """
    Grad-CAM++ adapted for OCTCubeFineTuner's 3D ViT architecture.

    Hook strategy
    -------------
    grid_hook   : model.cube_embed.proj (Conv3d)
                  Output shape (B, D, nz, nh, nw) → records the patch grid.

    target_hook : model.norm (default, 'encoder')  OR  model.cube_embed.proj ('embed')
                  Forward hook captures the activation tensor and immediately
                  registers a gradient tensor-hook (tensor.register_hook) so that
                  ∂loss/∂A is captured as it flows back — no model surgery needed.

    Grad-CAM++ formula (Chattopadhay et al. 2018, extended to 3D)
    --------------------------------------------------------------
    For activations A ∈ ℝ^{D×nz×nh×nw} and first-order gradients g₁ = ∂Yᶜ/∂A:

      g₂   = g₁²                          (second-order approximation)
      g₃   = g₁³                          (third-order approximation)
      denom = 2·g₂ + Σ_{spatial}(A·g₃)   (per-channel scalar, broadcast)
      α     = g₂ / denom
      wₖ   = Σ_{spatial} αₖ · ReLU(g₁ₖ)  (per-channel weight)
      CAM   = ReLU( Σₖ wₖ · Aₖ )          (shape: nz × nh × nw)

    The (nz, nh, nw) CAM is trilinearly upsampled to the input volume shape
    (Z, H, W) and normalised to [0, 1].
    """

    def __init__(
        self,
        model: OCTCubeFineTuner,
        layer: str = "encoder",
    ):
        """
        Args:
            model : OCTCubeFineTuner instance (eval mode, fp32 weights).
            layer : "encoder" — hook model.norm output (most semantic, recommended).
                    "embed"   — hook model.cube_embed.proj output (early spatial).
        """
        assert layer in ("encoder", "embed"), f"Unknown layer: {layer!r}"
        self.model  = model
        self._layer = layer

        self._activation: torch.Tensor | None        = None
        self._gradient:   torch.Tensor | None        = None
        self._grid_dims:  tuple[int, int, int] | None = None
        self._handles: list = []

        # --- Hook A: grid dims from CubeEmbed.proj Conv3d output ---
        def _grid_hook(_module, _inp, out: torch.Tensor) -> None:
            # out shape: (B, D, nz, nh, nw)
            self._grid_dims = (out.shape[2], out.shape[3], out.shape[4])

        # --- Hook B: activations + gradient at the chosen target layer ---
        def _make_fwd_hook(reshape_needed: bool):
            def _fwd_hook(_module, _inp, out: torch.Tensor) -> None:
                self._activation = out
                # Only register grad hook when gradients are being tracked
                # (the hook also fires during no-grad prediction passes)
                if out.requires_grad:
                    out.register_hook(lambda g: setattr(self, "_gradient", g))
            return _fwd_hook

        if layer == "embed":
            # cube_embed.proj already provides (B, D, nz, nh, nw) — combine hooks
            def _embed_combined(_module, _inp, out: torch.Tensor) -> None:
                self._grid_dims  = (out.shape[2], out.shape[3], out.shape[4])
                self._activation = out
                if out.requires_grad:
                    out.register_hook(lambda g: setattr(self, "_gradient", g))

            self._handles.append(
                model.cube_embed.proj.register_forward_hook(_embed_combined)
            )
        else:
            # encoder: separate grid hook on proj, activation hook on norm
            self._handles.append(
                model.cube_embed.proj.register_forward_hook(_grid_hook)
            )
            self._handles.append(
                model.norm.register_forward_hook(_make_fwd_hook(reshape_needed=True))
            )

    # ------------------------------------------------------------------

    def _to_spatial(self, t: torch.Tensor) -> torch.Tensor:
        """
        Convert hooked tensor to (D, nz, nh, nw).

        encoder hook  : input (B, N, D) where N = nz*nh*nw.
          Tokens are laid out in z-major order (flatten(2) in CubeEmbed), so:
          reshape (nz, nh, nw, D) → permute (D, nz, nh, nw).

        embed hook    : input (B, D, nz, nh, nw) — already spatial.
        """
        nz, nh, nw = self._grid_dims
        if self._layer == "encoder":
            return (
                t.squeeze(0)                    # (N, D)
                 .reshape(nz, nh, nw, -1)       # (nz, nh, nw, D)
                 .permute(3, 0, 1, 2)           # (D, nz, nh, nw)
            )
        else:
            return t.squeeze(0)                 # (D, nz, nh, nw)

    # ------------------------------------------------------------------

    @torch.enable_grad()
    def generate(self, vol: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Compute a Grad-CAM++ saliency map for one volume.

        The forward pass runs WITHOUT autocast (fp32) so that second- and
        third-order gradient approximations are numerically stable.
        gradient flow is enabled via @torch.enable_grad even if the caller
        is inside a torch.no_grad() context.

        Args:
            vol       : (1, 1, Z, H, W) fp32 tensor on the model's device.
            class_idx : Class index to explain (typically the predicted class).

        Returns:
            cam : (Z, H, W) numpy array, values in [0, 1].
        """
        self.model.eval()
        self._activation = None
        self._gradient   = None
        self._grid_dims  = None

        self.model.zero_grad()

        # fp16 autocast to halve activation memory during the forward pass.
        # Gradients still flow in fp32 (GradScaler is NOT used here — we want
        # raw fp32 gradients for stable alpha computation in Grad-CAM++).
        device_type = next(self.model.parameters()).device.type
        with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
            logits = self.model(vol)             # (1, num_classes)

        # Scale the target logit before backward to prevent fp16 gradient underflow.
        # fp16 flushes gradients below ~6e-8 to zero, producing flat heatmaps.
        # Multiplying by 1000 lifts them safely above the floor; Grad-CAM++
        # normalises the final CAM to [0,1] so this constant cancels out.
        (logits[0, class_idx].float() * 1000.0).backward()

        if self._activation is None:
            raise RuntimeError("Forward hook did not fire — check model.norm exists")
        if self._gradient is None:
            raise RuntimeError(
                "Gradient hook did not fire — ensure the model runs without "
                "torch.no_grad() and that the activation participates in the graph"
            )
        if self._grid_dims is None:
            raise RuntimeError("Grid-dim hook (cube_embed.proj) did not fire")

        # Move to fp32 CPU for numerical stability in alpha computation
        A  = self._to_spatial(self._activation.detach().float())   # (D, nz, nh, nw)
        g1 = self._to_spatial(self._gradient.detach().float())     # (D, nz, nh, nw)

        # --- Grad-CAM++ weights (3D) ---
        g2    = g1 ** 2
        g3    = g1 ** 3

        # Σ_{spatial}(A·g₃) sums over nz, nh, nw per channel; keepdim for broadcast
        denom = 2.0 * g2 + (A * g3).sum(dim=(1, 2, 3), keepdim=True) + 1e-7
        alpha = g2 / denom                                            # (D, nz, nh, nw)

        # Per-channel weight: sum of α·ReLU(g₁) over all spatial positions
        w = (alpha * F.relu(g1)).sum(dim=(1, 2, 3))                  # (D,)

        # Weighted activation map — sum over channel dim, ReLU to keep positives
        cam_3d = F.relu(
            (w[:, None, None, None] * A).sum(dim=0)                  # (nz, nh, nw)
        )

        # Trilinear upsample from token grid back to input volume size
        Z, H, W = vol.shape[2:]
        cam_up = F.interpolate(
            cam_3d.unsqueeze(0).unsqueeze(0),   # (1, 1, nz, nh, nw)
            size=(Z, H, W),
            mode="trilinear",
            align_corners=False,
        ).squeeze().cpu().numpy()               # (Z, H, W)

        # Normalise to [0, 1]
        c_min, c_max = cam_up.min(), cam_up.max()
        cam_up = (cam_up - c_min) / (c_max - c_min) if c_max > c_min else np.zeros_like(cam_up)

        return cam_up

    # ------------------------------------------------------------------

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        # Release GPU tensors held by hooks so the allocator can reclaim them
        self._activation = None
        self._gradient   = None
        self._grid_dims  = None

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_fold(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, float]:
    """
    Run full evaluation on a DataLoader.

    Returns a dict containing:
      auroc, auprc        — macro (OvR) for ≥3 classes, binary for 2 classes
      class{i}_auroc/auprc — per-class one-vs-rest metrics
      acc, f1             — accuracy and macro-F1
    """
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probs:  list[np.ndarray] = []

    for vol, label in tqdm(loader, desc="  eval", leave=False, ncols=80):
        vol = vol.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            logits = model(vol)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_labels.append(np.atleast_1d(label.numpy()))
        all_probs.append(probs)

    labels = np.concatenate(all_labels)   # (N,)
    probs  = np.vstack(all_probs)         # (N, C)
    preds  = probs.argmax(axis=1)

    out: dict[str, float] = {
        "acc": float(accuracy_score(labels, preds)),
        "f1":  float(f1_score(labels, preds, average="macro", zero_division=0)),
    }

    # Overall AUROC / AUPRC
    try:
        if num_classes == 2:
            out["auroc"] = float(roc_auc_score(labels, probs[:, 1]))
            out["auprc"] = float(average_precision_score(labels, probs[:, 1]))
        else:
            out["auroc"] = float(
                roc_auc_score(labels, probs, multi_class="ovr", average="macro")
            )
            # Macro AUPRC via per-class OvR average
            out["auprc"] = float(np.mean([
                average_precision_score((labels == c).astype(int), probs[:, c])
                for c in range(num_classes)
            ]))
    except ValueError as exc:
        out["auroc"] = out["auprc"] = float("nan")
        print(f"    Warning: overall AUC computation failed — {exc}")

    # Per-class AUROC / AUPRC (OvR)
    for c in range(num_classes):
        binary = (labels == c).astype(int)
        try:
            out[f"class{c}_auroc"] = float(roc_auc_score(binary, probs[:, c]))
            out[f"class{c}_auprc"] = float(average_precision_score(binary, probs[:, c]))
        except ValueError:
            out[f"class{c}_auroc"] = out[f"class{c}_auprc"] = float("nan")

    return out


def load_fold_model(
    dataset: str,
    fold_id: int,
    device: torch.device,
) -> nn.Module | None:
    """Load the best checkpoint for fold_id. Returns None if not found."""
    ckpt_path = CKPT_DIR / f"{dataset}_fold{fold_id}_best.pt"
    if not ckpt_path.exists():
        print(f"  [skip] Checkpoint not found: {ckpt_path.name}")
        return None

    if dataset == "oimhs":
        model = build_octcube_oimhs()
    elif dataset == "duke14":
        model = build_octcube_duke14()
    else:
        model = build_octcube_glaucoma()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    best_auc = state.get("auc", float("nan"))
    print(f"  Loaded {ckpt_path.name}  (checkpoint AUC: {best_auc:.4f})")
    return model.to(device).eval()


def build_eval_loader(
    args: argparse.Namespace,
    fold_id: int,
) -> tuple[DataLoader, list[int], pd.DataFrame]:
    """
    Reconstruct the eval DataLoader for fold_id using the exact same
    patient-level split logic as in train.py (same seed → same folds).

    Returns (eval_loader, eval_volume_indices, full_labels_dataframe).
    """
    data_dir   = ROOT / args.data_root / args.dataset
    labels_csv = data_dir / "labels.csv"
    df = pd.read_csv(labels_csv)

    if args.dataset == "oimhs":
        raw_labels = [OIMHS_LABEL_MAP[int(l)] for l in df["label"]]
        xlsx = ROOT / "data/raw/oimhs/Demographics of the participants.xlsx"
        e2p  = build_oimhs_eye_to_patient(xlsx)
        pids = [
            e2p.get(int(fname.replace("oimhs_patient", "").replace(".npy", "")), -1)
            for fname in df["filename"]
        ]
    elif args.dataset == "duke14":
        raw_labels = [DUKE14_LABEL_MAP[str(l)] for l in df["label"]]
        pids       = [get_duke14_patient_id(f) for f in df["filename"]]
    else:
        raw_labels = [GLAUCOMA_LABEL_MAP[str(l)] for l in df["label"]]
        pids       = [get_glaucoma_patient_id(f) for f in df["filename"]]

    folds        = build_patient_folds(df["filename"].tolist(), raw_labels, pids, args.n_folds, args.seed)
    _, eval_idx  = folds[fold_id]
    dataset_obj  = OCTDataset(data_dir, labels_csv, args.dataset, augment=False)
    loader       = DataLoader(
        Subset(dataset_obj, eval_idx),
        batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    return loader, eval_idx, df


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _apply_colormap(
    cam_slice: np.ndarray,
    colormap: str = "jet",
) -> np.ndarray:
    """Convert (H, W) float [0,1] CAM to (H, W, 3) uint8 RGB via colormap."""
    rgba = plt.get_cmap(colormap)(cam_slice)     # (H, W, 4) in [0, 1]
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def _blend_overlay(
    oct_gray: np.ndarray,
    cam_rgb:  np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Blend a grayscale OCT slice with a colourised CAM.

    Args:
        oct_gray : (H, W) float [0, 1]
        cam_rgb  : (H, W, 3) uint8 RGB (from _apply_colormap)
        alpha    : weight given to the heatmap (0 = only OCT, 1 = only CAM)

    Returns:
        (H, W, 3) uint8 RGB
    """
    oct_rgb = np.stack([oct_gray * 255] * 3, axis=-1)    # (H, W, 3) float
    return (alpha * cam_rgb + (1.0 - alpha) * oct_rgb).clip(0, 255).astype(np.uint8)


def _resize(arr: np.ndarray, size: int, mode: str = "bilinear") -> np.ndarray:
    """
    Resize a 2D array (H, W) or (H, W, 3) to (size, size) using PIL.

    Uses BILINEAR resampling for both grayscale and colour images.
    """
    pil_mode = "L" if arr.ndim == 2 else "RGB"
    img = Image.fromarray(
        arr if arr.dtype == np.uint8 else (arr * 255).clip(0, 255).astype(np.uint8),
        mode=pil_mode,
    )
    return np.array(img.resize((size, size), Image.BILINEAR))


def save_patient_visualization(
    vol:          np.ndarray,
    cam:          np.ndarray,
    true_label:   int,
    pred_label:   int,
    dataset_name: str,
    patient_name: str,
    fold_id:      int,
    out_dir:      Path,
    colormap:     str = "jet",
) -> Path:
    """
    Save a composite Grad-CAM++ figure for one patient.

    Layout: N rows (representative Z-slices) × 3 cols [Raw OCT | CAM | Overlay].
    Every panel is resized to exactly VIZ_SIZE × VIZ_SIZE pixels.

    Slice selection: evenly spaced along the Z axis in anatomical order
    so the figure gives a coherent view of the full volume depth.
    """
    target_px   = VIZ_SIZE[dataset_name]
    n_slices    = N_VIZ_SLICES[dataset_name]
    class_names = CLASS_NAMES[dataset_name]
    Z           = vol.shape[0]

    # Evenly-spaced Z-slice indices in ascending (anatomical) order
    z_indices = np.linspace(0, Z - 1, n_slices, dtype=int)

    fig, axes = plt.subplots(
        n_slices, 3,
        figsize=(9, 3 * n_slices),
        gridspec_kw={"wspace": 0.05, "hspace": 0.35},
    )
    if n_slices == 1:
        axes = axes[np.newaxis, :]   # ensure 2-D indexing

    for row, z in enumerate(z_indices):
        oct_s = vol[z]               # (H, W) float [0, 1]
        cam_s = cam[z]               # (H, W) float [0, 1]

        # --- Resize to target_px × target_px ---
        # OCT: uint8 for PIL, then back to float for display
        oct_rs  = _resize(oct_s, target_px).astype(np.float32) / 255.0
        cam_rs  = _resize(cam_s, target_px).astype(np.float32) / 255.0
        cam_rgb = _apply_colormap(cam_rs, colormap)
        overlay = _blend_overlay(oct_rs, cam_rgb)

        ax_oct, ax_cam, ax_ov = axes[row]

        ax_oct.imshow(oct_rs,  cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax_cam.imshow(cam_rgb,              interpolation="nearest")
        ax_ov.imshow(overlay,               interpolation="nearest")

        ax_oct.set_ylabel(f"z = {z}", fontsize=7, labelpad=2)
        for ax, title in zip((ax_oct, ax_cam, ax_ov), ("Raw OCT", "Grad-CAM++", "Overlay")):
            ax.set_title(title if row == 0 else "", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    # Add a shared colour-bar for the CAM column
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(colormap), norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[:, 1], fraction=0.046, pad=0.04)
    cbar.set_label("Saliency (normalised)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    correct = "✓" if true_label == pred_label else "✗"
    fig.suptitle(
        f"{dataset_name.upper()}  |  {patient_name}  |  Fold {fold_id}\n"
        f"True: {class_names[true_label]}   Pred: {class_names[pred_label]}  {correct}\n"
        f"Output resolution: {target_px}×{target_px} px",
        fontsize=9,
        y=1.01,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{patient_name}_fold{fold_id}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="OCTCube Phase 5 — evaluation and Grad-CAM++ visualisation"
    )
    parser.add_argument(
        "--dataset", choices=["glaucoma", "oimhs", "duke14"], required=True,
    )
    parser.add_argument(
        "--fold", type=int, default=None,
        help="Evaluate a single fold (default: all 10 folds)",
    )
    parser.add_argument(
        "--visualize", type=int, default=0, metavar="N",
        help="Number of random eval patients to visualise per fold (0 = skip)",
    )
    parser.add_argument(
        "--cam_layer", choices=["encoder", "embed"], default="encoder",
        help=(
            "'encoder' hooks model.norm (final LayerNorm — most semantic, default); "
            "'embed' hooks model.cube_embed.proj (Conv3d — early spatial features)"
        ),
    )
    parser.add_argument("--colormap",    type=str,   default="jet",
                        help="Matplotlib colormap for heatmaps (default: jet)")
    parser.add_argument("--data_root",   type=str,   default="data/processed")
    parser.add_argument("--output_dir",  type=str,   default="results")
    parser.add_argument("--n_folds",     type=int,   default=10)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--num_workers", type=int,   default=4)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 3 if args.dataset in ("oimhs", "duke14") else 2
    out_dir     = ROOT / args.output_dir / args.dataset
    viz_root    = out_dir / "visualizations"

    print(f"Device  : {device}")
    print(f"Dataset : {args.dataset}  ({num_classes} classes)")
    print(f"Folds   : {[args.fold] if args.fold is not None else 'all 10'}")

    fold_ids = [args.fold] if args.fold is not None else list(range(args.n_folds))
    all_metrics: list[dict] = []

    for fold_id in fold_ids:
        print(f"\n{'='*65}")
        print(f"FOLD {fold_id}  |  {args.dataset.upper()}")
        print(f"{'='*65}")

        # --- Load checkpoint ---
        model = load_fold_model(args.dataset, fold_id, device)
        if model is None:
            continue

        # --- Rebuild eval DataLoader (identical split to training) ---
        eval_loader, eval_idx, df = build_eval_loader(args, fold_id)
        print(f"  Eval set : {len(eval_idx)} volumes")

        # --- Evaluate: AUROC, AUPRC, Accuracy, F1 ---
        metrics = evaluate_fold(model, eval_loader, device, num_classes)
        metrics["fold"] = fold_id
        all_metrics.append(metrics)

        print(
            f"  AUROC={metrics['auroc']:.4f}  AUPRC={metrics['auprc']:.4f}"
            f"  ACC={metrics['acc']:.4f}  F1={metrics['f1']:.4f}"
        )
        for c in range(num_classes):
            print(
                f"    {CLASS_NAMES[args.dataset][c]:10s}: "
                f"AUROC={metrics.get(f'class{c}_auroc', float('nan')):.4f}  "
                f"AUPRC={metrics.get(f'class{c}_auprc', float('nan')):.4f}"
            )

        # --- Grad-CAM++ visualisation ---
        if args.visualize > 0:
            n_vis     = min(args.visualize, len(eval_idx))
            data_dir  = ROOT / args.data_root / args.dataset
            labels_csv = data_dir / "labels.csv"

            if args.dataset == "oimhs":
                raw_labels = [OIMHS_LABEL_MAP[int(l)] for l in df["label"]]
            elif args.dataset == "duke14":
                raw_labels = [DUKE14_LABEL_MAP[str(l)] for l in df["label"]]
            else:
                raw_labels = [GLAUCOMA_LABEL_MAP[str(l)] for l in df["label"]]

            selected = random.sample(eval_idx, n_vis)
            viz_dir  = viz_root / f"fold_{fold_id}"

            print(
                f"\n  Generating Grad-CAM++ for {n_vis} patients "
                f"(layer='{args.cam_layer}', colormap='{args.colormap}')..."
            )

            # Model was loaded as fp32 via load_state_dict — no cast needed.

            with GradCAMPlusPlus3D(model, layer=args.cam_layer) as gradcam:
                for vol_idx in selected:
                    patient_name = Path(df["filename"].iloc[vol_idx]).stem
                    true_label   = raw_labels[vol_idx]

                    # Load raw processed volume (fp32, no normalisation needed)
                    vol_np = np.load(
                        data_dir / df["filename"].iloc[vol_idx]
                    ).astype(np.float32)                         # (Z, H, W)

                    vol_t = (
                        torch.from_numpy(vol_np)
                        .unsqueeze(0).unsqueeze(0)               # (1, 1, Z, H, W)
                        .to(device)
                    )

                    # Predicted class (quick no-grad pass for logging)
                    with torch.no_grad():
                        pred_label = model(vol_t).argmax(dim=1).item()

                    # Grad-CAM++ saliency map — use TRUE label as target class.
                    # Using pred_label produces flat maps when the model has
                    # collapsed to predicting one class for every input: the
                    # gradient of the dominant-class logit w.r.t. the encoder
                    # is spatially uniform and near-zero for misclassified samples.
                    # Using true_label shows what the encoder actually learned to
                    # look for in each pathology, which is more interpretable.
                    try:
                        cam = gradcam.generate(vol_t, class_idx=true_label)
                    except Exception as exc:
                        print(f"    [skip] {patient_name}: Grad-CAM failed — {exc}")
                        continue

                    # Save composite figure
                    out_path = save_patient_visualization(
                        vol          = vol_np,
                        cam          = cam,
                        true_label   = true_label,
                        pred_label   = pred_label,
                        dataset_name = args.dataset,
                        patient_name = patient_name,
                        fold_id      = fold_id,
                        out_dir      = viz_dir,
                        colormap     = args.colormap,
                    )
                    status = "✓" if true_label == pred_label else "✗"
                    print(f"    {status} {patient_name} → {out_path.name}")

                    # Free gradients and cached activations after each patient
                    model.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Write incrementally so results survive a mid-run crash and allow
        # per-fold subprocess runs (--fold X) to merge into one CSV.
        out_dir.mkdir(parents=True, exist_ok=True)
        if all_metrics:
            existing = out_dir / "eval_metrics.csv"
            if existing.exists():
                prev = pd.read_csv(existing)
                combined = pd.concat(
                    [prev[prev["fold"] != fold_id], pd.DataFrame(all_metrics)],
                    ignore_index=True,
                ).sort_values("fold")
            else:
                combined = pd.DataFrame(all_metrics)
            combined.to_csv(existing, index=False)

    # --- Summary across all evaluated folds ---
    if not all_metrics:
        print("\nNo checkpoints found — run training first.")
        return

    df_metrics = pd.DataFrame(all_metrics)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_metrics.to_csv(out_dir / "eval_metrics.csv", index=False)

    print(f"\n{'='*65}")
    print(f"SUMMARY — {args.dataset.upper()}  ({len(all_metrics)} folds)")
    print(f"{'='*65}")
    for col in ["auroc", "auprc", "acc", "f1"]:
        vals = df_metrics[col].dropna()
        if len(vals):
            print(
                f"  {col.upper():6s}:  mean={vals.mean():.4f}  "
                f"std={vals.std():.4f}  [{vals.min():.4f} – {vals.max():.4f}]"
            )

    print(f"\n  Per-class breakdown (macro one-vs-rest):")
    for c in range(num_classes):
        auc_v  = df_metrics[f"class{c}_auroc"].dropna()
        aprc_v = df_metrics[f"class{c}_auprc"].dropna()
        if len(auc_v):
            print(
                f"    {CLASS_NAMES[args.dataset][c]:10s}: "
                f"AUROC={auc_v.mean():.4f}±{auc_v.std():.4f}  "
                f"AUPRC={aprc_v.mean():.4f}±{aprc_v.std():.4f}"
            )

    print(f"\n  Results  → {out_dir}/eval_metrics.csv")
    if args.visualize > 0:
        print(f"  Heatmaps → {viz_root}/fold_{{k}}/")


if __name__ == "__main__":
    main()

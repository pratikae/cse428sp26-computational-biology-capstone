"""
OCTCube fine-tuning — Phase 4

Label-restricted 10-fold cross-validation:
  Fold k is the TRAINING set (1 fold ≈ 10% of patients).
  Remaining 9 folds form the EVALUATION set (≈ 90% of patients).
  This inverts the usual train/test convention to match the paper's low-data regime.

Patient-level splitting:
  OIMHS    : split by clinical Patient ID from demographics xlsx.
             Dual-eye patients (6 total) are always kept together in the same fold.
  Glaucoma : split by 6-digit patient ID embedded in the filename.

Usage:
  python train.py --dataset glaucoma --checkpoint /path/to/octcube.pth
  python train.py --dataset oimhs    --checkpoint /path/to/octcube.pth
  python train.py --dataset glaucoma              # random-init baseline
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from models.octcube_model import (
    build_octcube_duke14,
    build_octcube_glaucoma,
    build_octcube_oimhs,
    load_pretrained_weights,
)


# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------

# OIMHS: raw CSV stores stage numbers 2/3/4 → remap to 0/1/2
OIMHS_LABEL_MAP = {2: 0, 3: 1, 4: 2}
# Glaucoma: raw CSV stores "Normal" / "POAG"
GLAUCOMA_LABEL_MAP = {"Normal": 0, "POAG": 1}
# DUKE14: raw CSV stores class name strings
DUKE14_LABEL_MAP = {"AMD": 0, "DME": 1, "NORMAL": 2}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class OCTDataset(Dataset):
    """
    Loads preprocessed .npy volumes from data/processed/{dataset}/.

    For OIMHS   : remaps stage labels {2→0, 3→1, 4→2}.
    For Glaucoma: remaps string labels {"Normal"→0, "POAG"→1}.
    Augmentation (training only): random left-right flip along the W axis.
    Vertical flip is intentionally omitted — it would invert the OCT depth
    direction (vitreous/retina orientation), corrupting diagnostic features.
    """

    def __init__(
        self,
        data_dir: str | Path,
        labels_csv: str | Path,
        dataset_name: str,
        augment: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.augment = augment

        df = pd.read_csv(labels_csv)
        self.filenames = df["filename"].tolist()

        if dataset_name == "oimhs":
            self.labels = [OIMHS_LABEL_MAP[int(l)] for l in df["label"]]
        elif dataset_name == "duke14":
            self.labels = [DUKE14_LABEL_MAP[str(l)] for l in df["label"]]
        else:
            self.labels = [GLAUCOMA_LABEL_MAP[str(l)] for l in df["label"]]

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        vol = np.load(self.data_dir / self.filenames[idx]).astype(np.float32)
        vol = torch.from_numpy(vol).unsqueeze(0)   # (1, Z, H, W)

        if self.augment and torch.rand(1).item() > 0.5:
            vol = vol.flip(-1)   # random horizontal flip (W axis)

        return vol, self.labels[idx]


# ---------------------------------------------------------------------------
# Patient-level split helpers
# ---------------------------------------------------------------------------

def get_glaucoma_patient_id(filename: str) -> str:
    """
    Extract the 6-digit patient ID from a glaucoma filename.
    E.g. 'Normal-000002-2009-10-28-OD.npy' -> '000002'
    Both Normal and POAG filenames follow the same pattern.
    """
    return Path(filename).stem.split("-")[1]


def get_duke14_patient_id(filename: str) -> str:
    """
    Extract patient folder name from a DUKE14 filename.
    E.g. 'duke14_AMD1.npy' -> 'AMD1'
    Each of the 45 folders is a unique patient (no multi-eye issue).
    """
    return Path(filename).stem.replace("duke14_", "")


def build_oimhs_eye_to_patient(xlsx_path: str | Path) -> dict[int, int]:
    """
    Read OIMHS demographics spreadsheet.
    Returns {eye_id (int): clinical_patient_id (int)}.
    Eye IDs without a corresponding processed volume are included but harmless.
    """
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    mapping: dict[int, int] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        patient_id, eye_id = int(row[0]), int(row[1])
        mapping[eye_id] = patient_id
    return mapping


def build_patient_folds(
    filenames: list[str],
    labels: list[int],
    patient_ids: list,
    n_folds: int = 10,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """
    Patient-level stratified k-fold with INVERTED split for label-restricted CV.

    StratifiedKFold yields (large_split=9 folds, small_split=1 fold).
    We SWAP: train on small_split (1 fold / ~10%), eval on large_split (9 folds / ~90%).

    Stratification is at the patient level: each patient gets exactly one label
    (all volumes belonging to the same patient share the same class in both datasets).

    Returns:
        list of (train_vol_indices, eval_vol_indices) — one entry per fold.
    """
    df = pd.DataFrame({
        "vol_idx": range(len(filenames)),
        "patient_id": patient_ids,
        "label": labels,
    })

    # One representative label per patient (should be identical for all volumes)
    patients = (
        df.groupby("patient_id")["label"]
        .first()
        .reset_index()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    all_folds: list[tuple[list[int], list[int]]] = []
    for large_idx, small_idx in skf.split(patients["patient_id"], patients["label"]):
        # label-restricted: train on the small 1-fold split
        train_pids = set(patients.iloc[small_idx]["patient_id"])
        eval_pids  = set(patients.iloc[large_idx]["patient_id"])

        train_vols = df[df["patient_id"].isin(train_pids)]["vol_idx"].tolist()
        eval_vols  = df[df["patient_id"].isin(eval_pids)] ["vol_idx"].tolist()
        all_folds.append((train_vols, eval_vols))

    return all_folds


def build_ratio_splits(
    filenames: list[str],
    labels: list[int],
    patient_ids: list,
    train_ratio: float,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """
    Patient-level stratified random splits for the ratio-based study.

    For each of n_splits independent random draws: train_ratio of patient IDs
    go to training, (1 - train_ratio) go to evaluation.  Both eyes of a dual-eye
    patient always stay in the same partition.

    Returns:
        list of (train_vol_indices, eval_vol_indices) — one entry per split.
    """
    df = pd.DataFrame({
        "vol_idx":    range(len(filenames)),
        "patient_id": patient_ids,
        "label":      labels,
    })

    patients = (
        df.groupby("patient_id")["label"]
        .first()
        .reset_index()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )

    sss = StratifiedShuffleSplit(
        n_splits=n_splits, train_size=train_ratio, random_state=seed
    )

    all_splits: list[tuple[list[int], list[int]]] = []
    for train_idx, eval_idx in sss.split(patients["patient_id"], patients["label"]):
        train_pids = set(patients.iloc[train_idx]["patient_id"])
        eval_pids  = set(patients.iloc[eval_idx]["patient_id"])
        train_vols = df[df["patient_id"].isin(train_pids)]["vol_idx"].tolist()
        eval_vols  = df[df["patient_id"].isin(eval_pids)]["vol_idx"].tolist()
        all_splits.append((train_vols, eval_vols))

    return all_splits


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(labels, preds))
    f1  = float(f1_score(labels, preds, average="macro", zero_division=0))

    try:
        if num_classes == 2:
            auc = float(roc_auc_score(labels, probs[:, 1]))
        else:
            auc = float(
                roc_auc_score(labels, probs, multi_class="ovr", average="macro")
            )
    except ValueError:
        auc = float("nan")

    return {"acc": acc, "auc": auc, "f1": f1}


# ---------------------------------------------------------------------------
# Layer-wise LR decay (LLRD)
# ---------------------------------------------------------------------------

def get_layer_id(name: str, num_encoder_layers: int) -> int:
    """
    Map a parameter name to a depth index for LLRD.

    Convention (matches the MAE fine-tuning implementation):
      0                       = embedding layers (cube_embed, pos_embed, pos_drop)
      1 .. num_encoder_layers = transformer blocks 0 .. N-1
      num_encoder_layers + 1  = final norm + prediction head  ← highest LR

    ViT-Large has num_encoder_layers=24, so the head is at depth 25.
    """
    if any(name.startswith(p) for p in (
        "cube_embed", "z_pos_embed", "spatial_pos_embed", "pos_drop"
    )):
        return 0
    if name.startswith("blocks."):
        block_idx = int(name.split(".")[1])
        return block_idx + 1          # block 0 → depth 1, block 23 → depth 24
    # norm.* and head.* sit at the top
    return num_encoder_layers + 1


def build_param_groups(
    model: nn.Module,
    base_lr: float,
    llrd_decay: float = 0.65,
    weight_decay: float = 0.05,
    verbose: bool = False,
) -> list[dict]:
    """
    Build AdamW parameter groups with layer-wise LR decay.

    The prediction head receives base_lr (decay^0).  Each layer going toward
    the input is multiplied by llrd_decay:

      head / final norm         lr = base_lr * 0.65^0   = base_lr
      block 23 (top block)      lr = base_lr * 0.65^1
      block 22                  lr = base_lr * 0.65^2
      ...
      block  0                  lr = base_lr * 0.65^24  ≈ base_lr * 3.2e-5
      cube_embed / pos_embed    lr = base_lr * 0.65^25  ≈ base_lr * 2.1e-5

    Biases and all LayerNorm parameters are exempted from weight_decay
    (standard ViT fine-tuning practice from the MAE paper).

    Each group dict includes 'initial_lr' so that _set_lr() can apply the
    warmup/cosine schedule as a multiplicative scale without losing the
    per-layer LR ratios.
    """
    num_layers = len(model.blocks)   # 24 for ViT-Large

    # Key: (layer_id, no_weight_decay) → accumulate params with identical settings
    buckets: dict[tuple[int, bool], dict] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        layer_id = get_layer_id(name, num_layers)
        layer_lr = base_lr * (llrd_decay ** (num_layers + 1 - layer_id))

        # No weight decay for biases and all LayerNorm parameters
        no_wd = name.endswith(".bias") or ".norm" in name or name.startswith("norm.")

        key = (layer_id, no_wd)
        if key not in buckets:
            buckets[key] = {
                "params": [],
                "initial_lr": layer_lr,
                "lr": layer_lr,
                "weight_decay": 0.0 if no_wd else weight_decay,
            }
        buckets[key]["params"].append(param)

    groups = list(buckets.values())

    if verbose:
        # Print one representative row per unique initial_lr (compact summary)
        seen_lrs: set[float] = set()
        print("  LLRD parameter groups (unique lr values):")
        for g in sorted(groups, key=lambda g: -g["initial_lr"]):
            ilr = g["initial_lr"]
            if ilr not in seen_lrs:
                n_params = sum(p.numel() for p in g["params"])
                print(f"    initial_lr={ilr:.3e}  wd={g['weight_decay']:.2f}  params={n_params:,}")
                seen_lrs.add(ilr)

    return groups


# ---------------------------------------------------------------------------
# Training / evaluation passes
# ---------------------------------------------------------------------------

def _set_lr(optimizer: torch.optim.Optimizer, epoch: int, args: argparse.Namespace) -> float:
    """
    Compute schedule scale and apply it to every param group's initial_lr.

    Warmup  (epochs 1 → warmup_epochs): linear ramp from 1/warmup_epochs to 1.0.
      - epoch 1  → scale = 1/10 = 0.10  (paper: "from 0 to peak")
      - epoch 10 → scale = 10/10 = 1.00 (peak)

    Cosine decay (epochs warmup_epochs+1 → total_epochs):
      - epoch 11  → scale just below 1.0
      - epoch 100 → scale = eta_min / base_lr ≈ 2e-4 (eta_min = 1e-6)

    Each group's absolute LR = pg["initial_lr"] * scale, so LLRD ratios are
    preserved throughout training — the head stays at base_lr * scale while
    early encoder blocks stay proportionally lower.

    Returns the head (peak) LR for logging.
    """
    if epoch <= args.warmup_epochs:
        scale = epoch / args.warmup_epochs
    else:
        progress    = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        eta_min_r   = 1e-6 / args.lr               # eta_min as fraction of peak lr
        scale       = eta_min_r + (1.0 - eta_min_r) * 0.5 * (1.0 + math.cos(math.pi * progress))

    for pg in optimizer.param_groups:
        pg["lr"] = pg["initial_lr"] * scale

    # Return the head group's LR (highest initial_lr = base_lr) for logging
    return max(pg["initial_lr"] for pg in optimizer.param_groups) * scale


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for vol, label in loader:
        vol   = vol.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            logits = model(vol)
            loss   = criterion(logits, label)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_labels: list[np.ndarray] = []
    all_probs:  list[np.ndarray] = []

    for vol, label in loader:
        vol   = vol.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            logits = model(vol)
            loss   = criterion(logits, label)

        total_loss += loss.item()
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_labels.append(label.cpu().numpy())
        all_probs.append(probs)

    labels_arr = np.concatenate(all_labels)
    probs_arr  = np.vstack(all_probs)
    metrics    = compute_metrics(labels_arr, probs_arr, num_classes)
    metrics["loss"] = total_loss / max(len(loader), 1)
    return metrics


# ---------------------------------------------------------------------------
# Per-fold training loop
# ---------------------------------------------------------------------------

def train_fold(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    fold_id: int,
    ckpt_dir: Path,
    num_classes: int,
) -> tuple[list[dict], float]:
    # Inverse-frequency class weights to handle severe OIMHS class imbalance
    # (Stage2≈2, Stage3≈4, Stage4≈9 samples per fold).
    train_labels = torch.tensor([
        train_loader.dataset[i][1] for i in range(len(train_loader.dataset))
    ])
    counts = torch.bincount(train_labels, minlength=num_classes).float().clamp(min=1)
    class_weights = (len(train_labels) / (num_classes * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    # Build per-layer param groups with LLRD factor 0.65 (per paper).
    # Each group carries 'initial_lr'; _set_lr() will scale them each epoch.
    param_groups = build_param_groups(
        model, base_lr=args.lr, llrd_decay=0.65, weight_decay=0.05,
        verbose=(fold_id == 0),
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    scaler = torch.amp.GradScaler(device=device.type)

    best_auc  = -1.0
    _ratio_tag  = f"_ratio{int(args.train_ratio * 100)}" if args.train_ratio else ""
    _split_word = "split" if args.train_ratio else "fold"
    best_ckpt = ckpt_dir / f"{args.dataset}{_ratio_tag}_{_split_word}{fold_id}_best.pt"
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        lr_now       = _set_lr(optimizer, epoch, args)
        train_loss   = train_epoch(model, train_loader, optimizer, scaler, criterion, device)
        eval_metrics = eval_epoch(model, eval_loader, criterion, device, num_classes)

        row = {
            "fold": fold_id,
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_loss,
            **{f"eval_{k}": v for k, v in eval_metrics.items()},
        }
        history.append(row)

        if epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"  Fold {fold_id} | Ep {epoch:3d}/{args.epochs} | "
                f"lr={lr_now:.2e} | train_loss={train_loss:.4f} | "
                f"eval_auc={eval_metrics['auc']:.4f} | "
                f"eval_acc={eval_metrics['acc']:.4f} | "
                f"eval_f1={eval_metrics['f1']:.4f}"
            )

        if not math.isnan(eval_metrics["auc"]) and eval_metrics["auc"] > best_auc:
            best_auc = eval_metrics["auc"]
            # Save in fp16 to halve checkpoint size (~600 MB vs ~1.2 GB per fold)
            fp16_state = {k: v.half() for k, v in model.state_dict().items()}
            torch.save({"epoch": epoch, "model": fp16_state, "auc": best_auc}, best_ckpt)

    print(f"  Fold {fold_id} best eval AUC: {best_auc:.4f}  (saved → {best_ckpt.name})")
    return history, best_auc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="OCTCube label-restricted 10-fold fine-tuning"
    )
    parser.add_argument(
        "--dataset", choices=["glaucoma", "oimhs", "duke14"], required=True,
        help="Which dataset to fine-tune on",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to OCTCube pre-trained .pth weights (omit for random-init baseline)",
    )
    parser.add_argument("--data_root",     type=str,   default="data/processed")
    parser.add_argument("--output_dir",    type=str,   default="results")
    parser.add_argument("--epochs",        type=int,   default=100)
    parser.add_argument("--warmup_epochs", type=int,   default=10)
    parser.add_argument("--lr",            type=float, default=5e-3)
    parser.add_argument("--n_folds",       type=int,   default=10)
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--num_workers",   type=int,   default=4)
    parser.add_argument(
        "--train_ratio", type=float, default=None,
        help="If set, run 5 stratified random splits at this train fraction "
             "(e.g. 0.8) instead of the 10-fold label-restricted CV.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir   = Path(args.data_root) / args.dataset
    labels_csv = data_dir / "labels.csv"
    ckpt_dir   = Path("models/checkpoints")
    ratio_tag  = f"_ratio{int(args.train_ratio * 100)}" if args.train_ratio else ""
    out_dir    = Path(args.output_dir) / (args.dataset + ratio_tag)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Read metadata ---
    df = pd.read_csv(labels_csv)
    num_classes = 3 if args.dataset in ("oimhs", "duke14") else 2

    if args.dataset == "oimhs":
        labels = [OIMHS_LABEL_MAP[int(l)] for l in df["label"]]
    elif args.dataset == "duke14":
        labels = [DUKE14_LABEL_MAP[str(l)] for l in df["label"]]
    else:
        labels = [GLAUCOMA_LABEL_MAP[str(l)] for l in df["label"]]

    # --- Patient IDs ---
    if args.dataset == "oimhs":
        xlsx = "data/raw/oimhs/Demographics of the participants.xlsx"
        eye_to_patient = build_oimhs_eye_to_patient(xlsx)
        patient_ids: list = []
        for fname in df["filename"]:
            eye_id = int(Path(fname).stem.replace("oimhs_patient", ""))
            # Fallback to eye_id if not in demographics (shouldn't happen)
            patient_ids.append(eye_to_patient.get(eye_id, -eye_id))
    elif args.dataset == "duke14":
        patient_ids = [get_duke14_patient_id(f) for f in df["filename"]]
    else:
        patient_ids = [get_glaucoma_patient_id(f) for f in df["filename"]]

    n_patients = len(set(patient_ids))
    print(f"Dataset : {args.dataset}  |  {len(df)} volumes  |  {n_patients} unique patients")
    print(f"Classes : {num_classes}  |  distribution: {pd.Series(labels).value_counts().to_dict()}")

    # --- Build patient-level splits ---
    if args.train_ratio is not None:
        n_splits = 5
        folds = build_ratio_splits(
            df["filename"].tolist(), labels, patient_ids,
            args.train_ratio, n_splits=n_splits, seed=args.seed,
        )
        pct = int(args.train_ratio * 100)
        print(f"\n{pct}/{100-pct} ratio split — {n_splits} random draws (patient-level stratified):")
        for i, (tr, ev) in enumerate(folds):
            print(f"  Split {i}: train={len(tr):4d} vols | eval={len(ev):4d} vols")
    else:
        folds = build_patient_folds(
            df["filename"].tolist(), labels, patient_ids, args.n_folds, args.seed
        )
        print(f"\n{args.n_folds}-fold label-restricted split (train=1 fold, eval={args.n_folds-1} folds):")
        for i, (tr, ev) in enumerate(folds):
            print(f"  Fold {i}: train={len(tr):4d} vols | eval={len(ev):4d} vols")

    # Datasets created once — augmented version for training, plain for eval
    aug_dataset    = OCTDataset(data_dir, labels_csv, args.dataset, augment=True)
    no_aug_dataset = OCTDataset(data_dir, labels_csv, args.dataset, augment=False)

    # --- 10-fold cross-validation ---
    all_history: list[dict] = []
    fold_best_aucs: list[float] = []

    for fold_id, (train_indices, eval_indices) in enumerate(folds):
        split_label = "SPLIT" if args.train_ratio else "FOLD"
        print(f"\n{'='*65}")
        print(
            f"{split_label} {fold_id}  |  train={len(train_indices)} volumes"
            f"  |  eval={len(eval_indices)} volumes"
        )
        print(f"{'='*65}")

        # Verify no patient-level leakage
        train_pids = {patient_ids[i] for i in train_indices}
        eval_pids  = {patient_ids[i] for i in eval_indices}
        overlap    = train_pids & eval_pids
        if overlap:
            raise RuntimeError(
                f"Fold {fold_id}: patient leakage detected — "
                f"{len(overlap)} patients appear in both train and eval!"
            )

        train_loader = DataLoader(
            Subset(aug_dataset,    train_indices),
            batch_size=1, shuffle=True,  num_workers=args.num_workers, pin_memory=True,
        )
        eval_loader = DataLoader(
            Subset(no_aug_dataset, eval_indices),
            batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True,
        )

        # Fresh model for each fold
        if args.dataset == "glaucoma":
            model = build_octcube_glaucoma().to(device)
        elif args.dataset == "duke14":
            model = build_octcube_duke14().to(device)
        else:
            model = build_octcube_oimhs().to(device)

        if args.checkpoint:
            print(f"  Loading pre-trained weights: {args.checkpoint}")
            load_pretrained_weights(model, args.checkpoint)
        else:
            print("  No checkpoint — training from random initialisation")

        history, best_auc = train_fold(
            model, train_loader, eval_loader,
            device, args, fold_id, ckpt_dir, num_classes,
        )
        all_history.extend(history)
        fold_best_aucs.append(best_auc)

        # Incrementally save history in case of mid-run crash
        pd.DataFrame(all_history).to_csv(out_dir / "fold_history.csv", index=False)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- Final summary ---
    print(f"\n{'='*65}")
    print(f"FINAL RESULTS — {args.dataset.upper()}")
    print(f"{'='*65}")
    for i, auc in enumerate(fold_best_aucs):
        print(f"  Fold {i:2d}: best eval AUC = {auc:.4f}")
    mean_auc = float(np.mean(fold_best_aucs))
    std_auc  = float(np.std(fold_best_aucs))
    print(f"\n  Mean AUC = {mean_auc:.4f}  ±  {std_auc:.4f}  (std across folds)")

    summary = pd.DataFrame({
        "split": range(len(fold_best_aucs)),
        "best_auc": fold_best_aucs,
    })
    summary.to_csv(out_dir / "summary.csv", index=False)

    print(f"\nHistory → {out_dir}/fold_history.csv")
    print(f"Summary → {out_dir}/summary.csv")
    print(f"Checkpoints → models/checkpoints/{args.dataset}_fold*_best.pt")


if __name__ == "__main__":
    main()

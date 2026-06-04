# OCTCube Fine-Tuning for Retinal OCT Classification

Fine-tuning the [OCTCube](https://github.com/ZucksLiu/OCTCube) ViT-Large encoder on three retinal OCT datasets under a low-resource, label-restricted cross-validation protocol.

## Datasets

| Dataset | Task | Volumes | Classes |
|---------|------|---------|---------|
| Glaucoma (Zenodo 1481223) | Glaucoma detection | 1,110 | Normal / POAG |
| OIMHS (Figshare 23508453) | Macular hole staging | 124 patients | Stage 2 / 3 / 4 |
| DUKE14 | Retinal disease classification | 45 patients | AMD / DME / Normal |

Raw data and preprocessing produce volumes of shapes `(64,128,128)`, `(17,256,256)`, and `(33,128,128)` respectively. Data is stored externally and not tracked in this repo.

## Method

- **Model**: OCTCube ViT-Large (`models/octcube_model.py`) — CubeEmbed tokenizer, 24-block transformer with FlashAttention-2, learnable 3D positional embeddings
- **Training**: AdamW (lr=5e-3, wd=0.05), 100 epochs, linear warmup + cosine decay, AMP fp16, inverse-frequency class weights + label smoothing
- **Protocol**: 10-fold (Glaucoma / OIMHS) or 5-fold (DUKE14) label-restricted cross-validation — each fold trains on ≈10% of patients and evaluates on the remaining 90%
- **Evaluation**: `scripts/evaluate_and_visualize.py` — macro AUROC, AUPRC, per-class OvR AUROC, 3D Grad-CAM++ heatmaps

## Results

| Dataset | Macro AUROC | Notes |
|---------|------------|-------|
| DUKE14 | **0.822 ± 0.022** | AMD=0.847, DME=0.648, Normal=0.972 |
| Glaucoma | **0.633 ± 0.036** | Normal=POAG=0.633 (binary OvR symmetry) |
| OIMHS (10/90) | **0.491 ± 0.052** | Stage 2=0.473, Stage 3=0.500, Stage 4=0.501 |
| OIMHS (80/20) | **0.653 ± 0.033** | Higher-data regime for comparison |

Summary figures: [`results/figures/`](results/figures/)

## Project Structure

```
.
├── train.py                        # Main training script (10-fold / ratio-based CV)
├── models/
│   └── octcube_model.py            # OCTCube ViT-Large + dataset-specific build fns
├── scripts/
│   ├── preprocess.py               # OTSU crop, intensity norm, volume resize
│   ├── evaluate_and_visualize.py   # AUROC/AUPRC eval + 3D Grad-CAM++ heatmaps
│   ├── make_plots.py               # Summary figures (cross-dataset comparison)
│   ├── make_duke14_plots.py        # DUKE14-specific 3-panel figure
│   ├── download_datasets.py        # Resumable dataset download helpers
│   └── verify_*.py                 # Data integrity checks
├── results/
│   ├── figures/                    # Summary PNG figures
│   ├── duke14/                     # Per-fold metrics CSV + Grad-CAM PNGs
│   ├── glaucoma/                   # Per-fold metrics CSV + Grad-CAM PNGs
│   ├── oimhs/                      # Per-fold metrics CSV + Grad-CAM PNGs
│   └── oimhs_ratio80/              # 80/20 ratio experiment metrics
├── logs/                           # Training and evaluation run logs
├── PROGRESS.md                     # Phase-by-phase progress tracker
└── DEVLOG.md                       # Bugs, fixes, and design decisions
```

## Setup

```bash
conda activate octcube
# Pretrained weights: OCTCube.pth (~3.7 GB) placed in models/checkpoints/
# Processed data: data/processed/{glaucoma,oimhs,duke14}/
```

## Running

```bash
# Train (e.g. OIMHS 10-fold)
python train.py --dataset oimhs

# Train with 80/20 ratio protocol
python train.py --dataset oimhs --train_ratio 0.8

# Evaluate and generate Grad-CAM heatmaps
python scripts/evaluate_and_visualize.py --dataset duke14

# Reproduce summary figures
python scripts/make_plots.py
python scripts/make_duke14_plots.py
```

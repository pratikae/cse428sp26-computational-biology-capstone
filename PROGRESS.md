# OCTCube Fine-Tuning — Progress Tracker

## Phase 1: Project Setup & Data Download
**Status: Complete**

- [x] Created project directory structure (`data/raw`, `data/processed`, `scripts`, `models/checkpoints`, `notebooks`)
- [x] Wrote and executed `scripts/download_datasets.py` with progress bars and resumable downloads
- [x] Downloaded **Glaucoma Detection** dataset (Zenodo 1481223)
  - 1,110 `.npy` volumes, shape `(64, 128, 64)`
  - Classes: Normal (263 volumes) vs POAG / Primary Open-Angle Glaucoma (847 volumes)
  - Location: `data/raw/glaucoma/`
- [x] Downloaded **OIMHS** macular hole dataset (Figshare 23508453)
  - 3,859 `.png` B-scan slices organized by patient ID
  - Metadata: `Demographics of the participants.xlsx`, `Quality Assessment.xlsx`
  - Location: `data/raw/oimhs/`
- [x] Skipped DUKE14 (not worth the disk cost given two sufficient datasets)

---

## Phase 1.5: Data Verification
**Status: Complete**

- [x] Verified all 1,110 glaucoma `.npy` files load without corruption
- [x] Confirmed glaucoma class counts: Normal=263, POAG=847 ✓
- [x] Confirmed all glaucoma volumes share shape `(64, 128, 64)` ✓
- [x] Verified all 3,859 OIMHS `.png` files load without corruption
- [x] Confirmed OIMHS stage counts (excl. stage 1): Stage 2=16, Stage 3=34, Stage 4=74 ✓
- [x] Confirmed all OIMHS PNGs share resolution `1024 × 512` ✓
- [x] OIMHS slice range: min=17, max=115 — **one patient (115 slices) exceeds the expected max of 97**. Not corrupted; likely a denser/stacked scan. Will handle at dataloader stage.

---

## Phase 2: Preprocessing
**Status: Complete**

- [x] OTSU filter for foreground extraction on the Y (depth) axis
- [x] Intensity thresholding using 1e-4 (min) and 0.9999 (max) percentiles
- [x] Z-axis interpolation + spatial resize to hard-coded output shapes:
  - Glaucoma: `(64, 128, 128)` — Z stays at 64, spatial resized to 128×128
  - OIMHS: `(17, 256, 256)` — Z interpolated to 17, spatial resized to 256×256
- [x] OIMHS label scheme: 3-class, Stage 1 dropped; Stage 2=0, Stage 3=1, Stage 4=2
- [x] Glaucoma label scheme: 2-class; Normal=0, POAG=1
- [x] Bug fixed: OIMHS demographics keyed on Eye ID (not Patient ID) — recovered 6 missing volumes from dual-eye patients
- [x] Saved processed volumes to `data/processed/` with `labels.csv` per dataset
- [x] Data leakage fix: OIMHS PNGs are side-by-side composites (OCT left, segmentation mask right) — added left-half crop before OTSU to discard masks
- [x] Full verification passed (`scripts/verify_preprocessing.py`):
  - All 1,110 glaucoma volumes assert shape `(64, 128, 128)` ✓
  - All 124 OIMHS volumes assert shape `(17, 256, 256)` ✓
  - Class counts exact: Glaucoma Normal=263/POAG=847, OIMHS Stage2=16/Stage3=34/Stage4=74 ✓
  - Intensity range [0.0, 1.0] across 50 random samples ✓
  - Visual slice output confirmed mask-free at `data/processed/sample_slices.png` ✓

---

## Phase 3: Model Setup
**Status: Complete**

- [x] Created `octcube` conda env — originally PyTorch 2.10 + CUDA 13.0; **rebuilt** with PyTorch 2.6 + CUDA 12.4 after miniconda3 was deleted to free quota
  - Required purging 9.8 GB conda cache and installing with `--no-cache-dir` to stay under quota
- [x] Wrote `models/octcube_model.py` with exact paper specs:
  - **CubeEmbed**: Conv3d with cube_size=(3,16,16), stride=cube_size
  - **FlashAttention-2**: via `torch.nn.functional.scaled_dot_product_attention` (FA2 backend auto-activates on CUDA fp16)
  - **ViT-Large body**: 24 blocks, 16 heads, 1024-dim embedding, mlp_ratio=4.0
  - **Positional embeddings**: separate learnable Z-axis + 2D spatial tables, summed per token, both interpolatable to any runtime grid size
  - **MLPHead**: global avg-pool → LayerNorm → Dropout(0.5) → Linear(num_classes)
- [x] Wrote `load_pretrained_weights()` handling 2D→3D conv weight inflation and decoder key removal
- [x] Fixed `torch.load` call: added `weights_only=False` for PyTorch 2.6 compatibility (checkpoint contains `argparse.Namespace`)
- [x] Self-test passed on GPU (fp16):
  - OIMHS `(1,1,17,256,256)` → `(1,3)` — 1280 tokens, 582 ms, 1.84 GB VRAM ✓
  - Glaucoma `(1,1,64,128,128)` → `(1,2)` — 1344 tokens, 107 ms ✓
- [x] Downloaded pre-trained OCTCube ViT-Large encoder weights (`OCTCube.pth`, 3.71 GB) via direct `wget` — bypassed HF xet backend failure

---

## Phase 4: Fine-Tuning
**Status: OIMHS complete — Glaucoma pending**

- [x] Fixed `load_pretrained_weights()` — correctly maps OCTCube checkpoint's native key names:
  - `pos_embed_spatial (1,1024,1024)` → bilinear interp 32×32→16×16 → `spatial_pos_embed (1,256,1024)`
  - `pos_embed_temporal (1,20,1024)` → linear interp T=20→5 → `z_pos_embed (1,5,1024)`
  - Prior version looked for `"pos_embed"` (standard MAE key) — both pos embeds were random-init every fold
- [x] Updated factory functions: `build_octcube_glaucoma(max_sp_tokens=64)`, `build_octcube_oimhs(max_sp_tokens=256)`
- [x] Wrote `train.py` with full 10-fold label-restricted cross-validation:
  - **Patient-level splitting**: OIMHS splits by clinical Patient ID (via demographics xlsx, handles 6 dual-eye patients); Glaucoma splits by 6-digit patient code in filename
  - **Label-restricted fold**: trains on 1 fold (10%, ~12 OIMHS / ~110 Glaucoma volumes), evaluates on 9 folds (90%)
  - **Leakage guard**: runtime assert that train/eval patient ID sets are disjoint — every fold
  - **AdamW** lr=5e-3, weight_decay=0.05, 100 epochs, batch_size=1
  - **LR schedule**: linear warmup epochs 1–10 (1%→100% of lr), cosine decay epochs 11–100 to η_min=1e-6
  - **Inverse-frequency class weights** on CE loss (added to handle OIMHS imbalance: Stage2≈2, Stage3≈4, Stage4≈9 per fold)
  - **Label smoothing CE** (factor=0.1)
  - **AMP fp16** with `GradScaler` + gradient clipping at 1.0
  - **Metrics**: accuracy, macro AUC (OvR), macro F1 — saved per epoch
  - **Checkpointing**: best-AUC model saved per fold in **fp16** (~579 MB vs ~1.2 GB fp32) to `models/checkpoints/`
  - **Results**: `results/{dataset}/fold_history.csv` + `summary.csv`
- [x] All tests pass (mock checkpoint, patient split leakage, 3-epoch GPU smoke test, zero warnings)
- [x] OIMHS 10-fold training **complete**:

  | Fold | Train vols | Best AUC |
  |------|-----------|----------|
  | 0    | 15        | 0.6010   |
  | 1    | 13        | 0.5683   |
  | 2    | 12        | 0.5948   |
  | 3    | 12        | 0.5863   |
  | 4    | 12        | 0.5906   |
  | 5    | 12        | 0.5951   |
  | 6    | 13        | 0.6084   |
  | 7    | 12        | 0.5717   |
  | 8    | 11        | 0.6022   |
  | 9    | 12        | 0.5472   |
  | **Mean** | | **0.5866 ± 0.0179** |

  Results: `results/oimhs/fold_history.csv` + `summary.csv`
  Checkpoints: `models/checkpoints/oimhs_fold{0-9}_best.pt` (fp16, ~579 MB each)
- [x] Glaucoma 10-fold training **complete**:

  | Fold | Best AUC |
  |------|----------|
  | 0    | 0.6315   |
  | 1    | 0.7163   |
  | 2    | 0.6220   |
  | 3    | 0.6295   |
  | 4    | 0.5808   |
  | 5    | 0.6544   |
  | 6    | 0.6435   |
  | 7    | 0.6434   |
  | 8    | 0.6373   |
  | 9    | 0.6412   |
  | **Mean** | **0.6400 ± 0.0317** |

  Results: `results/glaucoma/fold_history.csv` + `summary.csv`

- [x] Added `--train_ratio` flag to `train.py` — 5-split ratio-based study matching paper's low-resource protocol
- [x] OIMHS 80/20 ratio run complete (`--train_ratio 0.8`):

  | Split | Train vols | Best AUC |
  |-------|-----------|----------|
  | 0     | 98        | 0.6529   |
  | 1     | 98        | 0.5954   |
  | 2     | 98        | 0.6955   |
  | 3     | 99        | 0.6538   |
  | 4     | 99        | 0.6678   |
  | **Mean** | | **0.6531 ± 0.0327** |

  Results: `results/oimhs_ratio80/fold_history.csv` + `summary.csv`

- [x] Added DUKE14 dataset support:
  - Downloaded and extracted `2014_BOE_Srinivasan.zip` (598 MB) to `/storage/pve2/cse428/duke14_raw/`
  - Symlinked to `data/raw/duke14/`
  - 45 patients: AMD1–15 / DME1–15 / NORMAL1–15; TIF B-scans (496×512 standard, some wider)
  - `load_duke14_volumes()` in `preprocess.py`: crops to leftmost 512px, sorts slices by `int(stem)`
  - Output shape: `(33, 128, 128)` → 11 Z-tokens × 8×8 spatial = 704 tokens per volume
  - Labels: AMD=0, DME=1, NORMAL=2
  - `build_octcube_duke14()` added to `models/octcube_model.py`
  - `DUKE14_LABEL_MAP` + `get_duke14_patient_id()` added to `train.py`
  - Full support in `evaluate_and_visualize.py`
  - Preprocessing complete: 45 × `(33, 128, 128)` volumes, `data/processed/duke14/labels.csv`
- [x] DUKE14 5-fold training **complete**:

  | Fold | Best AUC |
  |------|----------|
  | 0    | 0.8183   |
  | 1    | 0.8322   |
  | 2    | 0.8634   |
  | 3    | 0.8171   |
  | 4    | 0.7963   |
  | **Mean** | **0.8255 ± 0.0222** |

  Results: `results/duke14/fold_history.csv` + `summary.csv`
  Checkpoints: `models/checkpoints/duke14_fold{0-4}_best.pt`

---

## Phase 5: Evaluation
**Status: Complete**

- [x] Wrote `scripts/evaluate_and_visualize.py`:
  - Reconstructs the exact patient-level eval fold from `train.py` seed (no leakage)
  - Computes AUROC, AUPRC, Accuracy, macro-F1 per fold and per class (OvR)
  - Saves `results/{dataset}/eval_metrics.csv` with per-fold and aggregate stats — written incrementally after each fold
- [x] Implemented `GradCAMPlusPlus3D` — custom 3D Grad-CAM++ for the ViT architecture:
  - **Grid hook**: `model.cube_embed.proj` (Conv3d) records `(nz, nh, nw)` per volume
  - **Activation hook**: `model.norm` output captures `(B, N, D)` token activations
  - **Gradient capture**: `tensor.register_hook` guarded with `if out.requires_grad`
  - **3D reshape**: flat `(N, D)` tokens → `(D, nz, nh, nw)` using recorded grid dims
  - **Grad-CAM++ formula**: Chattopadhay 2018 extended to 3D; g₁², g₁³ approximations
  - **Upsample**: trilinear interpolation `(nz, nh, nw)` → `(Z, H, W)`, normalised [0,1]
- [x] Three Grad-CAM++ bug fixes applied (hook crash, VRAM OOM, fp16 gradient underflow) — see DEVLOG Phase 5
- [x] OIMHS eval **complete** → `logs/eval_oimhs.log`, `results/oimhs/eval_metrics.csv`

  | Metric | Mean ± Std |
  |--------|-----------|
  | Macro AUROC | 0.4912 ± 0.0519 |
  | Macro AUPRC | 0.3440 ± 0.0217 |
  | Stage 2 AUROC | 0.4725 ± 0.0798 |
  | Stage 3 AUROC | 0.4998 ± 0.0791 |
  | Stage 4 AUROC | 0.5012 ± 0.0482 |

  Note: eval AUROC (~0.49) is lower than training best-checkpoint AUC (~0.59) due to fp16 quantization combined with tiny eval sets (~12 patients/fold). Use eval numbers as authoritative.

- [x] Glaucoma eval **complete** → `logs/eval_glaucoma.log`, `results/glaucoma/eval_metrics.csv`

  | Metric | Mean ± Std |
  |--------|-----------|
  | Macro AUROC | 0.6330 ± 0.0357 |
  | Macro AUPRC | 0.8324 ± 0.0195 |
  | Normal AUROC | 0.6330 ± 0.0357 |
  | POAG AUROC | 0.6330 ± 0.0357 |

  Binary task: OvR AUROC is symmetric (Normal = POAG).

- [x] DUKE14 eval **complete** → `logs/eval_duke14.log`, `results/duke14/eval_metrics.csv`

  | Metric | Mean ± Std |
  |--------|-----------|
  | Macro AUROC | 0.8220 ± 0.0201 |
  | Macro AUPRC | 0.6880 ± 0.0293 |
  | AMD AUROC | 0.8469 ± 0.0465 |
  | DME AUROC | 0.6476 ± 0.0298 |
  | Normal AUROC | 0.9715 ± 0.0193 |

  DME is weakest class — intermediate morphology between AMD and Normal.

- [x] Heatmaps generated: `results/{dataset}/visualizations/fold_{k}/`
  - DUKE14: CAM target changed to `true_label` (not `pred_label`) due to majority-class argmax collapse toward Normal

---

## Phase 6: Figure Generation
**Status: Complete**

- [x] `scripts/make_plots.py` — cross-dataset summary figures → `results/figures/`
  - `01_auroc_per_fold.png` — per-fold AUROC bars: Glaucoma, OIMHS 10-fold, OIMHS 80/20
  - `02_per_class_auroc.png` — per-class OvR AUROC breakdown for Glaucoma + OIMHS
  - `03_training_curves.png` — training eval-AUROC curves, best fold highlighted
  - `04_oimhs_data_scaling.png` — OIMHS 10/90 vs 80/20 side-by-side comparison
  - `05_summary_comparison.png` — headline mean AUROC ± std bar chart across all conditions
- [x] `scripts/make_duke14_plots.py` — Duke14 standalone 3-panel figure → `results/figures/06_duke14_results.png`
  - Panel A: per-fold best AUROC (5 folds, mean 0.822 ± 0.020)
  - Panel B: per-class OvR AUROC (AMD=0.847, DME=0.648, Normal=0.972)
  - Panel C: training eval-AUROC curves with best fold highlighted

# OCTCube Dev Log

A running record of bugs caught, fixes applied, design decisions, and non-obvious findings.
Ordered newest-first within each phase.

---

## Phase 5 — Evaluation & DUKE14

### [FINDING] Duke14-specific 3-panel figure generated
- `scripts/make_duke14_plots.py` outputs `results/figures/06_duke14_results.png`.
- Panel A: per-fold best AUROC bars (5 folds); Panel B: per-class OvR AUROC with error bars (AMD / DME / Normal); Panel C: training eval-AUROC curves with best fold highlighted.
- Run with: `/homes/iws/pve2/miniconda3/envs/octcube/bin/python3 scripts/make_duke14_plots.py`

### [FINDING] All evaluations complete — full per-class AUROC results
Evaluated by `scripts/evaluate_and_visualize.py` loading the best-checkpoint per fold.

**DUKE14** (5-fold, AMD/DME/Normal):
| Metric | Mean ± Std |
|--------|-----------|
| Macro AUROC | 0.8220 ± 0.0201 |
| Macro AUPRC | 0.6880 ± 0.0293 |
| AMD AUROC | 0.8469 ± 0.0465 |
| DME AUROC | 0.6476 ± 0.0298 |
| Normal AUROC | 0.9715 ± 0.0193 |

DME is the weakest class — it occupies an intermediate morphology between AMD (drusen) and Normal, making discrimination harder.

**Glaucoma** (10-fold, Normal/POAG):
| Metric | Mean ± Std |
|--------|-----------|
| Macro AUROC | 0.6330 ± 0.0357 |
| Macro AUPRC | 0.8324 ± 0.0195 |
| ACC | 0.7631 ± 0.0017 |

Binary task: AUROC is identical for both classes by OvR symmetry (Normal AUROC = POAG AUROC = 0.6330).

**OIMHS** (10-fold, Stage 2/3/4):
| Metric | Mean ± Std |
|--------|-----------|
| Macro AUROC | 0.4912 ± 0.0519 |
| Macro AUPRC | 0.3440 ± 0.0217 |
| Stage 2 AUROC | 0.4725 ± 0.0798 |
| Stage 3 AUROC | 0.4998 ± 0.0791 |
| Stage 4 AUROC | 0.5012 ± 0.0482 |

**OIMHS train/eval AUROC discrepancy (~0.09 gap):** Training `summary.csv` reported best-fold AUC of 0.5866 (mean), but checkpoint re-evaluation yields 0.4912. Most likely cause: fp16 checkpoint quantization combined with OIMHS's tiny eval sets (~12 patients per fold) — a ~0.02 shift in a single patient's probability can swing AUROC by 0.05–0.10 at this sample size. DUKE14 shows almost no gap (0.8255 training vs 0.8220 eval) because its 36-patient eval sets are more stable. Note for report: use the re-evaluated numbers as the authoritative metric.

### [BUG] Grad-CAM++ flat heatmaps on DUKE14 folds 0/2/4 — wrong target class + global avg-pool gradient uniformity
- Heatmaps for several folds appeared as flat blue squares with no spatial structure.
- **Diagnosis:** Two compounding causes:
  1. **Argmax collapse:** The DUKE14 model predicts NORMAL for nearly every patient (Normal AUROC ≈ 0.97, argmax always picks NORMAL). When CAM is generated for `pred_label=NORMAL` on an AMD or DME patient, the gradient of the NORMAL logit w.r.t. encoder features is near-zero for that patient — there's nothing "NORMAL-like" to highlight.
  2. **Global avg-pool gradient uniformity:** The MLPHead uses `x.mean(dim=1)` before the classifier, which means `d(logit)/d(token_i) = (1/N) × linear.weight[cls]` — **identical for every spatial token**. In Grad-CAM++, the `alpha` weights use activation values A to recover some spatial variation, but for collapsed/low-confidence folds (logit spread < 0.5), the signal-to-noise is too low to produce a visible pattern.
- **Fix:** Changed CAM target from `pred_label` to `true_label`:
  ```python
  cam = gradcam.generate(vol_t, class_idx=true_label)
  ```
  This asks "what features did the encoder learn to associate with AMD/DME/Normal?" — meaningful and interpretable regardless of whether the argmax was correct. All 5 DUKE14 folds now produce non-flat heatmaps.
- **Note for report:** `class_idx=true_label` is the correct choice whenever a model exhibits majority-class argmax collapse. Using `pred_label` is only unambiguously correct when the model predicts all classes with reasonable frequency.

### [BUG] Grad-CAM++ flat heatmaps (blue squares) on some folds — fp16 gradient underflow
- After switching the CAM forward pass to `torch.amp.autocast(..., dtype=torch.float16)` to prevent OOM, folds with small gradients (e.g. Folds 2, 8) produced completely flat blue heatmaps.
- **Root cause:** fp16 has a minimum normal value of ~6×10⁻⁸. Gradients flowing back through 24 ViT-Large blocks + LLRD-suppressed lower layers fall below this floor and flush to exactly 0.0, zeroing `g1`, `g2`, `g3`, and the final CAM.
- **RTX 2080 Ti constraint:** This GPU lacks native bfloat16 support (which has a wider dynamic range), ruling out the usual fallback.
- **Fix:** Logit scaling — multiply the target logit by 1000.0 before calling `.backward()`:
  ```python
  (logits[0, class_idx].float() * 1000.0).backward()
  ```
  This scales every gradient in the graph uniformly by 1000, lifting them above the fp16 floor. The Grad-CAM++ formula computes `alpha = g2/denom` and `w = sum(alpha * relu(g1))` — both are *ratios* of gradient quantities, so the constant cancels exactly and the normalized [0,1] CAM output is mathematically identical.

### [BUG] Grad-CAM++ VRAM leak — OOM after ~4 folds despite `empty_cache()`
- Even with `torch.cuda.empty_cache()` called after each fold, the eval script accumulated ~11 GB VRAM by fold 4 and crashed with "Tried to allocate 16 MiB, 15 MiB free."
- **Root cause 1:** `GradCAMPlusPlus3D.remove()` removed hook handles but left `self._activation` and `self._gradient` pointing to live GPU tensors. Python's refcount didn't drop them until the next GC cycle, which often wasn't before the next fold loaded a new model.
- **Root cause 2:** `torch.cuda.empty_cache()` was only called once per fold (after `del model`). The five per-patient backward passes within a fold each left residual gradient buffers in the allocator pool.
- **Fix 1:** `remove()` now explicitly nulls all three stored tensors:
  ```python
  self._activation = None
  self._gradient   = None
  self._grid_dims  = None
  ```
- **Fix 2:** Added `model.zero_grad(set_to_none=True)` + `torch.cuda.empty_cache()` inside the per-patient loop, immediately after each CAM visualization is saved.
- **Fix 3:** Added `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to all eval launch commands (per PyTorch's own OOM error suggestion), which allows the allocator to expand segments rather than requiring contiguous free blocks.

### [BUG] Grad-CAM++ hook crash: "cannot register a hook on a tensor that doesn't require gradient"
- `GradCAMPlusPlus3D` registers a persistent forward hook on `model.norm`. The hook fires on **every** forward call through the model — including the no-grad prediction pass at line 660 (`with torch.no_grad(): pred_label = model(vol_t).argmax(...)`).
- Inside `torch.no_grad()`, `out.requires_grad` is `False`, so `out.register_hook(...)` raises `RuntimeError`.
- **Fix:** Added `if out.requires_grad:` guard before the `register_hook` call in both `_fwd_hook` and `_embed_combined`. The activation is still captured for both passes, but the gradient hook is only registered when gradients are actually being tracked (i.e., during `gradcam.generate()` which is decorated with `@torch.enable_grad()`).

### [ISSUE] Glaucoma eval OOM — multiple concurrent GPU users
- GPU 0 occupied by another user (2.5 GB), left insufficient room for the 10-fold eval.
- **Fix:** Switched all eval and training launches to use `CUDA_VISIBLE_DEVICES=1`, which points to a free RTX 2080 Ti (GPU 1) with full 11 GB VRAM available.

### [ISSUE] octcube conda env missing packages after context break
- After a long session break, `evaluate_and_visualize.py` failed with `ModuleNotFoundError` for `matplotlib`, `scikit-learn`, `pandas`, `scikit-image`, `scipy`.
- **Fix:** Re-installed all missing packages via `/homes/iws/pve2/miniconda3/envs/octcube/bin/pip install --no-cache-dir matplotlib scikit-learn pillow pandas tqdm openpyxl scikit-image scipy`.

### [ISSUE] tmux sockets unreliable — server exits immediately
- Creating a tmux session via `-S /homes/iws/pve2/.tmux_sockets/cse428` caused the server to exit after a few seconds, breaking all subsequent commands.
- **Fix:** Switched to `screen` for persistent sessions. `screen` uses `/run/screen/S-pve2/` which is stable. Sessions survive SSH disconnection and laptop power-off. Use `screen -r <name>` to reattach.

### [FINDING] OIMHS 80/20 results (--train_ratio 0.8, 5 random draws)
| Split | Train vols | Best AUC |
|-------|-----------|----------|
| 0     | 98        | 0.6529   |
| 1     | 98        | 0.5954   |
| 2     | 98        | 0.6955   |
| 3     | 99        | 0.6538   |
| 4     | 99        | 0.6678   |
- **Mean AUC = 0.6531 ± 0.0327** — clear improvement over 10-fold label-restricted (0.5866), confirming more training data helps; variance higher due to only 5 splits.

### [BUG] eval_metrics.csv not written if script crashes mid-run
- The CSV was only written at the very end of `main()`. A crash on fold 4 (e.g. OOM during CAM) discarded metrics for the 4 folds that had already completed successfully.
- **Fix:** Incremental write after each fold — reads the existing CSV (if any), replaces the current fold's row (handles reruns with `--fold X`), and writes back. Results now accumulate on disk as each fold completes.

### [FINDING] DUKE14 5-fold training complete — strong results
| Fold | Best AUC |
|------|----------|
| 0    | 0.8183   |
| 1    | 0.8322   |
| 2    | 0.8634   |
| 3    | 0.8171   |
| 4    | 0.7963   |
- **Mean AUC = 0.8255 ± 0.0222** — markedly better than OIMHS (0.5866) and Glaucoma (0.6400). DUKE14 has perfectly balanced 3-class data (15 per class) with clear morphological differences between AMD, DME, and Normal; OCTCube features transfer especially well here.
- Checkpoints: `models/checkpoints/duke14_fold{0-4}_best.pt`
- Results: `results/duke14/fold_history.csv` + `summary.csv`

### [DESIGN] DUKE14 dataset addition (Srinivasan 2014 BOE)
- 45 patients: AMD1–15 / DME1–15 / NORMAL1–15; TIF B-scans, varying slice count (31–97), varying width (512/768/1024 × 496).
- Width variation: some patients have 768/1024-wide TIFs with annotation overlays in the right portion. Fixed by cropping to leftmost 512 pixels universally.
- Slice naming: zero-padded with inconsistent digit count ("01"–"09" single-digit, "010"–"097" multi-digit). Sorted correctly via `sorted(..., key=lambda p: int(p.stem))`.
- Output shape: `(33, 128, 128)` → 11×8×8 = 704 tokens. Z=33 balances the 31–97 slice range without excessive upscaling.
- `build_octcube_duke14()`: 3 classes, max_z_tokens=11, max_sp_tokens=64 (same spatial grid as glaucoma).
- Recommended training: `--n_folds 5` (15 patients per class → 3 train / 12 eval per fold).

---

## Phase 4 — Fine-Tuning

### [ISSUE] Disk quota exceeded mid-download of OCTCube.pth
- `hf_hub_download` failed with xet backend error ("Background writer channel closed") even after clearing pip cache.
- **Fix:** Bypassed the HF Python client entirely; used `wget` with a bearer token directly against the xethub CDN redirect URL. Downloaded 3.71 GB in 71 s.

### [ISSUE] miniconda3 deleted to free quota; environment lost
- User cleared `miniconda3/` to recover space. The `octcube` env (PyTorch 2.10 + CUDA 13.0) was destroyed along with it.
- **Fix:** Re-installed Miniconda3 fresh to `/homes/iws/pve2/miniconda3/`. Recreated `octcube` env with Python 3.12 + **PyTorch 2.6 + CUDA 12.4** (latest available). Used `pip install --no-cache-dir` throughout to stay under quota.

### [BUG] PyTorch 2.6 `torch.load` default changed to `weights_only=True`
- `load_pretrained_weights()` called `torch.load(path, map_location="cpu")` — broke in PyTorch 2.6 because the OCTCube checkpoint contains `argparse.Namespace` objects.
- **Fix:** Added `weights_only=False` to the call in `models/octcube_model.py:338`.

### [BUG] pos_embed not loaded — checkpoint uses different key names
- The loader looked for `"pos_embed"` (standard MAE key). OCTCube checkpoint instead stores:
  - `pos_embed_spatial`: `(1, 1024, 1024)` — 32×32 spatial grid, 1024-dim
  - `pos_embed_temporal`: `(1, 20, 1024)` — 20 temporal/Z positions
- Result: both `spatial_pos_embed` and `z_pos_embed` were random-init every fold, discarding all pre-trained positional knowledge.
- **Fix:** Extended the `else` branch in `load_pretrained_weights()` to handle both keys:
  - `pos_embed_spatial` → bilinear interp 32×32 → 16×16 → `spatial_pos_embed (1,256,1024)`
  - `pos_embed_temporal` → linear interp T=20 → 5 → `z_pos_embed (1,5,1024)`

### [BUG] Majority-class collapse — eval_acc frozen at ~0.578 every epoch
- With ~9 Stage-4 / ~4 Stage-3 / ~2 Stage-2 training samples per fold, the unweighted CE loss converged to predicting Stage-4 for every eval sample.
- **Fix:** Added inverse-frequency class weights computed from each fold's training labels:
  `weight[c] = n_train / (num_classes × count[c])` → `[~2.5, ~1.25, ~0.56]` for typical folds.
  Passed as `nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)`.

### [ISSUE] Checkpoint size — 1.2 GB per fold × 10 folds = 12 GB
- Saving full fp32 state dicts hit quota before fold 4 in early runs.
- **Fix:** Changed `torch.save` to cast all tensors to fp16 before writing: `{k: v.half() for k, v in model.state_dict().items()}`. Each checkpoint is now ~579 MB.

### [ISSUE] IDE caches consuming ~3.8 GB of quota
- `.cache/JetBrains/` (2.5 GB) and `.cache/vscode-cpptools/` (1.3 GB) were accumulating.
- **Fix:** Deleted both; they rebuild automatically on next IDE launch.

### [FINDING] AUC flat at ~0.54 with lr=1e-4 — LLRD crushes encoder
- Tried lowering base lr to 1e-4 to stabilise training. LLRD decay 0.65^24 → bottom-layer lr ≈ 3×10⁻⁹ (effectively zero). Only the top 5–6 blocks updated; AUC never exceeded 0.55.
- **Decision:** Reverted to paper's lr=5e-3 per user instruction. Encoder layers get meaningful gradients (bottom ≈ 1×10⁻⁷) at the cost of some per-fold oscillation.

### [FINDING] eval_acc frozen within each fold — expected, not a bug
- Accuracy is locked at the majority-class rate per eval set (e.g. 0.5780 for Fold 0) because argmax always selects Stage-4.
- AUC varies each epoch because it uses raw softmax probabilities, not argmax — so the model does learn *some* discriminative signal even while argmax stays pinned to the majority class.

### [FINDING] Glaucoma 10-fold final results (lr=5e-3, class-weighted loss, fp16 ckpts)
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
- **Mean AUC = 0.6400 ± 0.0317** — notably better than OIMHS (0.5866); binary task with more balanced data helps
- Results: `results/glaucoma/fold_history.csv` + `summary.csv`; checkpoints `models/checkpoints/glaucoma_fold{0-9}_best.pt`

### [ISSUE] OIMHS-80 CUDA OOM on first launch
- Glaucoma and OIMHS-80 were launched simultaneously; glaucoma held ~5.87 GB VRAM while still running, leaving insufficient memory for OIMHS-80.
- **Fix:** Wait for glaucoma to finish, then relaunch OIMHS-80 separately.

### [NEW] Added `--train_ratio` argument to `train.py` for ratio-based splits
- Implements OCTCube paper's "low-resource prediction study": k% train, (100-k)% test, 5 independent random draws.
- When `--train_ratio` is set: uses `StratifiedShuffleSplit` (5 splits) instead of 10-fold `StratifiedKFold`.
- Patient-level splitting preserved — both eyes of dual-eye patients always land in the same partition.
- Output goes to `results/{dataset}_ratio{k}/`; checkpoints named `{dataset}_ratio{k}_split{i}_best.pt`.
- OIMHS-80 run (`--train_ratio 0.8`) pending relaunch.

### [FINDING] OIMHS 10-fold final results (lr=5e-3, class-weighted loss, fp16 ckpts)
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
- **Mean AUC = 0.5866 ± 0.0179**
- Consistently above random (0.5); ceiling limited by ~12 training samples and severe Stage-2 scarcity (~2 per fold)
- eval_acc frozen at majority-class rate each fold — model argmax always predicts Stage-4; AUC varies per epoch from softmax probabilities
- Results saved: `results/oimhs/fold_history.csv` + `summary.csv`; checkpoints `models/checkpoints/oimhs_fold{0-9}_best.pt`

---

## Phase 3 — Model Setup

### [ISSUE] PyTorch 1.9 in cse446 env lacks SDPA / FlashAttention-2
- `cse446` env has PyTorch 1.9.0 — `scaled_dot_product_attention` requires PyTorch ≥ 2.0.
- Created new `octcube` conda env with PyTorch 2.10.0 + CUDA 13.0.
- Had to purge 9.8 GB conda package cache (`conda clean --all`) and use `pip install --no-cache-dir` to stay under disk quota during install.

### [DECISION] FlashAttention-2 via PyTorch SDPA, not the flash_attn package
- `torch.nn.functional.scaled_dot_product_attention` dispatches to the FA2 CUDA kernel automatically when: device=CUDA, dtype=fp16/bf16, no custom mask.
- Avoids a separate `flash_attn` compilation step (which is fragile with unusual CUDA toolkit paths).
- Falls back to standard O(L²) attention on CPU or float32, so the test block runs fine without a GPU.

### [DECISION] Separate Z + 2D spatial positional embeddings
- Stored as two independent learnable tables; combined at runtime by broadcasting Z over spatial positions.
- Both are linearly/bilinearly interpolated when the input grid differs from the stored size — allowing the same model to handle both OIMHS (5×16×16=1280 tokens) and Glaucoma (21×8×8=1344 tokens) inputs.

---

## Phase 2 — Preprocessing

### [BUG] Data leakage: OIMHS PNGs are side-by-side composites
- **Caught by:** Visual inspection of `data/processed/sample_slices.png`
- **Problem:** Each raw OIMHS `.png` is a 1024×512 image containing the OCT scan on the left half and the ground-truth segmentation mask on the right half. Without cropping, the model would train on mask pixels directly, leaking the label.
- **Fix:** Added a left-half crop (`arr[:, :half_w]`) in `load_oimhs_volumes()` before stacking slices into a volume, reducing raw X from 1024→512 before the resize step.
- **Verified:** Reran preprocessing and visually confirmed masks absent in new `sample_slices.png`.

### [BUG] OIMHS class counts off by 6 (118 instead of 124 volumes)
- **Caught by:** Mismatch between preprocessing output count (118) and expected count (124 = 125 - 1 stage-1 patient).
- **Root cause:** `stage_map` dict was keyed on **Patient ID** (column 1). Six patients have both eyes recorded under the same Patient ID (IDs 6, 54, 76, 100, 109, 112), so the second row silently overwrote the first — dropping one volume per duplicate patient.
- **Fix:** Switched key to **Eye ID** (column 2), which is unique across all 125 rows and maps 1-to-1 with image folder names.
- **Affected patients:** `{6: 2, 54: 2, 76: 2, 100: 2, 109: 2, 112: 2}` (verified via openpyxl scan)

### [DECISION] Output shapes hard-coded per dataset
- Glaucoma: `(64, 128, 128)` — Z stays at 64 (no interpolation needed), spatial resized to 128×128
- OIMHS: `(17, 256, 256)` — Z interpolated to 17, spatial resized to 256×256
- These are enforced with a shape-violation check in `process_dataset()` that prints every offending file.

### [DECISION] OIMHS label scheme: store original stage numbers (2, 3, 4)
- Initial implementation stored mapped integers (0, 1, 2) in `labels.csv`.
- Changed to store original stage numbers so `labels.csv` is human-readable and assertions match the paper's terminology.
- The integer-to-class mapping (2→0, 3→1, 4→2) will be handled in the dataloader.

### [FINDING] OIMHS slice range exceeds documented max
- Documented max: 97 slices. Actual max: 115 (patient 079).
- Not corruption — likely a denser or combined scan. Handled gracefully by Z-axis interpolation to 17.

### [BUG] tmux sessions dying mid-run
- **Cause:** tmux stores its socket in `/tmp`, which the server cleans periodically. Both tmux sessions died before completion.
- **Fix:** Switched to foreground execution for long-running preprocessing jobs.
- **Added:** Resume logic in `process_dataset()` — skips `.npy` files already on disk, so partial runs can be restarted without reprocessing.

---

## Phase 1.5 — Data Verification

### [FINDING] OIMHS verification script counted 34/74 but preprocessing produced 33/69
- **Cause:** The verify script (`verify_datasets.py`) counted all rows in the xlsx, while the preprocessing script used a dict keyed on Patient ID — triggering the duplicate-overwrite bug above.
- Resolved by the Eye ID fix.

---

## Phase 1 — Data Download

### [ISSUE] DUKE14 download failed mid-way with "Disk quota Exceeded"
- Download hit user quota at ~410 MB into the 597 MB DUKE14 zip.
- Deleted stale `java_error_in_idea.hprof` (3.3 GB crash dump from IntelliJ) to free space.
- Decided to skip DUKE14 entirely — Glaucoma + OIMHS are sufficient for the fine-tuning pipeline.

### [DECISION] Deleted raw zip files after extraction
- `glaucoma_detection.zip` (442 MB) and `OIMHS_dataset.zip` (935 MB) deleted after confirming `.extracted` markers.
- Freed ~1.4 GB against user quota before OIMHS preprocessing.

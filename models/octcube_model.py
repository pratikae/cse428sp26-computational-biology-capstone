"""
OCTCube fine-tuning architecture.

Components:
  - CubeEmbed      : 3D patch embedding via Conv3d, cube_size=(3,16,16)
  - FlashAttention : Multi-head attention via torch SDPA (FlashAttention-2
                     backend activates automatically on CUDA fp16/bf16)
  - ViT-Large body : 24 layers, 16 heads, 1024-dim embedding
  - Positional emb : separate Z-axis + 2D spatial embeddings, summed per token
  - MLPHead        : global avg-pool -> LayerNorm -> Dropout(0.5) -> Linear

Weight loading:
  load_pretrained_weights() inflates 2D PatchEmbed conv weights to 3D,
  skips MAE decoder keys, and bilinearly interpolates the pre-trained 2D
  positional embeddings into model.spatial_pos_embed (z_pos_embed stays
  randomly initialized as there is no pre-trained Z-axis equivalent).
"""

import math
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# CubeEmbed — 3D patch projection
# ---------------------------------------------------------------------------

class CubeEmbed(nn.Module):
    """Project a (B, C, Z, H, W) volume into a sequence of patch tokens."""

    def __init__(
        self,
        cube_size: tuple[int, int, int] = (3, 16, 16),
        in_chans: int = 1,
        embed_dim: int = 1024,
    ):
        super().__init__()
        self.cube_size = cube_size
        # Conv3d with kernel == stride gives non-overlapping cubes
        self.proj = nn.Conv3d(
            in_chans, embed_dim,
            kernel_size=cube_size,
            stride=cube_size,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        # x : (B, C, Z, H, W)
        x = self.proj(x)                         # (B, D, nz, nh, nw)
        B, D, nz, nh, nw = x.shape
        x = x.flatten(2).transpose(1, 2)         # (B, nz*nh*nw, D)
        x = self.norm(x)
        return x, (nz, nh, nw)


# ---------------------------------------------------------------------------
# Attention with FlashAttention-2 backend
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    """
    Multi-head self-attention using torch.nn.functional.scaled_dot_product_attention.

    PyTorch dispatches to the FlashAttention-2 CUDA kernel automatically when:
      - input is on CUDA
      - dtype is float16 or bfloat16
      - no custom attention mask is provided
    Falls back to standard (O(L^2)) attention on CPU or float32 (e.g. for testing).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        # Project to Q, K, V and split heads
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)   # each (B, heads, N, head_dim)

        # SDPA: uses FA2 on CUDA fp16/bf16, standard attn otherwise
        x = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1  = nn.Linear(in_features, hidden_features)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.fc2  = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = Attention(dim, num_heads, qkv_bias=qkv_bias, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = MLP(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Prediction head
# ---------------------------------------------------------------------------

class MLPHead(nn.Module):
    """Global average pool -> LayerNorm -> Dropout -> Linear."""

    def __init__(self, embed_dim: int = 1024, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.norm    = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, N, D)
        x = x.mean(dim=1)   # global average pool over all tokens -> (B, D)
        x = self.norm(x)
        x = self.dropout(x)
        return self.fc(x)   # (B, num_classes)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class OCTCubeFineTuner(nn.Module):
    """
    ViT-Large encoder with 3D CubeEmbed + FlashAttention-2 + MLP prediction head.

    Positional embedding scheme (per paper):
      - z_pos_embed     : learnable (1, max_z_tokens, D) — one entry per Z-slice token
      - spatial_pos_embed: learnable (1, max_sp_tokens, D) — one entry per (h,w) token
      Token position (z, h, w) receives: z_pos_embed[z] + spatial_pos_embed[h*nw + w]
      Both are bilinearly/linearly interpolated when the runtime grid differs from stored size.

    Args:
        num_classes   : output classes (2 for Glaucoma, 3 for OIMHS)
        in_chans      : input channels (1 for grayscale OCT)
        cube_size     : (Z, H, W) of each 3D patch
        embed_dim     : token dimension (1024 for ViT-Large)
        depth         : number of transformer blocks (24 for ViT-Large)
        num_heads     : attention heads (16 for ViT-Large)
        mlp_ratio     : MLP hidden / embed ratio
        drop_rate     : dropout in blocks and projection
        head_dropout  : dropout in the prediction head
        max_z_tokens  : stored size of z_pos_embed (interpolated at runtime if needed)
        max_sp_tokens : stored size of spatial_pos_embed, must be a perfect square
    """

    def __init__(
        self,
        num_classes: int   = 2,
        in_chans: int      = 1,
        cube_size: tuple   = (3, 16, 16),
        embed_dim: int     = 1024,
        depth: int         = 24,
        num_heads: int     = 16,
        mlp_ratio: float   = 4.0,
        drop_rate: float   = 0.0,
        head_dropout: float = 0.5,
        max_z_tokens: int  = 32,
        max_sp_tokens: int = 256,   # 16×16 grid
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.cube_size = cube_size

        # 3D patch embedding
        self.cube_embed = CubeEmbed(cube_size, in_chans, embed_dim)

        # Separate positional embeddings (Z-axis and 2D spatial)
        self.z_pos_embed       = nn.Parameter(torch.zeros(1, max_z_tokens, embed_dim))
        self.spatial_pos_embed = nn.Parameter(torch.zeros(1, max_sp_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Transformer encoder
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, drop=drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Prediction head
        self.head = MLPHead(embed_dim, num_classes, dropout=head_dropout)

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.z_pos_embed,       std=0.02)
        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv3d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def _get_pos_embed(self, nz: int, nh: int, nw: int) -> torch.Tensor:
        """
        Build combined positional embedding for a (nz, nh, nw) token grid.
        Interpolates stored tables to match runtime grid dimensions.
        Returns: (1, nz*nh*nw, embed_dim)
        """
        n_sp = nh * nw

        # --- spatial embedding (2D bilinear interpolation) ---
        stored_sp = self.spatial_pos_embed.shape[1]
        if n_sp != stored_sp:
            sqrt_s = int(math.isqrt(stored_sp))
            sp = self.spatial_pos_embed.reshape(1, sqrt_s, sqrt_s, self.embed_dim)
            sp = sp.permute(0, 3, 1, 2)                         # (1, D, H, W)
            sp = F.interpolate(sp, size=(nh, nw), mode="bilinear", align_corners=False)
            sp = sp.permute(0, 2, 3, 1).reshape(1, n_sp, self.embed_dim)
        else:
            sp = self.spatial_pos_embed                          # (1, n_sp, D)

        # --- Z embedding (1D linear interpolation) ---
        stored_z = self.z_pos_embed.shape[1]
        if nz != stored_z:
            ze = self.z_pos_embed.transpose(1, 2)               # (1, D, stored_z)
            ze = F.interpolate(ze, size=nz, mode="linear", align_corners=False)
            ze = ze.transpose(1, 2)                             # (1, nz, D)
        else:
            ze = self.z_pos_embed                               # (1, nz, D)

        # Broadcast-add: (1, nz, 1, D) + (1, 1, n_sp, D) -> (1, nz, n_sp, D)
        pos = ze.unsqueeze(2) + sp.unsqueeze(1)
        return pos.reshape(1, nz * n_sp, self.embed_dim)

    # ------------------------------------------------------------------
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a raw volume, return (B, N_tokens, embed_dim)."""
        x, (nz, nh, nw) = self.cube_embed(x)       # (B, N, D)
        x = x + self._get_pos_embed(nz, nh, nw)
        x = self.pos_drop(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, C, Z, H, W)  — single-channel 3D OCT volume
        Returns:
            logits : (B, num_classes)
        """
        x = self.forward_features(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Pre-trained weight loading
# ---------------------------------------------------------------------------

def load_pretrained_weights(
    model: OCTCubeFineTuner,
    checkpoint_path: str | Path,
    strict: bool = False,
) -> dict:
    """
    Load OCTCube pre-trained MAE encoder weights into the fine-tuning model.

    Handles:
      1. 2D PatchEmbed -> 3D CubeEmbed weight inflation:
         The pre-trained Conv2d kernel (D, C, ph, pw) is expanded to Conv3d
         (D, C, pz, ph, pw) by repeating along the Z dimension, scaled by 1/pz
         so the summed activation magnitude is preserved.

      2. 2D positional embedding interpolation into spatial_pos_embed:
         The pre-trained 'pos_embed' is a flat (1, N+1, D) or (1, N, D) table
         from 2D ViT pre-training. A CLS token is detected if N+1 is a perfect
         square (while N itself is not) and stripped. The remaining N tokens are
         reshaped to (src_h, src_w) = (sqrt(N), sqrt(N)) and bilinearly
         interpolated to match model.spatial_pos_embed whose size encodes the
         dataset's actual spatial patch grid (8×8=64 for Glaucoma, 16×16=256
         for OIMHS). Loaded via .data.copy_() to preserve parameter dtype.
         z_pos_embed stays at random init (no pre-trained Z-axis equivalent).

      3. MAE decoder weights skipped:
         Any key starting with 'decoder' or 'mask_token' is ignored.

    Returns a dict with keys 'loaded', 'skipped', 'missing', 'unexpected',
    and 'pos_embed_loaded' (bool).
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Some checkpoints nest weights under 'model' or 'state_dict'
    if "model" in checkpoint:
        state = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    else:
        state = checkpoint

    model_state = model.state_dict()
    to_load: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    loaded_pos_embed = False

    # --- 2D positional embedding → spatial_pos_embed (bilinear interp) ---
    if "pos_embed" in state:
        pe = state["pos_embed"].float()   # (1, N or N+1, D)
        n_total, D_pe = pe.shape[1], pe.shape[2]
        D_model = model.embed_dim

        if D_pe != D_model:
            warnings.warn(
                f"pos_embed embed_dim mismatch: checkpoint={D_pe} vs model={D_model} — skipping"
            )
            skipped.append("pos_embed")
        else:
            # CLS token detection: N+1 is perfect square but N is not
            sqrt_n1 = int(math.isqrt(n_total - 1))
            sqrt_n  = int(math.isqrt(n_total))
            has_cls = (sqrt_n1 ** 2 == n_total - 1) and (sqrt_n ** 2 != n_total)

            if has_cls:
                pe = pe[:, 1:, :]          # strip CLS → (1, N, D)
                n_patches = n_total - 1
            elif sqrt_n ** 2 == n_total:
                n_patches = n_total
            else:
                warnings.warn(
                    f"pos_embed N={n_total} is neither a perfect square nor "
                    f"perfect-square+1 — skipping"
                )
                skipped.append("pos_embed")
                pe = None
                n_patches = 0

            if pe is not None:
                src_h = src_w = int(math.isqrt(n_patches))
                # Target size is encoded in the model's spatial_pos_embed shape
                target_sp = model_state["spatial_pos_embed"].shape[1]   # nh * nw
                dst_h = dst_w = int(math.isqrt(target_sp))

                # Bilinear interpolation from pre-trained grid to dataset grid
                pe_2d = pe.reshape(1, src_h, src_w, D_model).permute(0, 3, 1, 2)
                if src_h != dst_h or src_w != dst_w:
                    pe_2d = F.interpolate(
                        pe_2d, size=(dst_h, dst_w),
                        mode="bilinear", align_corners=False,
                    )
                pe_interp = pe_2d.permute(0, 2, 3, 1).reshape(1, target_sp, D_model)

                model.spatial_pos_embed.data.copy_(
                    pe_interp.to(model.spatial_pos_embed.dtype)
                )
                loaded_pos_embed = True
                print(
                    f"  pos_embed : (1,{n_total},{D_pe})"
                    f"{'[CLS stripped] ' if has_cls else ' '}"
                    f"→ interp {src_h}×{src_w} → {dst_h}×{dst_w}"
                    f" → spatial_pos_embed (1,{target_sp},{D_model})"
                )
    else:
        # OCTCube native checkpoint uses pos_embed_spatial / pos_embed_temporal
        if "pos_embed_spatial" in state:
            pe = state["pos_embed_spatial"].float()   # (1, N, D)  e.g. (1, 1024, 1024)
            n_total, D_pe = pe.shape[1], pe.shape[2]
            D_model = model.embed_dim
            if D_pe != D_model:
                warnings.warn(
                    f"pos_embed_spatial embed_dim mismatch: checkpoint={D_pe} vs model={D_model} — skipping"
                )
                skipped.append("pos_embed_spatial")
            else:
                src_h = src_w = int(math.isqrt(n_total))
                target_sp = model_state["spatial_pos_embed"].shape[1]
                dst_h = dst_w = int(math.isqrt(target_sp))
                pe_2d = pe.reshape(1, src_h, src_w, D_model).permute(0, 3, 1, 2)
                if src_h != dst_h or src_w != dst_w:
                    pe_2d = F.interpolate(
                        pe_2d, size=(dst_h, dst_w),
                        mode="bilinear", align_corners=False,
                    )
                pe_interp = pe_2d.permute(0, 2, 3, 1).reshape(1, target_sp, D_model)
                model.spatial_pos_embed.data.copy_(
                    pe_interp.to(model.spatial_pos_embed.dtype)
                )
                loaded_pos_embed = True
                print(
                    f"  pos_embed_spatial: (1,{n_total},{D_pe})"
                    f" → interp {src_h}×{src_w}→{dst_h}×{dst_w}"
                    f" → spatial_pos_embed (1,{target_sp},{D_model})"
                )
        else:
            skipped.append("pos_embed (not in checkpoint)")

    # --- Temporal positional embedding → z_pos_embed ---
    temporal_key = next(
        (k for k in ("pos_embed_temporal",) if k in state), None
    )
    if temporal_key:
        zt = state[temporal_key].float()   # (1, T_src, D)
        T_src, D_zt = zt.shape[1], zt.shape[2]
        T_dst = model_state["z_pos_embed"].shape[1]
        if D_zt != model.embed_dim:
            warnings.warn(f"pos_embed_temporal dim mismatch: {D_zt} vs {model.embed_dim} — skipping")
            skipped.append(temporal_key)
        else:
            if T_src != T_dst:
                zt = F.interpolate(
                    zt.permute(0, 2, 1),   # (1, D, T_src)
                    size=T_dst, mode="linear", align_corners=False,
                ).permute(0, 2, 1)         # (1, T_dst, D)
            model.z_pos_embed.data.copy_(zt.to(model.z_pos_embed.dtype))
            print(
                f"  pos_embed_temporal: (1,{T_src},{D_zt})"
                f" → interp T={T_src}→{T_dst}"
                f" → z_pos_embed (1,{T_dst},{model.embed_dim})"
            )

    # --- All other encoder keys ---
    for k, v in state.items():
        if any(k.startswith(p) for p in ("decoder", "mask_token")):
            skipped.append(k)
            continue

        if "pos_embed" in k:
            continue   # handled above

        # Remap pre-trained patch_embed.proj -> cube_embed.proj
        remap = k.replace("patch_embed.proj", "cube_embed.proj")

        if remap not in model_state:
            skipped.append(k)
            continue

        src, dst = v, model_state[remap]

        # Inflate 2D conv weights to 3D
        if src.ndim == 4 and dst.ndim == 5:
            # src: (out, in, kH, kW) -> dst: (out, in, kZ, kH, kW)
            pz = dst.shape[2]
            src = src.unsqueeze(2).repeat(1, 1, pz, 1, 1) / pz
            if src.shape != dst.shape:
                warnings.warn(
                    f"Shape mismatch after inflation for '{k}': "
                    f"{src.shape} vs {dst.shape} — skipping."
                )
                skipped.append(k)
                continue

        if src.shape != dst.shape:
            warnings.warn(f"Shape mismatch for '{k}': {src.shape} vs {dst.shape} — skipping.")
            skipped.append(k)
            continue

        to_load[remap] = src

    missing = [
        k for k in model_state
        if k not in to_load and "pos_embed" not in k
    ]
    unexpected = [k for k in to_load if k not in model_state]

    model.load_state_dict(to_load, strict=False)

    print(
        f"  Loaded   : {len(to_load)} tensors"
        f" + {'spatial_pos_embed (interpolated)' if loaded_pos_embed else 'NO pos_embed'}"
    )
    print(f"  Skipped  : {len(skipped)} (decoder / shape mismatch / absent)")
    print(f"  Missing  : {len(missing)} (random init: z_pos_embed + head)")
    print(f"  Unexpected: {len(unexpected)}")

    return {
        "loaded": list(to_load.keys()),
        "skipped": skipped,
        "missing": missing,
        "unexpected": unexpected,
        "pos_embed_loaded": loaded_pos_embed,
    }


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def build_octcube_glaucoma() -> OCTCubeFineTuner:
    """
    ViT-Large for binary glaucoma classification (Normal vs POAG).

    Input shape: (B, 1, 64, 128, 128), cube_size=(3,16,16)
    Token grid : Z=21, H=8, W=8 → 1344 tokens per volume
    spatial_pos_embed stored at 8×8=64 (matches dataset spatial grid exactly,
    avoiding runtime interpolation after pre-trained weights are loaded).
    """
    return OCTCubeFineTuner(num_classes=2, max_z_tokens=21, max_sp_tokens=64)


def build_octcube_oimhs() -> OCTCubeFineTuner:
    """
    ViT-Large for 3-class macular hole staging (Stage 2→0 / 3→1 / 4→2).

    Input shape: (B, 1, 17, 256, 256), cube_size=(3,16,16)
    Token grid : Z=5, H=16, W=16 → 1280 tokens per volume
    spatial_pos_embed stored at 16×16=256 (matches dataset spatial grid exactly).
    """
    return OCTCubeFineTuner(num_classes=3, max_z_tokens=5, max_sp_tokens=256)


def build_octcube_duke14() -> OCTCubeFineTuner:
    """
    ViT-Large for 3-class retinal disease classification (AMD / DME / Normal).

    Input shape: (B, 1, 33, 128, 128), cube_size=(3,16,16)
    Token grid : Z=11, H=8, W=8 → 704 tokens per volume
    spatial_pos_embed stored at 8×8=64 (matches dataset spatial grid exactly).
    """
    return OCTCubeFineTuner(num_classes=3, max_z_tokens=11, max_sp_tokens=64)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    print("=" * 60)
    print("OCTCube Model Self-Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Device : {device}  |  dtype : {dtype}")

    # --- OIMHS input: (B=1, C=1, Z=17, H=256, W=256) ---
    print("\n[1] OIMHS — input (1, 1, 17, 256, 256), num_classes=3")
    model_oimhs = build_octcube_oimhs().to(device).to(dtype)
    x_oimhs = torch.randn(1, 1, 17, 256, 256, device=device, dtype=dtype)

    t0 = time.time()
    with torch.no_grad():
        out = model_oimhs(x_oimhs)
    print(f"  Output shape  : {out.shape}   (expected: torch.Size([1, 3]))")
    assert out.shape == (1, 3), f"FAIL: got {out.shape}"
    print(f"  Forward time  : {(time.time()-t0)*1000:.1f} ms")

    # Token count breakdown
    cz, ch, cw = model_oimhs.cube_size
    nz = x_oimhs.shape[2] // cz
    nh = x_oimhs.shape[3] // ch
    nw = x_oimhs.shape[4] // cw
    print(f"  Tokens        : {nz}(Z) × {nh}(H) × {nw}(W) = {nz*nh*nw} total")
    print(f"  PASS ✓")

    # --- Glaucoma input: (B=1, C=1, Z=64, H=128, W=128) ---
    print("\n[2] Glaucoma — input (1, 1, 64, 128, 128), num_classes=2")
    model_glau = build_octcube_glaucoma().to(device).to(dtype)
    x_glau = torch.randn(1, 1, 64, 128, 128, device=device, dtype=dtype)

    t0 = time.time()
    with torch.no_grad():
        out = model_glau(x_glau)
    print(f"  Output shape  : {out.shape}   (expected: torch.Size([1, 2]))")
    assert out.shape == (1, 2), f"FAIL: got {out.shape}"
    print(f"  Forward time  : {(time.time()-t0)*1000:.1f} ms")

    nz = x_glau.shape[2] // cz
    nh = x_glau.shape[3] // ch
    nw = x_glau.shape[4] // cw
    print(f"  Tokens        : {nz}(Z) × {nh}(H) × {nw}(W) = {nz*nh*nw} total")
    print(f"  PASS ✓")

    if device.type == "cuda":
        mem = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"\nPeak GPU memory: {mem:.2f} GB")

    print("\n" + "=" * 60)
    print("All self-tests passed.")
    print("=" * 60)

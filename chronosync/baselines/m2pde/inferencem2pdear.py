# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""
Data-space inference for M2PDE-AR: block-autoregressive extension of M2PDE
(Zhang et al., ICML 2025), trained by ``train_M2PDE_AR.py``.

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from compositionalDiff.models.unetAttn_gated_bidirectionalSimple import UNetDenoiser


# ---------------------------------------------------------------------------
# Time embedding (identical maths to the monolithic inference module)
# ---------------------------------------------------------------------------

def _build_time_embeddings(t_idx: Tensor, emb_dim: int = 128) -> Tensor:
    device = t_idx.device
    half_dim = emb_dim // 2
    scale = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
    freqs = torch.exp(torch.arange(half_dim, device=device) * -scale)
    emb = t_idx[:, None].float() * freqs[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)


def _canonical_field(field: str) -> str:
    f = str(field).strip().upper()
    if f not in {"U", "V"}:
        raise ValueError(f"field must be 'U' or 'V', got {field!r}")
    return f


def _broadcast_initial(initial_raw: Tensor, W: int) -> Tensor:
    """Coerce a global-IC frame to [B,1,W,X] (broadcast over the block)."""
    x = initial_raw
    if x.ndim == 4:              # [B,1,1,X] or already [B,1,W,X]
        if x.shape[2] == 1:
            return x.expand(-1, -1, W, -1).contiguous()
        if x.shape[2] == W:
            return x
        raise ValueError(f"initial_raw has T={x.shape[2]}, expected 1 or {W}")
    if x.ndim == 3:               # [B,1,X]
        return x.unsqueeze(2).expand(-1, -1, W, -1).contiguous()
    raise ValueError(f"initial_raw must be [B,1,X] or [B,1,1|W,X]; got {tuple(x.shape)}")


def num_blocks_for_length(L_total: int, W: int) -> int:
    """Smallest number of non-overlapping W-blocks whose total length >= L_total.

    Block-based models can only ever produce a multiple of W frames; this is
    the ceil-division that determines how many blocks to generate before
    truncating the result down to the desired L_total (see
    ``truncate_to_length``).
    """
    L_total, W = int(L_total), int(W)
    if L_total <= 0 or W <= 0:
        raise ValueError(f"L_total and W must be positive; got L_total={L_total}, W={W}")
    return -(-L_total // W)  # ceil division, exact for positive ints


def truncate_to_length(x: Tensor, L_total: int) -> Tensor:
    """Slice a [B,C,T,X] trajectory down to its first L_total frames."""
    if x.shape[2] < int(L_total):
        raise ValueError(f"Generated length {x.shape[2]} < requested L_total={L_total}")
    return x[:, :, : int(L_total), :]


def _pad_repeat_last_frame(x: Tensor, target_T: int) -> Tensor:
    """Pad a [B,1,T,X] trajectory along dim=2 to target_T by repeating the
    last available frame. No-op if x already has >= target_T frames.

    Mirrors the conditioning-window padding convention used elsewhere in
    this project (e.g. ``_slice_window_from_full``) for fields that don't
    naturally extend as far as the sampler internally needs.
    """
    T = x.shape[2]
    target_T = int(target_T)
    if T >= target_T:
        return x
    pad = x[:, :, -1:, :].expand(-1, -1, target_T - T, -1)
    return torch.cat([x, pad], dim=2)


# ---------------------------------------------------------------------------
# Bundle + loader
# ---------------------------------------------------------------------------

@dataclass
class M2PDEARBundle:
    """All components needed for one M2PDE-AR block-conditional model."""
    unet: nn.Module
    alphas_cumprod: Tensor   # [S]
    mu_c: Tensor             # [1,3,1,1]: [prev_target, prescribed_future, initial]
    sd_c: Tensor             # [1,3,1,1]
    mu_o: Tensor             # [1,1,1,1]
    sd_o: Tensor             # [1,1,1,1]
    target_field: str
    prescribed_field: str
    block_frames: int
    block_stride: int
    emb_dim: int = 128


def load_m2pde_ar_dataspace(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
) -> M2PDEARBundle:
    """Load a checkpoint produced by ``train_M2PDE_AR.py``."""
    device = torch.device(device)
    print(f"\n[M2PDE-AR Loading] Checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError("Expected a Lightning checkpoint dict.")
    sd = ckpt.get("state_dict")
    if sd is None:
        raise KeyError("Checkpoint missing 'state_dict'.")

    if ckpt.get("model_type") != "m2pde_block_autoregressive":
        raise ValueError(
            f"Expected model_type='m2pde_block_autoregressive', got "
            f"{ckpt.get('model_type')!r}. Use the monolithic M2PDE loader instead."
        )

    target_field = _canonical_field(ckpt["target_field"])
    prescribed_field = _canonical_field(ckpt["prescribed_field"])
    block_frames = int(ckpt["block_frames"])
    block_stride = int(ckpt["block_stride"])

    if "unet_arch_hparams" not in ckpt:
        raise KeyError("Checkpoint missing 'unet_arch_hparams'.")
    arch = ckpt["unet_arch_hparams"]
    required = ("c_in", "c_out", "c_base", "blocks_per_stage", "stage_mult",
                "patch_size", "dropout_low", "dropout", "heads", "dim_head",
                "temporal_attn_stages", "temporal_max_tokens",
                "transolver_stages", "transolver_k", "transolver_slice_dim")
    missing_arch = [k for k in required if k not in arch]
    if missing_arch:
        raise KeyError(f"unet_arch_hparams missing keys: {missing_arch}")

    bps_raw = arch["blocks_per_stage"]
    blocks_per_stage = (
        tuple(int(b) for b in bps_raw) if isinstance(bps_raw, (tuple, list)) else int(bps_raw)
    )
    tk_raw = arch["transolver_k"]
    transolver_k = tuple(int(k) for k in tk_raw) if isinstance(tk_raw, (tuple, list)) else int(tk_raw)

    print(f"  Conditional model: {target_field}|{prescribed_field}")
    print(f"  Block frames W={block_frames}, stride={block_stride}")
    print(f"  UNet: c_in={arch['c_in']}, c_out={arch['c_out']}, c_base={arch['c_base']}, "
          f"blocks_per_stage={blocks_per_stage}")

    unet = UNetDenoiser(
        c_in=int(arch["c_in"]),
        c_out=int(arch["c_out"]),
        c_base=int(arch["c_base"]),
        dropout=float(arch["dropout"]),
        attn_resolutions=(2, 4, 8, 16),
        heads=int(arch["heads"]),
        dim_head=int(arch["dim_head"]),
        blocks_per_stage=blocks_per_stage,
        stage_mult=tuple(int(m) for m in arch["stage_mult"]),
        patch_size=int(arch["patch_size"]),
        dropout_low=(None if arch["dropout_low"] is None else float(arch["dropout_low"])),
        use_temporal_attn=True,
        temporal_attn_stages=tuple(arch["temporal_attn_stages"]),
        temporal_max_tokens=int(arch["temporal_max_tokens"]),
        use_channel_attn=False,
        transolver_stages=tuple(arch["transolver_stages"]),
        transolver_k=transolver_k,
        transolver_slice_dim=int(arch["transolver_slice_dim"]),
    )

    unet_sd = {k.replace("unet.", "", 1): v for k, v in sd.items() if k.startswith("unet.")}
    missing, unexpected = unet.load_state_dict(unet_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"UNet state_dict mismatch: missing={len(missing)}, "
            f"unexpected={len(unexpected)}. Missing (first 5): {missing[:5]}. "
            f"Unexpected (first 5): {unexpected[:5]}."
        )
    print("[M2PDE-AR Loading] UNet: all weights loaded successfully")

    # NOTE: EMA is saved as a positional LIST (`[v.cpu() for v in self.ema.shadow]`),
    # not a name-keyed dict -- apply it the same way as this project's other
    # AR-baseline loaders, not via named_parameters() lookup.
    if "ema_state_dict" in ckpt:
        ema_shadow = ckpt["ema_state_dict"]
        i, applied = 0, 0
        for p in unet.parameters():
            if p.requires_grad:
                if i < len(ema_shadow):
                    p.data.copy_(ema_shadow[i])
                    applied += 1
                    i += 1
                else:
                    print(f"  [Warning] EMA shadow list too short at param {i}")
                    break
        print(f"[M2PDE-AR Loading] Applied {applied} EMA weights")
    else:
        print("[M2PDE-AR Loading] No EMA weights found")

    unet = unet.to(device).eval()
    for p in unet.parameters():
        p.requires_grad_(False)

    alphas_key = "ddpm.alphas_cumprod"
    if alphas_key not in sd:
        raise KeyError(f"'{alphas_key}' not found in checkpoint state_dict")
    alphas_cumprod = sd[alphas_key].to(device)

    for k in ("mu_c", "sd_c", "mu_o", "sd_o"):
        if k not in ckpt:
            raise RuntimeError(f"Checkpoint missing '{k}'")
    mu_c = ckpt["mu_c"].to(device)
    sd_c = ckpt["sd_c"].to(device)
    mu_o = ckpt["mu_o"].to(device)
    sd_o = ckpt["sd_o"].to(device)
    if mu_c.shape[1] != 3:
        raise ValueError(f"mu_c must have 3 channels [prev,prescribed,initial]; got {tuple(mu_c.shape)}")

    emb_dim = int((ckpt.get("hyper_parameters", {}) or {}).get("diff_emb_dim", 128))
    print(f"[M2PDE-AR Loading] S={alphas_cumprod.shape[0]}, emb_dim={emb_dim}")
    print("[M2PDE-AR Loading] Complete!\n")

    return M2PDEARBundle(
        unet=unet, alphas_cumprod=alphas_cumprod,
        mu_c=mu_c, sd_c=sd_c, mu_o=mu_o, sd_o=sd_o,
        target_field=target_field, prescribed_field=prescribed_field,
        block_frames=block_frames, block_stride=block_stride, emb_dim=emb_dim,
    )


# ---------------------------------------------------------------------------
# Shared DDIM schedule + single-step primitive
# ---------------------------------------------------------------------------

def _ddim_time_sequence(alphas_bar: Tensor, num_steps: int) -> Tensor:
    S = int(alphas_bar.shape[0])
    if num_steps < 2:
        raise ValueError("num_steps must be >= 2")
    t_seq = torch.linspace(S - 1, 0, num_steps, device=alphas_bar.device)
    t_seq = torch.round(t_seq).long()
    t_seq = torch.unique_consecutive(t_seq)
    if t_seq.numel() < 2:
        raise RuntimeError("timestep schedule collapsed")
    return t_seq


def _ddim_step(
    unet: nn.Module,
    x: Tensor,
    cond_norm: Tensor,
    t_emb: Tensor,
    *,
    alpha_t: Tensor,
    alpha_prev: Tensor,
    eta: float,
    is_last: bool,
    x0_clamp: Optional[float] = None,
) -> Tuple[Tensor, Tensor]:
    """One DDIM reverse step; returns (x_next, x0_hat)."""
    sqrt_alpha_t = torch.sqrt(alpha_t)
    sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)

    eps = unet(torch.cat([x, cond_norm], dim=1), t_emb, None)
    x0_hat = (x - sqrt_one_minus_alpha_t * eps) / (sqrt_alpha_t + 1e-12)
    if x0_clamp is not None:
        x0_hat = x0_hat.clamp(-x0_clamp, x0_clamp)

    if is_last:
        sigma_t = torch.tensor(0.0, device=x.device, dtype=x.dtype)
    else:
        frac = (1.0 - alpha_prev) / (1.0 - alpha_t + 1e-12)
        inside = torch.clamp(1.0 - alpha_t / (alpha_prev + 1e-12), min=0.0)
        sigma_t = eta * torch.sqrt(torch.clamp(frac, min=0.0)) * torch.sqrt(inside)
    c_eps = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma_t ** 2, min=0.0))
    noise = torch.randn_like(x) if (eta > 0.0 and not is_last) else 0.0
    x_next = torch.sqrt(alpha_prev) * x0_hat + c_eps * eps + sigma_t * noise
    return x_next, x0_hat


# ---------------------------------------------------------------------------
# Mode 1: single-field conditional block generation (true other-field data)
# ---------------------------------------------------------------------------

@torch.no_grad()
def m2pde_ar_generate_conditional_block(
    bundle: M2PDEARBundle,
    prev_target_block_raw: Tensor,        # [B,1,W,X]
    prescribed_future_block_raw: Tensor,  # [B,1,W,X] TRUE other-field block, same time range
    initial_raw: Tensor,                  # [B,1,X] or [B,1,1,X] global IC (target field)
    *,
    num_steps: int = 1000,
    eta: float = 0.0,
) -> Tensor:
    """One block of single-field conditional generation. Returns [B,1,W,X] raw."""
    device = next(bundle.unet.parameters()).device
    prev = prev_target_block_raw.to(device)
    presc = prescribed_future_block_raw.to(device)
    B, _, W, X = prev.shape
    if W != bundle.block_frames:
        raise ValueError(f"block length {W} != bundle.block_frames {bundle.block_frames}")

    init_block = _broadcast_initial(initial_raw.to(device), W)

    prev_norm = (prev - bundle.mu_c[:, 0:1]) / bundle.sd_c[:, 0:1]
    presc_norm = (presc - bundle.mu_c[:, 1:2]) / bundle.sd_c[:, 1:2]
    init_norm = (init_block - bundle.mu_c[:, 2:3]) / bundle.sd_c[:, 2:3]
    cond_norm = torch.cat([prev_norm, presc_norm, init_norm], dim=1)  # [B,3,W,X]

    alphas_bar = bundle.alphas_cumprod
    t_seq = _ddim_time_sequence(alphas_bar, num_steps)
    x = torch.randn(B, 1, W, X, device=device)
    one = torch.tensor(1.0, device=device, dtype=x.dtype)

    x0_hat = x
    for j in range(t_seq.numel()):
        t = int(t_seq[j].item())
        is_last = j == t_seq.numel() - 1
        alpha_t = alphas_bar[t].to(x.dtype)
        alpha_prev = one if is_last else alphas_bar[int(t_seq[j + 1].item())].to(x.dtype)
        t_emb = _build_time_embeddings(
            torch.full((B,), t, device=device, dtype=torch.long), bundle.emb_dim
        )
        x, x0_hat = _ddim_step(
            bundle.unet, x, cond_norm, t_emb,
            alpha_t=alpha_t, alpha_prev=alpha_prev, eta=eta, is_last=is_last,
        )

    return x * bundle.sd_o + bundle.mu_o


@torch.no_grad()
def m2pde_ar_generate_conditional(
    bundle: M2PDEARBundle,
    prescribed_full_raw: Tensor,     # [B,1,L_total,X] TRUE other-field trajectory
    given_first_block_raw: Tensor,   # [B,1,W,X] TRUE first block of the target field
    initial_raw: Tensor,             # [B,1,X] or [B,1,1,X] global IC (target field)
    *,
    L_total: int,
    num_steps: int = 1000,
    eta: float = 0.0,
    verbose: bool = True,
) -> Tensor:
    """Autoregressive block-wise conditional generation, output length L_total.

    Block 0 is the given (provided-exact) block; subsequent blocks are
    generated. Since block-based generation can only produce a multiple of
    ``bundle.block_frames`` frames, internally we generate
    ``num_blocks_for_length(L_total, W)`` blocks and truncate the result down
    to exactly ``L_total`` frames.

    ``prescribed_full_raw`` need only cover ``L_total`` frames (matching the
    other baselines' conditioning length) -- it is repeat-padded at its last
    frame up to the internally-required block-multiple length, so the final
    (partial, discarded) block always has a valid conditioning slice to read.
    Assumes non-overlapping blocks (``bundle.block_stride == bundle.block_frames``,
    the typical/default training setting).

    Returns [B, 1, L_total, X] raw physical units.
    """
    device = next(bundle.unet.parameters()).device
    W = bundle.block_frames
    num_blocks = num_blocks_for_length(L_total, W)
    internal_T = num_blocks * W

    prescribed_full_raw = _pad_repeat_last_frame(prescribed_full_raw.to(device), internal_T)
    prev_block = given_first_block_raw.to(device)
    blocks: List[Tensor] = [prev_block]

    for b in range(1, num_blocks):
        if verbose:
            print(f"[M2PDE-AR conditional] Block {b}/{num_blocks - 1}")
        future_start, future_end = b * W, (b + 1) * W
        presc_block = prescribed_full_raw[:, :, future_start:future_end, :]
        new_block = m2pde_ar_generate_conditional_block(
            bundle, prev_block, presc_block, initial_raw,
            num_steps=num_steps, eta=eta,
        )
        blocks.append(new_block)
        prev_block = new_block

    x_out = torch.cat(blocks, dim=2)
    return truncate_to_length(x_out, L_total)


# ---------------------------------------------------------------------------
# Mode 2: joint composition -- Jacobi coupling
# ---------------------------------------------------------------------------

@torch.no_grad()
def m2pde_ar_joint_block_jacobi(
    bundle_u: M2PDEARBundle,
    bundle_v: M2PDEARBundle,
    u_prev_block_raw: Tensor,   # [B,1,W,X] previously-finalized U block
    v_prev_block_raw: Tensor,   # [B,1,W,X] previously-finalized V block
    initial_u_raw: Tensor,
    initial_v_raw: Tensor,
    *,
    num_steps: int = 1000,
    eta: float = 0.0,
    init_guess: str = "noise",
) -> Tuple[Tensor, Tensor]:
    """One block of joint Jacobi-coupled generation. Returns (u_block, v_block), raw."""
    device = next(bundle_u.unet.parameters()).device
    if next(bundle_v.unet.parameters()).device != device:
        raise ValueError("bundle_u and bundle_v must be on the same device.")
    u_prev = u_prev_block_raw.to(device)
    v_prev = v_prev_block_raw.to(device)
    B, _, W, X = u_prev.shape

    init_u_block = _broadcast_initial(initial_u_raw.to(device), W)
    init_v_block = _broadcast_initial(initial_v_raw.to(device), W)

    u_prev_norm = (u_prev - bundle_u.mu_c[:, 0:1]) / bundle_u.sd_c[:, 0:1]
    v_prev_norm = (v_prev - bundle_v.mu_c[:, 0:1]) / bundle_v.sd_c[:, 0:1]
    init_u_norm = (init_u_block - bundle_u.mu_c[:, 2:3]) / bundle_u.sd_c[:, 2:3]
    init_v_norm = (init_v_block - bundle_v.mu_c[:, 2:3]) / bundle_v.sd_c[:, 2:3]

    alphas_bar = bundle_u.alphas_cumprod
    if alphas_bar.shape[0] != bundle_v.alphas_cumprod.shape[0]:
        raise ValueError("alphas_cumprod length mismatch between u and v models")
    t_seq = _ddim_time_sequence(alphas_bar, num_steps)
    one = torch.tensor(1.0, device=device)

    x_u = torch.randn(B, 1, W, X, device=device)
    x_v = torch.randn(B, 1, W, X, device=device)
    if init_guess == "zeros":
        x0hat_u_prev = torch.zeros_like(x_u)
        x0hat_v_prev = torch.zeros_like(x_v)
    elif init_guess == "noise":
        x0hat_u_prev = x_u.clone()
        x0hat_v_prev = x_v.clone()
    else:
        raise ValueError("init_guess must be 'zeros' or 'noise'")

    for j in range(t_seq.numel()):
        t = int(t_seq[j].item())
        is_last = j == t_seq.numel() - 1
        alpha_t = alphas_bar[t].to(x_u.dtype)
        alpha_prev = one.to(x_u.dtype) if is_last else alphas_bar[int(t_seq[j + 1].item())].to(x_u.dtype)
        t_emb = _build_time_embeddings(
            torch.full((B,), t, device=device, dtype=torch.long), bundle_u.emb_dim
        )

        # Cross-link: convert the OTHER field's previous-step x0-hat (its own
        # target-normalized space) -> physical -> this field's "prescribed
        # future block" conditioning channel (index 1).
        v_phys = x0hat_v_prev * bundle_v.sd_o + bundle_v.mu_o
        presc_for_u_norm = (v_phys - bundle_u.mu_c[:, 1:2]) / bundle_u.sd_c[:, 1:2]
        u_phys = x0hat_u_prev * bundle_u.sd_o + bundle_u.mu_o
        presc_for_v_norm = (u_phys - bundle_v.mu_c[:, 1:2]) / bundle_v.sd_c[:, 1:2]

        cond_u = torch.cat([u_prev_norm, presc_for_u_norm, init_u_norm], dim=1)
        cond_v = torch.cat([v_prev_norm, presc_for_v_norm, init_v_norm], dim=1)

        x_u, x0hat_u = _ddim_step(bundle_u.unet, x_u, cond_u, t_emb,
                                  alpha_t=alpha_t, alpha_prev=alpha_prev, eta=eta, is_last=is_last)
        x_v, x0hat_v = _ddim_step(bundle_v.unet, x_v, cond_v, t_emb,
                                  alpha_t=alpha_t, alpha_prev=alpha_prev, eta=eta, is_last=is_last)

        x0hat_u_prev, x0hat_v_prev = x0hat_u, x0hat_v

    return x_u * bundle_u.sd_o + bundle_u.mu_o, x_v * bundle_v.sd_o + bundle_v.mu_o


@torch.no_grad()
def m2pde_ar_joint_sample_jacobi(
    bundle_u: M2PDEARBundle,
    bundle_v: M2PDEARBundle,
    given_first_block_u_raw: Tensor,
    given_first_block_v_raw: Tensor,
    initial_u_raw: Tensor,
    initial_v_raw: Tensor,
    *,
    num_blocks: int,
    num_steps: int = 1000,
    eta: float = 0.0,
    init_guess: str = "noise",
    verbose: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Autoregressive block-wise joint Jacobi composition. Block 0 given exactly."""
    device = next(bundle_u.unet.parameters()).device
    u_prev = given_first_block_u_raw.to(device)
    v_prev = given_first_block_v_raw.to(device)
    u_blocks, v_blocks = [u_prev], [v_prev]

    for b in range(1, int(num_blocks)):
        if verbose:
            print(f"[M2PDE-AR joint-Jacobi] Block {b}/{num_blocks - 1}")
        u_new, v_new = m2pde_ar_joint_block_jacobi(
            bundle_u, bundle_v, u_prev, v_prev, initial_u_raw, initial_v_raw,
            num_steps=num_steps, eta=eta, init_guess=init_guess,
        )
        u_blocks.append(u_new)
        v_blocks.append(v_new)
        u_prev, v_prev = u_new, v_new

    return torch.cat(u_blocks, dim=2), torch.cat(v_blocks, dim=2)


# ---------------------------------------------------------------------------
# Mode 3: joint composition -- Gauss-Seidel coupling with relaxation
# ---------------------------------------------------------------------------

@torch.no_grad()
def m2pde_ar_joint_block_gaussSeidel(
    bundle_u: M2PDEARBundle,
    bundle_v: M2PDEARBundle,
    u_prev_block_raw: Tensor,
    v_prev_block_raw: Tensor,
    initial_u_raw: Tensor,
    initial_v_raw: Tensor,
    *,
    num_steps: int = 1000,
    eta: float = 0.0,
    init_guess: str = "noise",
    lambda_relax: float = 0.2,
) -> Tuple[Tensor, Tensor]:
    """One block of joint Gauss-Seidel-coupled generation with relaxation."""
    if not (0.0 < lambda_relax <= 1.0):
        raise ValueError(f"lambda_relax must be in (0,1], got {lambda_relax}")
    device = next(bundle_u.unet.parameters()).device
    u_prev = u_prev_block_raw.to(device)
    v_prev = v_prev_block_raw.to(device)
    B, _, W, X = u_prev.shape

    init_u_block = _broadcast_initial(initial_u_raw.to(device), W)
    init_v_block = _broadcast_initial(initial_v_raw.to(device), W)
    u_prev_norm = (u_prev - bundle_u.mu_c[:, 0:1]) / bundle_u.sd_c[:, 0:1]
    v_prev_norm = (v_prev - bundle_v.mu_c[:, 0:1]) / bundle_v.sd_c[:, 0:1]
    init_u_norm = (init_u_block - bundle_u.mu_c[:, 2:3]) / bundle_u.sd_c[:, 2:3]
    init_v_norm = (init_v_block - bundle_v.mu_c[:, 2:3]) / bundle_v.sd_c[:, 2:3]

    alphas_bar = bundle_u.alphas_cumprod
    t_seq = _ddim_time_sequence(alphas_bar, num_steps)
    one = torch.tensor(1.0, device=device)

    x_u = torch.randn(B, 1, W, X, device=device)
    x_v = torch.randn(B, 1, W, X, device=device)
    if init_guess == "zeros":
        u_tilde_raw = torch.zeros_like(x_u)
        v_tilde_raw = torch.zeros_like(x_v)
    elif init_guess == "noise":
        u_tilde_raw = x_u * bundle_u.sd_o + bundle_u.mu_o
        v_tilde_raw = x_v * bundle_v.sd_o + bundle_v.mu_o
    else:
        raise ValueError("init_guess must be 'zeros' or 'noise'")

    for j in range(t_seq.numel()):
        t = int(t_seq[j].item())
        is_last = j == t_seq.numel() - 1
        alpha_t = alphas_bar[t].to(x_u.dtype)
        alpha_prev = one.to(x_u.dtype) if is_last else alphas_bar[int(t_seq[j + 1].item())].to(x_u.dtype)
        t_emb = _build_time_embeddings(
            torch.full((B,), t, device=device, dtype=torch.long), bundle_u.emb_dim
        )

        # (1) Update U using current v_tilde_raw
        presc_for_u_norm = (v_tilde_raw - bundle_u.mu_c[:, 1:2]) / bundle_u.sd_c[:, 1:2]
        cond_u = torch.cat([u_prev_norm, presc_for_u_norm, init_u_norm], dim=1)
        x_u, x0hat_u = _ddim_step(bundle_u.unet, x_u, cond_u, t_emb,
                                  alpha_t=alpha_t, alpha_prev=alpha_prev, eta=eta, is_last=is_last)
        u_est_raw = x0hat_u * bundle_u.sd_o + bundle_u.mu_o
        u_tilde_raw = (1.0 - lambda_relax) * u_tilde_raw + lambda_relax * u_est_raw

        # (2) Update V using the JUST-updated u_tilde_raw
        presc_for_v_norm = (u_tilde_raw - bundle_v.mu_c[:, 1:2]) / bundle_v.sd_c[:, 1:2]
        cond_v = torch.cat([v_prev_norm, presc_for_v_norm, init_v_norm], dim=1)
        x_v, x0hat_v = _ddim_step(bundle_v.unet, x_v, cond_v, t_emb,
                                  alpha_t=alpha_t, alpha_prev=alpha_prev, eta=eta, is_last=is_last)
        v_est_raw = x0hat_v * bundle_v.sd_o + bundle_v.mu_o
        v_tilde_raw = (1.0 - lambda_relax) * v_tilde_raw + lambda_relax * v_est_raw

    return x_u * bundle_u.sd_o + bundle_u.mu_o, x_v * bundle_v.sd_o + bundle_v.mu_o


@torch.no_grad()
def m2pde_ar_joint_sample_gaussSeidel(
    bundle_u: M2PDEARBundle,
    bundle_v: M2PDEARBundle,
    given_first_block_u_raw: Tensor,
    given_first_block_v_raw: Tensor,
    initial_u_raw: Tensor,
    initial_v_raw: Tensor,
    *,
    num_blocks: int,
    num_steps: int = 1000,
    eta: float = 0.0,
    init_guess: str = "noise",
    lambda_relax: float = 0.2,
    verbose: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Autoregressive block-wise joint Gauss-Seidel composition. Block 0 given exactly."""
    device = next(bundle_u.unet.parameters()).device
    u_prev = given_first_block_u_raw.to(device)
    v_prev = given_first_block_v_raw.to(device)
    u_blocks, v_blocks = [u_prev], [v_prev]

    for b in range(1, int(num_blocks)):
        if verbose:
            print(f"[M2PDE-AR joint-GS] Block {b}/{num_blocks - 1}")
        u_new, v_new = m2pde_ar_joint_block_gaussSeidel(
            bundle_u, bundle_v, u_prev, v_prev, initial_u_raw, initial_v_raw,
            num_steps=num_steps, eta=eta, init_guess=init_guess, lambda_relax=lambda_relax,
        )
        u_blocks.append(u_new)
        v_blocks.append(v_new)
        u_prev, v_prev = u_new, v_new

    return torch.cat(u_blocks, dim=2), torch.cat(v_blocks, dim=2)


# ---------------------------------------------------------------------------
# Mode 4: joint composition -- M2PDE-style outer/inner loop with lambda(s)
# schedule and x0-hat clamping (block-AR extension of joint_sample_m2pde)
# ---------------------------------------------------------------------------

@torch.no_grad()
def m2pde_ar_joint_block_m2pde(
    bundle_u: M2PDEARBundle,
    bundle_v: M2PDEARBundle,
    u_prev_block_raw: Tensor,
    v_prev_block_raw: Tensor,
    initial_u_raw: Tensor,
    initial_v_raw: Tensor,
    *,
    num_steps: int = 250,
    eta: float = 1.0,
    K_outer: int = 2,
    x0_clamp: float = 5.0,
) -> Tuple[Tensor, Tensor]:
    """One block of M2PDE-style joint generation (outer refinement loop +
    diffusion-step-dependent relaxation schedule), matching the monolithic
    ``joint_sample_m2pde``'s Algorithm-1 structure but scoped to one block.
    """
    device = next(bundle_u.unet.parameters()).device
    u_prev = u_prev_block_raw.to(device)
    v_prev = v_prev_block_raw.to(device)
    B, _, W, X = u_prev.shape

    init_u_block = _broadcast_initial(initial_u_raw.to(device), W)
    init_v_block = _broadcast_initial(initial_v_raw.to(device), W)
    u_prev_norm = (u_prev - bundle_u.mu_c[:, 0:1]) / bundle_u.sd_c[:, 0:1]
    v_prev_norm = (v_prev - bundle_v.mu_c[:, 0:1]) / bundle_v.sd_c[:, 0:1]
    init_u_norm = (init_u_block - bundle_u.mu_c[:, 2:3]) / bundle_u.sd_c[:, 2:3]
    init_v_norm = (init_v_block - bundle_v.mu_c[:, 2:3]) / bundle_v.sd_c[:, 2:3]

    alphas_bar = bundle_u.alphas_cumprod
    S_full = int(alphas_bar.shape[0])
    t_seq = _ddim_time_sequence(alphas_bar, num_steps)
    one = torch.tensor(1.0, device=device)

    u_est_norm = torch.randn(B, 1, W, X, device=device)
    v_est_norm = torch.randn(B, 1, W, X, device=device)
    x_u = x_v = None

    for k in range(1, int(K_outer) + 1):
        u_est_prev_norm = u_est_norm.clone()
        v_est_prev_norm = v_est_norm.clone()
        u_est_norm = torch.randn(B, 1, W, X, device=device)
        v_est_norm = torch.randn(B, 1, W, X, device=device)
        x_u = torch.randn(B, 1, W, X, device=device)
        x_v = torch.randn(B, 1, W, X, device=device)

        for j in range(t_seq.numel()):
            t = int(t_seq[j].item())
            is_last = j == t_seq.numel() - 1
            alpha_t = alphas_bar[t].to(x_u.dtype)
            alpha_prev = one.to(x_u.dtype) if is_last else alphas_bar[int(t_seq[j + 1].item())].to(x_u.dtype)
            t_emb = _build_time_embeddings(
                torch.full((B,), t, device=device, dtype=torch.long), bundle_u.emb_dim
            )

            if k == 1:
                lam = 1.0
            else:
                denom = max(S_full - 1, 1)
                lam = float(max(0.0, min(1.0, 1.0 - float(t) / float(denom))))

            # (U) condition on V estimate blended with previous outer loop
            v_cond_norm = lam * v_est_norm + (1.0 - lam) * v_est_prev_norm
            v_cond_raw = v_cond_norm * bundle_v.sd_o + bundle_v.mu_o
            presc_for_u_norm = (v_cond_raw - bundle_u.mu_c[:, 1:2]) / bundle_u.sd_c[:, 1:2]
            cond_u = torch.cat([u_prev_norm, presc_for_u_norm, init_u_norm], dim=1)
            x_u, x0hat_u = _ddim_step(bundle_u.unet, x_u, cond_u, t_emb,
                                      alpha_t=alpha_t, alpha_prev=alpha_prev, eta=eta,
                                      is_last=is_last, x0_clamp=x0_clamp)
            u_est_norm = x0hat_u.detach()

            # (V) condition on UPDATED U estimate blended with previous outer loop
            u_cond_norm = lam * u_est_norm + (1.0 - lam) * u_est_prev_norm
            u_cond_raw = u_cond_norm * bundle_u.sd_o + bundle_u.mu_o
            presc_for_v_norm = (u_cond_raw - bundle_v.mu_c[:, 1:2]) / bundle_v.sd_c[:, 1:2]
            cond_v = torch.cat([v_prev_norm, presc_for_v_norm, init_v_norm], dim=1)
            x_v, x0hat_v = _ddim_step(bundle_v.unet, x_v, cond_v, t_emb,
                                      alpha_t=alpha_t, alpha_prev=alpha_prev, eta=eta,
                                      is_last=is_last, x0_clamp=x0_clamp)
            v_est_norm = x0hat_v.detach()

    return x_u * bundle_u.sd_o + bundle_u.mu_o, x_v * bundle_v.sd_o + bundle_v.mu_o


@torch.no_grad()
def m2pde_ar_joint_sample_m2pde(
    bundle_u: M2PDEARBundle,
    bundle_v: M2PDEARBundle,
    given_first_block_u_raw: Tensor,
    given_first_block_v_raw: Tensor,
    initial_u_raw: Tensor,
    initial_v_raw: Tensor,
    *,
    L_total: int,
    num_steps: int = 250,
    eta: float = 1.0,
    K_outer: int = 2,
    x0_clamp: float = 5.0,
    verbose: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Autoregressive block-wise M2PDE-style joint composition, output length L_total.

    This is the block-AR extension of ``joint_sample_m2pde`` and is the
    intended sampler for the "M2PDE-AR" baseline. Block 0 is given exactly
    for both fields.

    Unlike the conditional sampler, there is no external trajectory to
    repeat-pad here -- every block beyond block 0 is generated purely from
    cross-field composition (no true "prescribed" data exists for the joint
    case), so we only need to compute how many blocks to generate and
    truncate the concatenated result down to exactly ``L_total`` frames.
    """
    device = next(bundle_u.unet.parameters()).device
    W = bundle_u.block_frames
    num_blocks = num_blocks_for_length(L_total, W)

    u_prev = given_first_block_u_raw.to(device)
    v_prev = given_first_block_v_raw.to(device)
    u_blocks, v_blocks = [u_prev], [v_prev]

    for b in range(1, num_blocks):
        if verbose:
            print(f"[M2PDE-AR joint-M2PDE] Block {b}/{num_blocks - 1}")
        u_new, v_new = m2pde_ar_joint_block_m2pde(
            bundle_u, bundle_v, u_prev, v_prev, initial_u_raw, initial_v_raw,
            num_steps=num_steps, eta=eta, K_outer=K_outer, x0_clamp=x0_clamp,
        )
        u_blocks.append(u_new)
        v_blocks.append(v_new)
        u_prev, v_prev = u_new, v_new

    u_out = torch.cat(u_blocks, dim=2)
    v_out = torch.cat(v_blocks, dim=2)
    return truncate_to_length(u_out, L_total), truncate_to_length(v_out, L_total)


__all__ = [
    "M2PDEARBundle",
    "load_m2pde_ar_dataspace",
    "num_blocks_for_length",
    "truncate_to_length",
    "m2pde_ar_generate_conditional_block",
    "m2pde_ar_generate_conditional",
    "m2pde_ar_joint_block_jacobi",
    "m2pde_ar_joint_sample_jacobi",
    "m2pde_ar_joint_block_gaussSeidel",
    "m2pde_ar_joint_sample_gaussSeidel",
    "m2pde_ar_joint_block_m2pde",
    "m2pde_ar_joint_sample_m2pde",
]
# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""
Data-space ERDM inference for JOINTLY-trained coupled [U, V] trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from compositionalDiff.diffusion.ddpm_latent import EDMRolling
from compositionalDiff.models.edm_precond_wrapper import EDMPrecondWrapper
from compositionalDiff.models.unetAttn_gated_causal_simple import UNetDenoiser

# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------

@dataclass
class ERDMDataSpaceJointBundle:
    """Container holding all data-space joint-ERDM inference components."""
    unet: nn.Module                     # trained UNet (EMA weights applied)
    edm: EDMRolling                     # sigma schedule, loss weight
    precond_wrapper: EDMPrecondWrapper  # wraps unet
    # Data-space normalisation stats (2 channels each: [U,V] / [initU,initV])
    mu_c: Tensor    # [1,2,1,1] conditioning (initU, initV)
    sd_c: Tensor    # [1,2,1,1]
    mu_o: Tensor    # [1,2,1,1] target (U, V)
    sd_o: Tensor    # [1,2,1,1]
    target_channel_names: Tuple[str, str] = ("U", "V")
    cond_channel_names: Tuple[str, str] = ("initU", "initV")
    emb_dim: int = 128


# ---------------------------------------------------------------------------
# Time embedding (log-sigma sinusoidal) -- identical to the conditional module
# ---------------------------------------------------------------------------

def _build_sigma_time_embeddings(sigma: Tensor, emb_dim: int) -> Tensor:
    c_noise = 0.25 * torch.log(sigma.clamp(min=1e-10))
    half_dim = emb_dim // 2
    freqs = torch.exp(
        torch.arange(half_dim, device=sigma.device, dtype=sigma.dtype)
        * (-math.log(10000.0) / (half_dim - 1))
    )
    args = c_noise[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb


# ---------------------------------------------------------------------------
# Per-frame sigma -- identical convention to the conditional module
# ---------------------------------------------------------------------------

def _per_frame_sigma(
    t_global: float,
    W: int,
    n_cln: int,
    edm: EDMRolling,
    B: int,
    device: torch.device,
) -> Tensor:
    w = torch.arange(W, device=device).float().view(1, W).expand(B, W)
    t_wt = (1.0 - (w - t_global) / W).clamp(0.0, 1.0)
    if n_cln > 0:
        t_wt[:, :n_cln] = 1.0
    return edm.sigma_schedule(t_wt)


def _make_per_frame_noise_channel(sigma_w: Tensor, W: int, X: int) -> Tensor:
    """c_noise = 0.25 * log(sigma), broadcast to [B, 1, W, X] (always 1 channel,
    shared across however many target channels x has -- matches training)."""
    B = sigma_w.shape[0]
    c_noise = 0.25 * torch.log(sigma_w.clamp(min=1e-10))
    return c_noise.view(B, 1, W, 1).expand(B, 1, W, X)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_erdm_dataspace_joint(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
) -> ERDMDataSpaceJointBundle:
    """Load a checkpoint produced by the joint [U,V] ERDM trainer.

    Expects ``model_type == "erdm_coupled"`` and the arch/stat keys written by
    that trainer's ``on_save_checkpoint`` (c_in=5, c_out=2; NOTE this uses the
    plain ``unetAttn_gated_causal.UNetDenoiser`` -- no patch_size/dropout_low/
    stage_mult knobs, unlike the per-field conditional trainer's "_simple"
    UNet variant).
    """
    device = torch.device(device)
    print(f"\n[ERDM Joint DataSpace Loading] Checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError("Expected a Lightning checkpoint dict.")
    sd = ckpt.get("state_dict")
    if sd is None:
        raise KeyError("Checkpoint missing 'state_dict'.")

    model_type = ckpt.get("model_type")
    if model_type != "erdm_coupled":
        raise ValueError(
            f"Expected model_type='erdm_coupled' for joint ERDM inference, "
            f"got {model_type!r}. Use the per-field conditional loader instead."
        )

    target_names = tuple(ckpt.get("target_channel_names", ("U", "V")))
    cond_names = tuple(ckpt.get("conditioning_channel_names", ("initU", "initV")))
    if len(target_names) != 2 or len(cond_names) != 2:
        raise ValueError(
            f"Joint ERDM loader expects 2 target and 2 conditioning channels; "
            f"got target={target_names}, cond={cond_names}"
        )

    edm_params = ckpt.get("edm_params", {})
    sigma_min = float(edm_params.get("sigma_min", 0.002))
    sigma_max = float(edm_params.get("sigma_max", 80.0))
    rho = float(edm_params.get("rho", -10.0))
    sigma_data = float(edm_params.get("sigma_data", 1.0))
    P_mean = float(edm_params.get("P_mean", 0.5))
    P_std = float(edm_params.get("P_std", 1.2))

    hparams = ckpt.get("hyper_parameters", {}) or {}
    emb_dim = int(hparams.get("rolling_emb_dim", 128))

    print(f"  Target channels: {target_names}, cond channels: {cond_names}")
    print(f"  EDM params: sigma_min={sigma_min}, sigma_max={sigma_max}, "
          f"rho={rho}, sigma_data={sigma_data}")

    if "unet_arch_hparams" not in ckpt:
        raise KeyError(
            "Checkpoint missing 'unet_arch_hparams'. This loader expects "
            "checkpoints produced by the joint [U,V] ERDM trainer."
        )
    arch = ckpt["unet_arch_hparams"]
    required = ("c_in", "c_out", "c_base", "blocks_per_stage", "dropout",
                "transolver_stages", "transolver_k", "transolver_slice_dim")
    missing_arch = [k for k in required if k not in arch]
    if missing_arch:
        raise KeyError(f"unet_arch_hparams missing keys: {missing_arch}")

    c_in = int(arch["c_in"])
    c_out = int(arch["c_out"])
    if c_in != 5 or c_out != 2:
        raise ValueError(
            f"Expected c_in=5 (2 noisy + 2 cond + 1 noise), c_out=2 (U,V); "
            f"got c_in={c_in}, c_out={c_out}"
        )
    c_base = int(arch["c_base"])
    dropout = float(arch["dropout"])
    blocks_per_stage = int(arch["blocks_per_stage"])

    transolver_stages = tuple(arch["transolver_stages"])
    transolver_k = arch["transolver_k"]
    if isinstance(transolver_k, (tuple, list)):
        transolver_k = tuple(int(k) for k in transolver_k)
    else:
        transolver_k = int(transolver_k)
    transolver_slice_dim = int(arch["transolver_slice_dim"])

    print(f"  UNet: c_base={c_base}, blocks_per_stage={blocks_per_stage}, "
          f"dropout={dropout}")
    if transolver_stages:
        print(f"  Transolver: stages={transolver_stages}, k={transolver_k}, "
              f"slice_dim={transolver_slice_dim}")
    else:
        print("  Transolver: disabled (dense attention at all stages)")

    unet = UNetDenoiser(
        c_in=5,
        c_out=2,
        c_base=c_base,
        dropout=dropout,
        attn_resolutions=(2, 4, 8, 16),
        heads=8,
        dim_head=64,
        blocks_per_stage=blocks_per_stage,
        transolver_stages=transolver_stages,
        transolver_k=transolver_k,
        transolver_slice_dim=transolver_slice_dim,
    )

    unet_sd = {k.replace("unet.", "", 1): v for k, v in sd.items() if k.startswith("unet.")}
    missing, unexpected = unet.load_state_dict(unet_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"UNet state_dict mismatch: missing={len(missing)}, "
            f"unexpected={len(unexpected)}. Missing (first 5): {missing[:5]}. "
            f"Unexpected (first 5): {unexpected[:5]}."
        )
    print("[ERDM Joint DataSpace Loading] UNet: all weights loaded successfully")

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
        print(f"[ERDM Joint DataSpace Loading] Applied {applied} EMA weights to UNet")
    else:
        print("[ERDM Joint DataSpace Loading] No EMA weights found")

    edm = EDMRolling(sigma_min=sigma_min, sigma_max=sigma_max, rho=rho,
                     sigma_data=sigma_data, P_mean=P_mean, P_std=P_std)
    precond_wrapper = EDMPrecondWrapper(denoiser=unet, sigma_data=sigma_data)

    unet = unet.to(device).eval()
    edm = edm.to(device)
    precond_wrapper = precond_wrapper.to(device).eval()
    for p in unet.parameters():
        p.requires_grad_(False)

    for k in ("mu_c", "sd_c", "mu_o", "sd_o"):
        if k not in ckpt:
            raise RuntimeError(f"Checkpoint missing '{k}'")
    mu_c = ckpt["mu_c"].to(device)
    sd_c = ckpt["sd_c"].to(device)
    mu_o = ckpt["mu_o"].to(device)
    sd_o = ckpt["sd_o"].to(device)
    for name, stat in (("mu_c", mu_c), ("sd_c", sd_c), ("mu_o", mu_o), ("sd_o", sd_o)):
        if stat.shape[1] != 2:
            raise ValueError(f"{name} must have 2 channels; got {tuple(stat.shape)}")

    print(f"[ERDM Joint DataSpace Loading] Stats loaded: "
          f"mu_c shape={tuple(mu_c.shape)}, mu_o shape={tuple(mu_o.shape)}")
    print("[ERDM Joint DataSpace Loading] Complete!\n")

    return ERDMDataSpaceJointBundle(
        unet=unet, edm=edm, precond_wrapper=precond_wrapper,
        mu_c=mu_c, sd_c=sd_c, mu_o=mu_o, sd_o=sd_o,
        target_channel_names=target_names, cond_channel_names=cond_names,
        emb_dim=emb_dim,
    )


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def normalise_condition(bundle: ERDMDataSpaceJointBundle, cond_raw: Tensor) -> Tensor:
    if cond_raw.ndim != 4 or cond_raw.shape[1] != 2:
        raise ValueError(f"cond_raw must be [B,2,T,X]; got {tuple(cond_raw.shape)}")
    return (cond_raw.to(bundle.mu_c.device) - bundle.mu_c) / (bundle.sd_c + 1e-12)


def normalise_target(bundle: ERDMDataSpaceJointBundle, target_raw: Tensor) -> Tensor:
    if target_raw.ndim != 4 or target_raw.shape[1] != 2:
        raise ValueError(f"target_raw must be [B,2,T,X]; got {tuple(target_raw.shape)}")
    return (target_raw.to(bundle.mu_o.device) - bundle.mu_o) / (bundle.sd_o + 1e-12)


def denormalise_target(bundle: ERDMDataSpaceJointBundle, target_norm: Tensor) -> Tensor:
    return target_norm.to(bundle.mu_o.device) * bundle.sd_o + bundle.mu_o


def make_normalized_initial_window(
    bundle: ERDMDataSpaceJointBundle, target_prefix: Tensor, *, roll_steps: int
) -> Tensor:
    """Physical-unit [B,2,T',X] (T'<=W, padded by repeating the last frame if
    shorter) -> normalized [B,2,W,X] initial window."""
    if target_prefix.ndim != 4 or target_prefix.shape[1] != 2:
        raise ValueError(f"target_prefix must be [B,2,T,X]; got {tuple(target_prefix.shape)}")
    W = int(roll_steps)
    if target_prefix.shape[2] >= W:
        return normalise_target(bundle, target_prefix[:, :, :W])
    pad = target_prefix[:, :, -1:].expand(-1, -1, W - target_prefix.shape[2], -1)
    return normalise_target(bundle, torch.cat([target_prefix, pad], dim=2))


# ---------------------------------------------------------------------------
# Heun reverse chain (data space, joint [U,V])
# ---------------------------------------------------------------------------

@torch.no_grad()
def _erdm_heun_reverse_chain_joint(
    bundle: ERDMDataSpaceJointBundle,
    x_start: Tensor,     # [B, 2, W, X] -- initial noisy [U,V] state
    cond_base: Tensor,   # [B, 2, W, X] -- normalised static [initU,initV]
    *,
    n_cln: int,
    N_steps: int = 32,
) -> Tensor:
    """2nd-order Heun ODE sampler for the jointly-trained [U,V] denoiser.

    Structurally identical to the per-field conditional chain -- the only
    difference is x carries 2 target channels instead of 1, and cond_base is
    purely static (never regenerated across a coupling loop, since there is
    no cross-field composition for a jointly-trained model).
    """
    device = x_start.device
    B, C, W, X = x_start.shape
    if C != 2:
        raise ValueError(f"x_start must have 2 channels [U,V]; got {C}")
    emb_dim = bundle.emb_dim
    edm = bundle.edm

    x = x_start.clone()
    t_globals = torch.linspace(0.0, 1.0, N_steps + 1)

    for i in range(N_steps):
        t_i = t_globals[i].item()
        t_next = t_globals[i + 1].item()

        sigma_i = _per_frame_sigma(t_i, W, n_cln, edm, B, device)
        sigma_next = _per_frame_sigma(t_next, W, n_cln, edm, B, device)
        sigma_i_exp = sigma_i.view(B, 1, W, 1)
        sigma_next_exp = sigma_next.view(B, 1, W, 1)

        diff_emb = _build_sigma_time_embeddings(sigma_i.mean(dim=1), emb_dim)
        noise_ch_i = _make_per_frame_noise_channel(sigma_i, W, X)
        cond_i = torch.cat([cond_base, noise_ch_i], dim=1)  # [B,3,W,X] -> c_in=5 with x

        D_i = bundle.precond_wrapper(x, cond_i, sigma_i, diff_emb)
        d_1 = (x - D_i) / sigma_i_exp
        z_hat = x + (sigma_next_exp - sigma_i_exp) * d_1

        if t_next < 1.0:
            diff_emb_next = _build_sigma_time_embeddings(sigma_next.mean(dim=1), emb_dim)
            noise_ch_next = _make_per_frame_noise_channel(sigma_next, W, X)
            cond_next = torch.cat([cond_base, noise_ch_next], dim=1)

            D_hat = bundle.precond_wrapper(z_hat, cond_next, sigma_next, diff_emb_next)
            d_2 = (z_hat - D_hat) / sigma_next_exp
            x = x + (sigma_next_exp - sigma_i_exp) * (d_1 + d_2) / 2.0
        else:
            x = z_hat

        if n_cln > 0:
            x[:, :, :n_cln, :] = x_start[:, :, :n_cln, :]

    return x


# ---------------------------------------------------------------------------
# Rolling one-step
# ---------------------------------------------------------------------------

@torch.no_grad()
def erdm_rolling_denoise_one_step_joint(
    bundle: ERDMDataSpaceJointBundle,
    x0: Tensor,             # [B, 2, W, X] -- current denoised [U,V] window
    cond_win_next: Tensor,  # [B, 2, W, X] -- normalised [initU,initV] for NEXT window
    *,
    n_cln: int,
    N_steps: int = 32,
) -> Tuple[Tensor, Tensor]:
    """One rolling diffusion step: shift, noise last slot, denoise (joint [U,V]).

    Returns:
        x0_next: [B, 2, W, X] -- denoised window after this step.
        new_frame: [B, 2, X] -- the newly emitted [U,V] frame.
    """
    B, C, W, X = x0.shape
    if C != 2:
        raise ValueError(f"x0 must have 2 channels [U,V]; got {C}")
    device = x0.device

    x_shifted = torch.cat([
        x0[:, :, 1:, :],
        torch.zeros(B, C, 1, X, device=device, dtype=x0.dtype),
    ], dim=2)
    x1 = x_shifted.clone()

    sigma_init = _per_frame_sigma(0.0, W, n_cln, bundle.edm, B, device)
    x1[:, :, -1, :] = x1[:, :, -1, :] + sigma_init[:, -1].view(B, 1, 1) * torch.randn(
        B, C, X, device=device, dtype=x0.dtype
    )
    if n_cln > 0:
        x1[:, :, :n_cln, :] = x0[:, :, 1:1 + n_cln, :]

    x0_next = _erdm_heun_reverse_chain_joint(
        bundle, x_start=x1, cond_base=cond_win_next, n_cln=n_cln, N_steps=N_steps,
    )
    new_frame = x0_next[:, :, n_cln - 1, :]  # [B, 2, X]
    return x0_next, new_frame


# ---------------------------------------------------------------------------
# Full joint rolling sample
# ---------------------------------------------------------------------------

@torch.no_grad()
def erdm_rolling_sample_joint(
    bundle: ERDMDataSpaceJointBundle,
    init_full: Tensor,       # [B, 2, T, X] raw [initU, initV] (T-broadcast, static)
    x0_init: Tensor,         # [B, 2, W, X] already-normalised initial window
    *,
    roll_steps: int,
    n_cln: int,
    num_frames: int,
    N_steps: int = 32,
    verbose: bool = True,
) -> Tuple[Tensor, List[Tensor]]:
    """Autoregressive joint [U,V] ERDM rollout (the "ERDM-joint" oracle).

    No cross-field composition is needed here -- the single model predicts
    both fields together, conditioned only on the static [initU, initV]
    fields. This is otherwise the same rolling/Heun machinery as the
    per-field conditional sampler.

    Args:
        bundle: ERDMDataSpaceJointBundle from load_erdm_dataspace_joint().
        init_full: Raw static conditioning [B, 2, T, X] ([initU, initV],
            already T-broadcast as in training).
        x0_init: Already-normalised initial window [B, 2, W, X]. First
            n_cln frames are the clean prefix (exact IC).
        roll_steps: Window size W (must match x0_init.shape[2]).
        n_cln: Number of clean prefix frames.
        num_frames: Number of new frames to generate autoregressively.
        N_steps: Number of Heun steps per reverse chain.

    Returns:
        x_out: Physical-unit [B, 2, n_cln + num_frames, X] (channel order
            matches bundle.target_channel_names, i.e. [U, V]).
        hist: list of normalized windows, one per rolling step (diagnostics).
    """
    device = next(bundle.unet.parameters()).device
    init_full = init_full.to(device)
    x0_init = x0_init.to(device)

    if init_full.ndim != 4 or init_full.shape[1] != 2:
        raise ValueError(f"init_full must be [B,2,T,X]; got {tuple(init_full.shape)}")
    B, _, T, X = init_full.shape
    W = int(roll_steps)
    if x0_init.shape != (B, 2, W, X):
        raise ValueError(f"x0_init must be {(B, 2, W, X)}; got {tuple(x0_init.shape)}")
    if W > T:
        raise ValueError(f"roll_steps={W} exceeds conditioning trajectory T={T}")

    init_norm = normalise_condition(bundle, init_full)

    x0 = x0_init.clone()
    x_prefix = x0[:, :, :n_cln, :]
    if n_cln > 0:
        x0[:, :, :n_cln, :] = x0_init[:, :, :n_cln, :]

    frames: List[Tensor] = [x_prefix]
    hist: List[Tensor] = [x0]
    t_start = n_cln

    for k in range(int(num_frames)):
        if verbose:
            print(f"[ERDM Joint DataSpace] Frame {k + 1}/{num_frames}")

        t0_cond = max(0, min(t_start - n_cln + 1, T - W))
        cond_win = init_norm[:, :, t0_cond:t0_cond + W, :]  # [B, 2, W, X]

        x0, new_frame = erdm_rolling_denoise_one_step_joint(
            bundle, x0=x0, cond_win_next=cond_win, n_cln=n_cln, N_steps=N_steps,
        )
        hist.append(x0)
        frames.append(new_frame.unsqueeze(2))  # [B, 2, 1, X]
        t_start += 1

    x_norm = torch.cat(frames, dim=2)  # [B, 2, n_cln + num_frames, X]
    x_out = denormalise_target(bundle, x_norm)
    return x_out, hist


__all__ = [
    "ERDMDataSpaceJointBundle",
    "load_erdm_dataspace_joint",
    "normalise_condition",
    "normalise_target",
    "denormalise_target",
    "make_normalized_initial_window",
    "erdm_rolling_denoise_one_step_joint",
    "erdm_rolling_sample_joint",
]
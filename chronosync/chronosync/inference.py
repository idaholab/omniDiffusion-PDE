# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy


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
class ERDMDataSpaceBundle:
    """Container holding all data-space ERDM inference components."""
    unet: nn.Module                 # trained UNet (EMA weights applied)
    edm: EDMRolling                 # sigma schedule, loss weight
    precond_wrapper: EDMPrecondWrapper  # wraps unet
    # Data-space normalisation stats
    mu_c: Tensor    # [1,2,1,1] conditioning (prescribed + init)
    sd_c: Tensor    # [1,2,1,1]
    mu_o: Tensor    # [1,1,1,1] target
    sd_o: Tensor    # [1,1,1,1]
    # Misc
    target_field: str
    emb_dim: int = 128


# ---------------------------------------------------------------------------
# Time embedding (log-sigma sinusoidal)
# ---------------------------------------------------------------------------

def _build_sigma_time_embeddings(sigma: Tensor, emb_dim: int) -> Tensor:
    """Sinusoidal embedding from log(sigma).

    Matches _build_sigma_time_embeddings in train_2D_ERDMDataSpace.py.
    """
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
# Per-frame sigma (matches training loss rolling schedule)
# ---------------------------------------------------------------------------

def _per_frame_sigma(
    t_global: float,
    W: int,
    n_cln: int,
    edm: EDMRolling,
    B: int,
    device: torch.device,
) -> Tensor:
    """Compute per-frame sigma for rolling schedule at a given global time.

    Convention: t_wt=0 -> sigma_max (noisy), t_wt=1 -> sigma_min (clean).
    """
    w = torch.arange(W, device=device).float().view(1, W).expand(B, W)
    t_wt = (1.0 - (w - t_global) / W).clamp(0.0, 1.0)  # [B, W]

    if n_cln > 0:
        t_wt[:, :n_cln] = 1.0  # clean prefix -> sigma_min

    sigma_w = edm.sigma_schedule(t_wt)  # [B, W]
    return sigma_w


def _make_per_frame_noise_channel(sigma_w: Tensor, W: int, X: int) -> Tensor:
    """Create per-frame noise conditioning channel: c_noise = 0.25 * log(sigma).

    Returns: [B, 1, W, X] broadcast across spatial dim.
    """
    B = sigma_w.shape[0]
    c_noise = 0.25 * torch.log(sigma_w.clamp(min=1e-10))  # [B, W]
    return c_noise.view(B, 1, W, 1).expand(B, 1, W, X)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_erdm_dataspace(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
) -> ERDMDataSpaceBundle:
    """Load a Lightning checkpoint from ``train_2D_ERDMDataSpace.py``.

    Builds the UNet with the same architecture used during training,
    loads EMA weights when available, and extracts normalisation stats.
    """
    device = torch.device(device)
    print(f"\n[ERDM DataSpace Loading] Checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError("Expected a Lightning checkpoint dict.")

    sd = ckpt.get("state_dict")
    if sd is None:
        raise KeyError("Checkpoint missing 'state_dict'.")

    # ---- EDM params ----
    edm_params = ckpt.get("edm_params", {})
    sigma_min = float(edm_params.get("sigma_min", 0.002))
    sigma_max = float(edm_params.get("sigma_max", 80.0))
    rho = float(edm_params.get("rho", -10.0))
    sigma_data = float(edm_params.get("sigma_data", 1.0))
    P_mean = float(edm_params.get("P_mean", 0.5))
    P_std = float(edm_params.get("P_std", 1.2))

    print(f"  EDM params: sigma_min={sigma_min}, sigma_max={sigma_max}, "
          f"rho={rho}, sigma_data={sigma_data}")

    # ---- Hyperparams ----
    hparams = ckpt.get("hyper_parameters", {}) or {}
    emb_dim = int(hparams.get("rolling_emb_dim", 128))
    target_field = str(ckpt.get("target_field",
                       hparams.get("target_field", "unknown")))

    # Require the dedicated arch block written by train_2D_ERDM.py. No silent
    # fallback to hyper_parameters — a mismatched or missing arch block will
    # produce a subtly-broken UNet that only fails at load_state_dict time.
    if "unet_arch_hparams" not in ckpt:
        raise KeyError(
            "Checkpoint missing 'unet_arch_hparams'. This loader requires "
            "checkpoints written by train_2D_ERDM_simple.py. "
            "Re-export the checkpoint or load with an older inference script."
        )
    arch = ckpt["unet_arch_hparams"]
    # Required keys for the SimpleDiffusion variant. patch_size, dropout_low,
    # and stage_mult are the SimpleDiffusion knobs; blocks_per_stage may be
    # int (legacy uniform) or 4-tuple (per-stage).
    required = ("c_base", "blocks_per_stage", "dropout",
                "patch_size", "dropout_low", "stage_mult",
                "transolver_stages", "transolver_k", "transolver_slice_dim")
    missing_arch = [k for k in required if k not in arch]
    if missing_arch:
        raise KeyError(
            f"unet_arch_hparams missing keys: {missing_arch}. "
            f"This loader expects checkpoints produced by train_2D_ERDM_simple.py."
        )

    c_base = int(arch["c_base"])
    dropout = float(arch["dropout"])

    # blocks_per_stage: accept int OR 4-tuple. Cross-check against the
    # resolved 4-tuple if the trainer persisted it.
    bps_raw = arch["blocks_per_stage"]
    if isinstance(bps_raw, (tuple, list)):
        if len(bps_raw) != 4:
            raise ValueError(
                f"blocks_per_stage tuple must have length 4 "
                f"(enc1,enc2,enc3,mid); got {bps_raw}"
            )
        blocks_per_stage = tuple(int(b) for b in bps_raw)
    else:
        blocks_per_stage = int(bps_raw)

    bps_resolved_saved = arch.get("blocks_per_stage_resolved")
    if bps_resolved_saved is not None:
        if isinstance(blocks_per_stage, tuple):
            expected_bps = blocks_per_stage
        else:
            expected_bps = (blocks_per_stage, blocks_per_stage,
                            blocks_per_stage, 2)
        if tuple(int(b) for b in bps_resolved_saved) != expected_bps:
            raise ValueError(
                f"Saved blocks_per_stage_resolved {tuple(bps_resolved_saved)} "
                f"disagrees with resolved tuple {expected_bps} from "
                f"blocks_per_stage={blocks_per_stage}."
            )

    # SimpleDiffusion knobs.
    patch_size = int(arch["patch_size"])
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}")
    dropout_low_raw = arch["dropout_low"]
    dropout_low = (None if dropout_low_raw is None else float(dropout_low_raw))

    stage_mult_raw = arch["stage_mult"]
    if not isinstance(stage_mult_raw, (tuple, list)) or len(stage_mult_raw) != 4:
        raise ValueError(
            f"stage_mult must be a length-4 tuple; got {stage_mult_raw}"
        )
    stage_mult = tuple(int(m) for m in stage_mult_raw)

    transolver_stages = tuple(arch["transolver_stages"])
    transolver_k = arch["transolver_k"]
    if isinstance(transolver_k, (tuple, list)):
        transolver_k = tuple(int(k) for k in transolver_k)
        if len(transolver_k) != len(transolver_stages):
            raise ValueError(
                f"transolver_k tuple length {len(transolver_k)} does not match "
                f"transolver_stages length {len(transolver_stages)}."
            )
    else:
        transolver_k = int(transolver_k)
    transolver_slice_dim = int(arch["transolver_slice_dim"])

    # Cross-check resolved per-stage K map if the trainer persisted one.
    saved_k_map = arch.get("transolver_k_map")
    if saved_k_map is not None:
        expected_map = (
            {s: k for s, k in zip(transolver_stages, transolver_k)}
            if isinstance(transolver_k, tuple)
            else {s: transolver_k for s in transolver_stages}
        )
        if dict(saved_k_map) != expected_map:
            raise ValueError(
                f"Saved transolver_k_map {dict(saved_k_map)} disagrees with "
                f"resolved map {expected_map} from transolver_stages/transolver_k."
            )

    print(f"  Target field: {target_field}, emb_dim={emb_dim}")
    print(f"  UNet: c_base={c_base}, dropout={dropout}, "
          f"blocks_per_stage={blocks_per_stage}, stage_mult={stage_mult}")
    print(f"  SimpleDiffusion: patch_size={patch_size}, dropout_low={dropout_low}")
    if len(transolver_stages) > 0:
        _k_map_saved = arch.get("transolver_k_map", {})
        print(f"  Transolver: stages={transolver_stages}, "
              f"k={transolver_k}, slice_dim={transolver_slice_dim}")
        if _k_map_saved:
            print(f"    saved per-stage K map: {dict(_k_map_saved)}")
    else:
        print(f"  Transolver: disabled (dense SpatialAttention at all stages)")

    # ---- Build UNet (architecture from checkpoint hparams) ----
    unet = UNetDenoiser(
        c_in=4,        # 1 noisy target + 2 conditioning + 1 per-frame c_noise
        c_out=1,
        c_base=c_base,
        dropout=dropout,
        attn_resolutions=(2, 4, 8, 16),
        heads=8,
        dim_head=64,
        blocks_per_stage=blocks_per_stage,
        stage_mult=stage_mult,
        patch_size=patch_size,
        dropout_low=dropout_low,
        transolver_stages=transolver_stages,
        transolver_k=transolver_k,
        transolver_slice_dim=transolver_slice_dim,
    )

    # ---- Load UNet weights ----
    unet_sd = {k.replace("unet.", "", 1): v
               for k, v in sd.items() if k.startswith("unet.")}
    missing, unexpected = unet.load_state_dict(unet_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"UNet state_dict mismatch: "
            f"missing={len(missing)} unexpected={len(unexpected)}. "
            f"Missing (first 5): {missing[:5]}. "
            f"Unexpected (first 5): {unexpected[:5]}."
        )
    print(f"[ERDM DataSpace Loading] UNet: all weights loaded successfully")

    # ---- Apply EMA weights ----
    if "ema_state_dict" in ckpt:
        ema_shadow = ckpt["ema_state_dict"]
        i = 0
        applied = 0
        for p in unet.parameters():
            if p.requires_grad:
                if i < len(ema_shadow):
                    p.data.copy_(ema_shadow[i])
                    applied += 1
                    i += 1
                else:
                    print(f"  [Warning] EMA shadow list too short at param {i}")
                    break
        print(f"[ERDM DataSpace Loading] Applied {applied} EMA weights to UNet")
    else:
        print("[ERDM DataSpace Loading] No EMA weights found")

    # ---- Create EDMRolling and EDMPrecondWrapper ----
    edm = EDMRolling(
        sigma_min=sigma_min, sigma_max=sigma_max,
        rho=rho, sigma_data=sigma_data,
        P_mean=P_mean, P_std=P_std,
    )
    precond_wrapper = EDMPrecondWrapper(
        denoiser=unet,
        sigma_data=sigma_data,
    )

    # ---- Move to device, eval mode ----
    unet = unet.to(device).eval()
    edm = edm.to(device)
    precond_wrapper = precond_wrapper.to(device).eval()

    # Freeze
    for p in unet.parameters():
        p.requires_grad_(False)

    # ---- Data-space normalisation stats ----
    for k in ("mu_c", "sd_c", "mu_o", "sd_o"):
        if k not in ckpt:
            raise RuntimeError(f"Checkpoint missing '{k}'")
    mu_c = ckpt["mu_c"].to(device)
    sd_c = ckpt["sd_c"].to(device)
    mu_o = ckpt["mu_o"].to(device)
    sd_o = ckpt["sd_o"].to(device)
    print(f"[ERDM DataSpace Loading] Stats loaded: mu_c shape={tuple(mu_c.shape)}, "
          f"mu_o shape={tuple(mu_o.shape)}")

    bundle = ERDMDataSpaceBundle(
        unet=unet, edm=edm, precond_wrapper=precond_wrapper,
        mu_c=mu_c, sd_c=sd_c, mu_o=mu_o, sd_o=sd_o,
        target_field=target_field, emb_dim=emb_dim,
    )
    print(f"[ERDM DataSpace Loading] Complete!\n")
    return bundle


# ---------------------------------------------------------------------------
# Heun reverse chain (data space)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _erdm_heun_reverse_chain(
    bundle: ERDMDataSpaceBundle,
    x_start: Tensor,     # [B, 1, W, X] -- initial noisy state
    cond_base: Tensor,   # [B, 2, W, X] -- normalised conditioning (prescribed + init)
    *,
    n_cln: int,
    N_steps: int = 32,
) -> Tensor:
    """2nd-order Heun ODE sampler with per-frame noise conditioning.

    At each Heun step, the per-frame c_noise channel is recomputed from
    the current sigma schedule and appended to the conditioning before
    calling the precond wrapper. This gives the UNet explicit knowledge
    of each frame's noise level.

    Args:
        bundle: ERDMDataSpaceBundle.
        x_start: Initial window state [B,1,W,X]. First n_cln frames are clean prefix.
        cond_base: Normalised conditioning [B,2,W,X] (prescribed + init).
        n_cln: Number of clean prefix frames to pin.
        N_steps: Number of Heun steps.

    Returns:
        Denoised x: [B, 1, W, X].
    """
    device = x_start.device
    B, C, W, X = x_start.shape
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

        # Global FiLM embedding (coarse)
        diff_emb = _build_sigma_time_embeddings(sigma_i.mean(dim=1), emb_dim)

        # Per-frame noise channel (fine-grained)
        noise_ch_i = _make_per_frame_noise_channel(sigma_i, W, X)  # [B,1,W,X]
        cond_i = torch.cat([cond_base, noise_ch_i], dim=1)         # [B,3,W,X]

        # ---- Predictor (Euler) ----
        D_i = bundle.precond_wrapper(x, cond_i, sigma_i, diff_emb)
        d_1 = (x - D_i) / sigma_i_exp
        z_hat = x + (sigma_next_exp - sigma_i_exp) * d_1

        # ---- Corrector (Heun) ----
        if t_next < 1.0:
            diff_emb_next = _build_sigma_time_embeddings(sigma_next.mean(dim=1), emb_dim)
            noise_ch_next = _make_per_frame_noise_channel(sigma_next, W, X)
            cond_next = torch.cat([cond_base, noise_ch_next], dim=1)

            D_hat = bundle.precond_wrapper(z_hat, cond_next, sigma_next, diff_emb_next)
            d_2 = (z_hat - D_hat) / sigma_next_exp
            x = x + (sigma_next_exp - sigma_i_exp) * (d_1 + d_2) / 2.0
        else:
            x = z_hat

        # Pin clean prefix
        if n_cln > 0:
            x[:, :, :n_cln, :] = x_start[:, :, :n_cln, :]

    return x


# ---------------------------------------------------------------------------
# Rolling one-step
# ---------------------------------------------------------------------------

@torch.no_grad()
def erdm_rolling_denoise_one_step(
    bundle: ERDMDataSpaceBundle,
    x0: Tensor,           # [B, 1, W, X] -- current denoised window
    cond_win_next: Tensor, # [B, 2, W, X] -- normalised conditioning for NEXT window
    *,
    n_cln: int,
    N_steps: int = 32,
) -> Tuple[Tensor, Tensor]:
    """Perform one rolling diffusion step: shift, noise last slot, denoise.

    1. Shift window: drop oldest frame, append zero placeholder.
    2. Add fresh noise ONLY to the new last slot at sigma_max.
       Carried-over frames retain natural residual noise from previous Heun chain.
    3. Run Heun reverse chain with per-frame noise channel.
    4. Return denoised window and the newly emitted frame.

    Returns:
        x0_next: [B, 1, W, X] -- denoised window after this step.
        new_frame: [B, 1, X] -- the newly emitted frame (at position n_cln).
    """
    B, C, W, X = x0.shape
    device = x0.device

    x_shifted = torch.cat([
    x0[:, :, 1:, :],
    torch.zeros(B, C, 1, X, device=device, dtype=x0.dtype),
], dim=2)

    x1 = x_shifted.clone()

    sigma_init = _per_frame_sigma(0.0, W, n_cln, bundle.edm, B, device)

    # only the new final slot gets fresh noise
    x1[:, :, -1, :] = x1[:, :, -1, :] + sigma_init[:, -1].view(B, 1, 1) * torch.randn(
        B, C, X, device=device, dtype=x0.dtype
    )

    if n_cln > 0:
        x1[:, :, :n_cln, :] = x0[:, :, 1:1 + n_cln, :]

    # Run Heun reverse chain (per-frame noise channel added internally)
    x0_next = _erdm_heun_reverse_chain(
        bundle,
        x_start=x1,
        cond_base=cond_win_next,
        n_cln=n_cln,
        N_steps=N_steps,
    )

    # Extract newly emitted frame
    new_frame = x0_next[:, :, n_cln-1, :]  # [B, 1, X]
    return x0_next, new_frame


# ---------------------------------------------------------------------------
# Full conditional rolling sample
# ---------------------------------------------------------------------------

@torch.no_grad()
def erdm_rolling_sample(
    bundle: ERDMDataSpaceBundle,
    prescribed_full: Tensor,   # [B, 1, T, X] raw prescribed field
    init_full: Tensor,         # [B, 1, T, X] raw init field
    x0_init: Tensor,           # [B, 1, W, X] already-normalised initial window
    *,
    roll_steps: int,
    n_cln: int,
    num_frames: int,
    N_steps: int = 32,
    verbose: bool = True,
) -> Tensor:
    """Autoregressive ERDM rollout with Heun sampler in data space.

    Args:
        bundle: ERDMDataSpaceBundle from load_erdm_dataspace().
        prescribed_full: Raw prescribed field [B, 1, T, X].
        init_full: Raw initial condition field [B, 1, T, X].
        x0_init: Already-normalised initial window [B, 1, W, X].
                 First n_cln frames are clean prefix.
        roll_steps: Window size W (must match x0_init.shape[2]).
        n_cln: Number of clean prefix frames.
        num_frames: Number of new frames to generate autoregressively.
        N_steps: Number of Heun steps per reverse chain.
        verbose: Print progress.

    Returns:
        x_out: Output in physical units [B, 1, n_cln + num_frames, X].
    """
    device = next(bundle.unet.parameters()).device
    prescribed_full = prescribed_full.to(device)
    init_full = init_full.to(device)
    x0_init = x0_init.to(device)

    B, _, T, X = prescribed_full.shape
    W = int(roll_steps)
    if x0_init.shape[2] != W:
        raise ValueError(f"x0_init temporal dim {x0_init.shape[2]} != roll_steps {W}")

    # ---- Normalise conditioning (full trajectory, once) ----
    mu_c = bundle.mu_c.to(device)
    sd_c = bundle.sd_c.to(device)
    presc_norm = (prescribed_full - mu_c[:, 0:1]) / (sd_c[:, 0:1] + 1e-12)
    init_norm = (init_full - mu_c[:, 1:2]) / (sd_c[:, 1:2] + 1e-12)

#     # ---- Use x0_init directly as initial window (already normalised) ----
    x0 = x0_init.clone()
    x_prefix = x0[:, :, :n_cln, :]  # [B, 1, n_cln, X] — exact IC for output

    ##### Noise initial window + denoise (match training distribution) #####
#     x0 = x0_init.clone()
#     sigma_init = _per_frame_sigma(0.0, W, n_cln, bundle.edm, B, device)  # [B, W]
#     sigma_init_exp = sigma_init.view(B, 1, W, 1)
#     x0 = x0 + sigma_init_exp * torch.randn_like(x0)

    # Pin clean prefix (no noise on IC frames)
    if n_cln > 0:
        x0[:, :, :n_cln, :] = x0_init[:, :, :n_cln, :]
    ##### #####

    # ---- Autoregressive rollout ----
    frames: List[Tensor] = [x_prefix]
    t_start = n_cln
    hist1 = [x0]

    for k in range(num_frames):

        if verbose:
            print(f"[ERDM DataSpace] Frame {k + 1}/{num_frames}")

        # Compute window position for conditioning
        # After shift, window covers [t_start - n_cln + 1, ..., t_start - n_cln + W]
        # Conditioning should align with the post-shift window
        t0_cond = max(0, min(t_start - n_cln + 1, T - W))

        # Slice conditioning window
        presc_win = presc_norm[:, :, t0_cond:t0_cond + W, :]  # [B, 1, W, X]
        init_win = init_norm[:, :, t0_cond:t0_cond + W, :]    # [B, 1, W, X]
        cond_win = torch.cat([presc_win, init_win], dim=1)     # [B, 2, W, X]

        x0, new_frame = erdm_rolling_denoise_one_step(
            bundle,
            x0=x0,
            cond_win_next=cond_win,
            n_cln=n_cln,
            N_steps=N_steps,
        )
        hist1.append(x0)

        frames.append(new_frame.unsqueeze(2))  # [B, 1, 1, X]
        t_start += 1

    # ---- Concatenate and denormalise ----
    x_samples = torch.cat(frames, dim=2)  # [B, 1, n_cln + num_frames, X]
    x_out = x_samples * bundle.sd_o.to(device) + bundle.mu_o.to(device)

    return x_out, hist1


# ---------------------------------------------------------------------------
# Helper: slice W frames from trajectory buffer, pad if needed
# ---------------------------------------------------------------------------

def _slice_window_from_buffer(
    x_traj: Tensor,     # [B, C, T, X]
    n_valid: int,        # number of valid (generated) frames
    t0: int,             # start index of window
    W: int,              # window size
) -> Tensor:
    """Slice [t0, t0+W) from x_traj; replicate last valid frame for any overshoot."""
    end = t0 + W
    if end <= n_valid:
        return x_traj[:, :, t0:end, :]
    # Partial overlap + padding
    avail = x_traj[:, :, t0:n_valid, :]          # [B, C, n_valid-t0, X]
    pad_len = end - n_valid
    pad = x_traj[:, :, n_valid - 1:n_valid, :].expand(-1, -1, pad_len, -1)
    return torch.cat([avail, pad], dim=2)


# ---------------------------------------------------------------------------
# Helper: cross-field normalisation conversion
# ---------------------------------------------------------------------------

def _convert_target_to_prescribed(
    D_theta: Tensor,       # [B, 1, W, X] in source target-normalised space
    mu_o_src: Tensor,      # source target stats
    sd_o_src: Tensor,
    mu_c_dst: Tensor,      # destination conditioning stats [1,2,1,1]
    sd_c_dst: Tensor,
) -> Tensor:
    """Convert a denoised estimate from target-normalised space to prescribed
    conditioning space for the other field.

    Pipeline: denorm to physical -> re-norm as prescribed (channel 0 of cond).
    """
    x_physical = D_theta * sd_o_src + mu_o_src
    presc_norm = (x_physical - mu_c_dst[:, 0:1]) / (sd_c_dst[:, 0:1] + 1e-12)
    return presc_norm


# ---------------------------------------------------------------------------
# Joint PoE rolling sample (Jacobi-style)
# ---------------------------------------------------------------------------

@torch.no_grad()
def erdm_joint_rolling_sample_jacobi_poe(
    bundle_u: ERDMDataSpaceBundle,
    bundle_v: ERDMDataSpaceBundle,
    init_u_full: Tensor,       # [B, 1, T, X] raw init field for U
    init_v_full: Tensor,       # [B, 1, T, X] raw init field for V
    x0_init_u: Tensor,         # [B, 1, W, X] normalised initial window for U
    x0_init_v: Tensor,         # [B, 1, W, X] normalised initial window for V
    *,
    roll_steps: int,
    n_cln: int,
    num_frames: int,
    N_steps: int = 32,
    n_jacobi_inner: int = 1,
    verbose: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Jacobi-coupled ERDM rolling sampler for joint (U, V) generation.

    Two separately trained data-space ERDM models are composed at inference
    via Jacobi alternation.  At each rolling step, the denoised estimate from
    one field is converted to physical units, then re-normalised as the
    prescribed conditioning for the other field.

    Args:
        bundle_u: ERDMDataSpaceBundle for the U|V model.
        bundle_v: ERDMDataSpaceBundle for the V|U model.
        init_u_full: Raw initial-condition trajectory for U [B, 1, T, X].
        init_v_full: Raw initial-condition trajectory for V [B, 1, T, X].
        x0_init_u: Already-normalised initial window for U [B, 1, W, X].
        x0_init_v: Already-normalised initial window for V [B, 1, W, X].
        roll_steps: Window size W.
        n_cln: Number of clean-prefix frames.
        num_frames: Number of new frames to generate autoregressively.
        N_steps: Heun integration steps per reverse chain.
        n_jacobi_inner: Inner Jacobi iterations per rolling step (default 1).
        verbose: Print progress.

    Returns:
        x_u: Reconstructed U in physical units [B, 1, n_cln + num_frames, X].
        x_v: Reconstructed V in physical units [B, 1, n_cln + num_frames, X].
    """
    # ---- device checks ----
    device_u = next(bundle_u.unet.parameters()).device
    device_v = next(bundle_v.unet.parameters()).device
    if device_u != device_v:
        raise ValueError(
            f"bundle_u on {device_u} but bundle_v on {device_v}; "
            "move both to the same device."
        )
    device = device_u

    init_u_full = init_u_full.to(device)
    init_v_full = init_v_full.to(device)
    x0_init_u = x0_init_u.to(device)
    x0_init_v = x0_init_v.to(device)

    B, _, T, X = init_u_full.shape
    W = int(roll_steps)

    if x0_init_u.shape[2] != W or x0_init_v.shape[2] != W:
        raise ValueError(
            f"x0_init temporal dim must equal roll_steps={W}; "
            f"got U={x0_init_u.shape[2]}, V={x0_init_v.shape[2]}"
        )

    # ---- Normalise init fields (full trajectory, once) ----
    mu_c_u, sd_c_u = bundle_u.mu_c.to(device), bundle_u.sd_c.to(device)
    mu_c_v, sd_c_v = bundle_v.mu_c.to(device), bundle_v.sd_c.to(device)
    mu_o_u, sd_o_u = bundle_u.mu_o.to(device), bundle_u.sd_o.to(device)
    mu_o_v, sd_o_v = bundle_v.mu_o.to(device), bundle_v.sd_o.to(device)

    init_u_norm = (init_u_full - mu_c_u[:, 1:2]) / (sd_c_u[:, 1:2] + 1e-12)
    init_v_norm = (init_v_full - mu_c_v[:, 1:2]) / (sd_c_v[:, 1:2] + 1e-12)

    # ---- Trajectory buffers for cross-field conditioning ----
    T_buf = W + num_frames
    x_traj_u = torch.zeros(B, 1, T_buf, X, device=device, dtype=x0_init_u.dtype)
    x_traj_v = torch.zeros(B, 1, T_buf, X, device=device, dtype=x0_init_v.dtype)
    x_traj_u[:, :, :W, :] = x0_init_u
    x_traj_v[:, :, :W, :] = x0_init_v
    n_valid = W

    # ---- Initialize rolling windows ----
    x_win_u = x0_init_u.clone()
    x_win_v = x0_init_v.clone()

    frames_u: List[Tensor] = [x_win_u[:, :, :n_cln, :]]
    frames_v: List[Tensor] = [x_win_v[:, :, :n_cln, :]]

    t_start = n_cln

    # ---- Autoregressive rollout with Jacobi coupling ----
    for k in range(num_frames):
        if verbose:
            print(f"[ERDM DataSpace Joint] Frame {k + 1}/{num_frames}")

        # Window positions
        t0_curr = max(0, min(t_start - n_cln, T - W))
        t0_next = min(t0_curr + 1, T - W)

        # Slice init windows at post-shift position
        init_u_win = init_u_norm[:, :, t0_next:t0_next + W, :]
        init_v_win = init_v_norm[:, :, t0_next:t0_next + W, :]

        # Slice prescribed from trajectory buffers (other field's normalised target)
        # and convert to prescribed conditioning space
        x_traj_v_win = _slice_window_from_buffer(x_traj_v, n_valid, t0_next, W)
        presc_for_u = _convert_target_to_prescribed(
            x_traj_v_win, mu_o_v, sd_o_v, mu_c_u, sd_c_u
        )
        x_traj_u_win = _slice_window_from_buffer(x_traj_u, n_valid, t0_next, W)
        presc_for_v = _convert_target_to_prescribed(
            x_traj_u_win, mu_o_u, sd_o_u, mu_c_v, sd_c_v
        )

        # Build conditioning
        cond_u = torch.cat([presc_for_u, init_u_win], dim=1)  # [B, 2, W, X]
        cond_v = torch.cat([presc_for_v, init_v_win], dim=1)  # [B, 2, W, X]

        # Shift windows: drop oldest frame, append noise at sigma_max
        x_noise_u = torch.randn(B, 1, 1, X, device=device) * bundle_u.edm.sigma_max
        x_noise_v = torch.randn(B, 1, 1, X, device=device) * bundle_v.edm.sigma_max
        x1_u = torch.cat([x_win_u[:, :, 1:, :], x_noise_u], dim=2)
        x1_v = torch.cat([x_win_v[:, :, 1:, :], x_noise_v], dim=2)

        # ---- Inner Jacobi iterations ----
        for j_inner in range(n_jacobi_inner):
            x_win_u = _erdm_heun_reverse_chain(
                bundle_u, x_start=x1_u, cond_win=cond_u,
                n_cln=n_cln, N_steps=N_steps,
            )
            x_win_v = _erdm_heun_reverse_chain(
                bundle_v, x_start=x1_v, cond_win=cond_v,
                n_cln=n_cln, N_steps=N_steps,
            )

            # Rebuild conditioning from updated windows for inner iterations
            if j_inner < n_jacobi_inner - 1:
                presc_for_u = _convert_target_to_prescribed(
                    x_win_v, mu_o_v, sd_o_v, mu_c_u, sd_c_u
                )
                presc_for_v = _convert_target_to_prescribed(
                    x_win_u, mu_o_u, sd_o_u, mu_c_v, sd_c_v
                )
                cond_u = torch.cat([presc_for_u, init_u_win], dim=1)
                cond_v = torch.cat([presc_for_v, init_v_win], dim=1)

        # ---- Emit new frames and update trajectory buffers ----
        new_u = x_win_u[:, :, n_cln, :]  # [B, 1, X]
        new_v = x_win_v[:, :, n_cln, :]

        frames_u.append(new_u.unsqueeze(2))
        frames_v.append(new_v.unsqueeze(2))

        x_traj_u[:, :, n_valid, :] = new_u
        x_traj_v[:, :, n_valid, :] = new_v
        n_valid += 1
        t_start += 1

    # ---- Concatenate and denormalise ----
    x_samples_u = torch.cat(frames_u, dim=2)  # [B, 1, n_cln + num_frames, X]
    x_samples_v = torch.cat(frames_v, dim=2)

    x_u = x_samples_u * sd_o_u + mu_o_u
    x_v = x_samples_v * sd_o_v + mu_o_v

    return x_u, x_v


# ---------------------------------------------------------------------------
# Coupled Heun reverse chain (per-step conditioning refinement)
# ---------------------------------------------------------------------------

_SPLITTING_MODES = {"jacobi", "lie", "strang"}


def _resolve_splitting_mode(
    splitting_mode: Optional[str],
    gauss_seidel: bool,
) -> str:
    """Resolve sampler splitting mode, preserving the legacy gauss_seidel flag."""
    if splitting_mode is None:
        return "lie" if gauss_seidel else "jacobi"

    mode = splitting_mode.lower()
    if mode not in _SPLITTING_MODES:
        raise ValueError(
            f"splitting_mode must be one of {sorted(_SPLITTING_MODES)}; "
            f"got {splitting_mode!r}."
        )
    return mode


@torch.no_grad()
def _erdm_heun_update_dataspace_field(
    bundle: ERDMDataSpaceBundle,
    x_target: Tensor,       # [B, 1, W, X] target-normalised current state
    presc_norm: Tensor,     # [B, 1, W, X] prescribed channel in bundle cond space
    init_win: Tensor,       # [B, 1, W, X] init channel in bundle cond space
    x_pin: Tensor,          # [B, 1, W, X] clean-prefix source to pin
    *,
    t_i: float,
    t_next: float,
    n_cln: int,
) -> Tuple[Tensor, Tensor]:
    """Advance one data-space field over one Heun sub-step."""
    device = x_target.device
    B, _, W, X = x_target.shape

    sigma_i = _per_frame_sigma(t_i, W, n_cln, bundle.edm, B, device)
    sigma_next = _per_frame_sigma(t_next, W, n_cln, bundle.edm, B, device)
    sigma_i_exp = sigma_i.view(B, 1, W, 1)
    sigma_next_exp = sigma_next.view(B, 1, W, 1)

    noise_ch_i = _make_per_frame_noise_channel(sigma_i, W, X)
    cond_i = torch.cat([presc_norm, init_win, noise_ch_i], dim=1)
    emb_i = _build_sigma_time_embeddings(sigma_i.mean(dim=1), bundle.emb_dim)

    D_i = bundle.precond_wrapper(x_target, cond_i, sigma_i, emb_i)
    d1 = (x_target - D_i) / sigma_i_exp
    x_hat = x_target + (sigma_next_exp - sigma_i_exp) * d1

    if t_next < 1.0:
        emb_next = _build_sigma_time_embeddings(sigma_next.mean(dim=1), bundle.emb_dim)
        noise_ch_next = _make_per_frame_noise_channel(sigma_next, W, X)
        cond_next = torch.cat([presc_norm, init_win, noise_ch_next], dim=1)
        D_hat = bundle.precond_wrapper(x_hat, cond_next, sigma_next, emb_next)
        d2 = (x_hat - D_hat) / sigma_next_exp
        x_next = x_target + (sigma_next_exp - sigma_i_exp) * (d1 + d2) / 2.0
        D_next = D_hat
    else:
        x_next = x_hat
        D_next = D_i

    if n_cln > 0:
        x_next[:, :, :n_cln, :] = x_pin[:, :, :n_cln, :]

    return x_next, D_next

"""
Fixed coupled ERDM joint sampler for 1D data space ([B, 1, T, X] tensors).

Drop-in replacements for the following functions in your inference module:

    _erdm_coupled_heun_reverse_chain      (SIGNATURE CHANGED — see below)
    erdm_joint_rolling_sample_coupled_poe (behavior changed)

New helpers (add alongside):

    _validate_n_cln
    _apply_shifted_sigma_initial_noise
    _slice_window_from_full

Unchanged dependencies reused from your module:

    _per_frame_sigma, _make_per_frame_noise_channel,
    _build_sigma_time_embeddings, _erdm_heun_update_dataspace_field,
    _convert_target_to_prescribed, _slice_window_from_buffer,
    _resolve_splitting_mode, ERDMDataSpaceBundle

This ports the 2D (MTC) algorithm fixes:
  Edit 0: the coupled chain returns the running DENOISED estimates
          (target-normalized) alongside the raw window states.
  Edit 1: conditioning windows are sized W + num_frames and never clamped;
          overshoot past the stored trajectory is replicate-padded.
  Edit 2: bootstrap re-noises from the denoised estimate each iteration
          (previously noise was applied once, outside the loop).
  Edit 3: buffer-aligned prescribed slicing (t0_buf) + rolling window is
          initialized from the clean composite (carried prefix + denoised
          tail) with schedule-aligned shifted-sigma noise.
  Edit 4: n_boot_roll re-noises from the denoised estimate at the advertised
          sigma levels (previously fed clean windows at t=0 sigmas).
  Edit 5: full-window denoised write-back into the trajectory buffer each
          rolling step; the newly entered slot relaxes toward a linear
          extrapolation prior instead of the zero placeholder.

SIGNATURE CHANGE on the chain: the cross-estimate arguments are now the
TARGET-NORMALIZED running estimates of each field (est_u_init, est_v_init),
not prescribed-space tensors. Conversion to each model's prescribed space
happens inside the chain, every step, from the freshest estimate. Update any
other call sites accordingly (the interleaved sampler has its own chain and
is unaffected).
"""

from typing import List, Optional, Tuple

import math

import torch
from torch import Tensor

# from your_module import (
#     ERDMDataSpaceBundle,
#     _per_frame_sigma,
#     _make_per_frame_noise_channel,
#     _build_sigma_time_embeddings,
#     _erdm_heun_update_dataspace_field,
#     _convert_target_to_prescribed,
#     _slice_window_from_buffer,
#     _resolve_splitting_mode,
# )


# ---------------------------------------------------------------------------
# New helpers
# ---------------------------------------------------------------------------

def _validate_n_cln(n_cln: int, W: int) -> None:
    if n_cln < 1:
        raise ValueError(f"n_cln must be >= 1 for rolling inference; got {n_cln}")
    if n_cln >= W:
        raise ValueError(f"n_cln={n_cln} must be < roll_steps={W}")


def _apply_shifted_sigma_initial_noise(
    x0: Tensor,              # [B, 1, W, X] clean normalized window
    *,
    edm,
    n_cln: int,
) -> Tensor:
    """Noise an initial pre-shift rolling window in schedule-aligned form.

    The rolling step shifts the window left before the Heun chain, so
    pre-shift frame ``j`` must carry the noise level Heun will assign to
    post-shift frame ``j - 1``. The clean prefix is left exact.
    """
    B, _C, W, _X = x0.shape
    sigma_init = _per_frame_sigma(0.0, W, n_cln, edm, B, x0.device)   # [B, W]
    shifted_sigma = torch.zeros_like(sigma_init)
    if W > 1:
        shifted_sigma[:, 1:] = sigma_init[:, :-1]
    out = x0 + shifted_sigma.view(B, 1, W, 1) * torch.randn_like(x0)
    if n_cln > 0:
        out[:, :, :n_cln, :] = x0[:, :, :n_cln, :]
    return out


def _slice_window_from_full(
    x_full: Tensor,          # [B, C, T, X]
    t0: int,
    W: int,
) -> Tensor:
    """Slice [t0, t0+W); replicate the last frame if the window overshoots T."""
    end = int(t0) + int(W)
    if end <= x_full.shape[2]:
        return x_full[:, :, t0:end, :]
    avail = x_full[:, :, t0:, :]
    pad_len = end - x_full.shape[2]
    pad = x_full[:, :, -1:, :].expand(-1, -1, pad_len, -1)
    return torch.cat([avail, pad], dim=2)


# ---------------------------------------------------------------------------
# Coupled Heun reverse chain (Edit 0: returns running denoised estimates)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _erdm_coupled_heun_reverse_chain(
    bundle_u,
    bundle_v,
    x_start_u: Tensor,       # [B, 1, W, X] noisy U window
    x_start_v: Tensor,       # [B, 1, W, X] noisy V window
    init_u_win: Tensor,      # [B, 1, W, X] normalized init cond for U
    init_v_win: Tensor,      # [B, 1, W, X] normalized init cond for V
    est_u_init: Tensor,      # [B, 1, W, X] TARGET-normalized running U estimate
    est_v_init: Tensor,      # [B, 1, W, X] TARGET-normalized running V estimate
    *,
    n_cln: int,
    N_steps: int = 32,
    gauss_seidel: bool = False,
    lambda_heun: float = 1.0,
    cross_update_start_frac: float = 0.0,
    splitting_mode: Optional[str] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Coupled Heun sampler; returns (x_u, x_v, est_u, est_v).

    ``est_u`` / ``est_v`` are the relaxed running denoised estimates in each
    field's TARGET-normalized space — use these (not the raw x windows, whose
    tail slots retain residual schedule noise) for buffer write-back and for
    re-noising in bootstrap loops.
    """
    device = x_start_u.device
    B, _, W, _X = x_start_u.shape
    mode = _resolve_splitting_mode(splitting_mode, gauss_seidel)

    mu_o_u, sd_o_u = bundle_u.mu_o.to(device), bundle_u.sd_o.to(device)
    mu_o_v, sd_o_v = bundle_v.mu_o.to(device), bundle_v.sd_o.to(device)
    mu_c_u, sd_c_u = bundle_u.mu_c.to(device), bundle_u.sd_c.to(device)
    mu_c_v, sd_c_v = bundle_v.mu_c.to(device), bundle_v.sd_c.to(device)

    x_u = x_start_u.clone()
    x_v = x_start_v.clone()
    est_u = est_u_init
    est_v = est_v_init

    lam = float(lambda_heun)
    if not math.isfinite(lam):
        raise ValueError(f"lambda_heun must be finite; got {lambda_heun}")
    t_globals = torch.linspace(0.0, 1.0, int(N_steps) + 1)
    update_start = int(float(cross_update_start_frac) * int(N_steps))

    for i in range(int(N_steps)):
        t_i = t_globals[i].item()
        t_next = t_globals[i + 1].item()
        t_mid = 0.5 * (t_i + t_next)

        est_u_old = est_u
        est_v_old = est_v

        # Prescribed conditioning rebuilt from the freshest estimates.
        presc_for_u = _convert_target_to_prescribed(
            est_v_old, mu_o_v, sd_o_v, mu_c_u, sd_c_u
        )
        presc_for_v = _convert_target_to_prescribed(
            est_u_old, mu_o_u, sd_o_u, mu_c_v, sd_c_v
        )

        if mode == "jacobi":
            x_u, D_u_new = _erdm_heun_update_dataspace_field(
                bundle_u, x_u, presc_for_u, init_u_win, x_start_u,
                t_i=t_i, t_next=t_next, n_cln=n_cln,
            )
            x_v, D_v_new = _erdm_heun_update_dataspace_field(
                bundle_v, x_v, presc_for_v, init_v_win, x_start_v,
                t_i=t_i, t_next=t_next, n_cln=n_cln,
            )
        elif mode == "lie":
            x_u, D_u_new = _erdm_heun_update_dataspace_field(
                bundle_u, x_u, presc_for_u, init_u_win, x_start_u,
                t_i=t_i, t_next=t_next, n_cln=n_cln,
            )
            presc_v_step = _convert_target_to_prescribed(
                D_u_new, mu_o_u, sd_o_u, mu_c_v, sd_c_v
            )
            x_v, D_v_new = _erdm_heun_update_dataspace_field(
                bundle_v, x_v, presc_v_step, init_v_win, x_start_v,
                t_i=t_i, t_next=t_next, n_cln=n_cln,
            )
        else:  # strang: U half, V full, U half
            x_u, D_u_half = _erdm_heun_update_dataspace_field(
                bundle_u, x_u, presc_for_u, init_u_win, x_start_u,
                t_i=t_i, t_next=t_mid, n_cln=n_cln,
            )
            presc_v_step = _convert_target_to_prescribed(
                D_u_half, mu_o_u, sd_o_u, mu_c_v, sd_c_v
            )
            x_v, D_v_new = _erdm_heun_update_dataspace_field(
                bundle_v, x_v, presc_v_step, init_v_win, x_start_v,
                t_i=t_i, t_next=t_next, n_cln=n_cln,
            )
            presc_u_step = _convert_target_to_prescribed(
                D_v_new, mu_o_v, sd_o_v, mu_c_u, sd_c_u
            )
            x_u, D_u_new = _erdm_heun_update_dataspace_field(
                bundle_u, x_u, presc_u_step, init_u_win, x_start_u,
                t_i=t_mid, t_next=t_next, n_cln=n_cln,
            )

        # Relaxed running-estimate update in TARGET space (Edit 0).
        if i >= update_start:
            if lam < 1.0:
                est_u = lam * D_u_new + (1.0 - lam) * est_u_old
                est_v = lam * D_v_new + (1.0 - lam) * est_v_old
            else:
                est_u = D_u_new
                est_v = D_v_new

    return x_u, x_v, est_u, est_v


# ---------------------------------------------------------------------------
# Joint rolling sampler (Edits 1-5)
# ---------------------------------------------------------------------------

@torch.no_grad()
def erdm_joint_rolling_sample_coupled(
    bundle_u,
    bundle_v,
    init_u_full: Tensor,     # [B, 1, T, X] raw init field for U
    init_v_full: Tensor,     # [B, 1, T, X] raw init field for V
    x0_init_u: Tensor,       # [B, 1, W, X] normalized initial U window
    x0_init_v: Tensor,       # [B, 1, W, X] normalized initial V window
    *,
    roll_steps: int,
    n_cln: int,
    num_frames: int,
    N_steps: int = 32,
    gauss_seidel: bool = False,
    splitting_mode: Optional[str] = None,
    lambda_heun: float = 1.0,
    lambda_heun_min: Optional[float] = None,
    lambda_roll: float = 1.0,
    cross_update_start_frac: float = 0.0,
    n_boot: int = 0,
    n_boot_roll: int = 0,
    noise_initial_window: bool = True,
    verbose: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Fixed joint ERDM rolling sampler (matches the 2D MTC algorithm).

    lambda_roll semantics: blend weight of the model's denoised tail estimate
    against a LINEAR-EXTRAPOLATION prior for the newly entered buffer slot
    (1.0 = pure model estimate). It no longer blends against zero.
    """
    resolved_mode = _resolve_splitting_mode(splitting_mode, gauss_seidel)

    device_u = next(bundle_u.unet.parameters()).device
    device_v = next(bundle_v.unet.parameters()).device
    if device_u != device_v:
        raise ValueError(
            f"bundle_u on {device_u} but bundle_v on {device_v}; "
            "move both to the same device."
        )
    device = device_u

    init_u_full = init_u_full.to(device)
    init_v_full = init_v_full.to(device)
    x0_init_u = x0_init_u.to(device)
    x0_init_v = x0_init_v.to(device)

    B, _, _T, X = init_u_full.shape
    W = int(roll_steps)
    _validate_n_cln(int(n_cln), W)
    if x0_init_u.shape[2] != W or x0_init_v.shape[2] != W:
        raise ValueError(
            f"x0_init temporal dim must equal roll_steps={W}; "
            f"got U={x0_init_u.shape[2]}, V={x0_init_v.shape[2]}"
        )

    lam_max = float(lambda_heun)
    lam_min = None if lambda_heun_min is None else float(lambda_heun_min)

    def _lambda_heun_for_frame(frame_index: int) -> float:
        if lam_min is None:
            return lam_max
        denom = max(int(num_frames) - 1, 1)
        frac = min(max(int(frame_index), 0), denom) / denom
        return lam_min + (lam_max - lam_min) * frac

    # ---- Normalize init fields once ----
    mu_c_u, sd_c_u = bundle_u.mu_c.to(device), bundle_u.sd_c.to(device)
    mu_c_v, sd_c_v = bundle_v.mu_c.to(device), bundle_v.sd_c.to(device)
    mu_o_u, sd_o_u = bundle_u.mu_o.to(device), bundle_u.sd_o.to(device)
    mu_o_v, sd_o_v = bundle_v.mu_o.to(device), bundle_v.sd_o.to(device)

    init_u_norm = (init_u_full - mu_c_u[:, 1:2]) / (sd_c_u[:, 1:2] + 1e-12)
    init_v_norm = (init_v_full - mu_c_v[:, 1:2]) / (sd_c_v[:, 1:2] + 1e-12)

    # Edit 1: conditioning windows slide to t0 = num_frames and are never
    # clamped; _slice_window_from_full replicate-pads any overshoot past T.
    T_cond = W + int(num_frames)

    # ---- Trajectory buffers (TARGET-normalized denoised estimates) ----
    T_buf = W + int(num_frames)
    x_traj_u = torch.zeros(B, 1, T_buf, X, device=device, dtype=x0_init_u.dtype)
    x_traj_v = torch.zeros(B, 1, T_buf, X, device=device, dtype=x0_init_v.dtype)

    init_u_win_0 = _slice_window_from_full(init_u_norm, 0, W)
    init_v_win_0 = _slice_window_from_full(init_v_norm, 0, W)

    # ---- Bootstrap (Edit 2: re-noise from denoised estimate every iter) ----
    x_cond_u = x0_init_u.clone()
    x_cond_v = x0_init_v.clone()
    est_u0 = x_cond_u.clone()
    est_v0 = x_cond_v.clone()
    for i_boot in range(int(n_boot)):
        if verbose:
            print(f"[ERDM 1D Coupled] Bootstrap {i_boot + 1}/{n_boot}")
        sigma_init_u = _per_frame_sigma(0.0, W, n_cln, bundle_u.edm, B, device)
        sigma_init_v = _per_frame_sigma(0.0, W, n_cln, bundle_v.edm, B, device)
        x_boot_u = est_u0 + sigma_init_u.view(B, 1, W, 1) * torch.randn_like(est_u0)
        x_boot_v = est_v0 + sigma_init_v.view(B, 1, W, 1) * torch.randn_like(est_v0)
        x_boot_u[:, :, :n_cln, :] = x_cond_u[:, :, :n_cln, :]
        x_boot_v[:, :, :n_cln, :] = x_cond_v[:, :, :n_cln, :]
        x_cond_u, x_cond_v, est_u0, est_v0 = _erdm_coupled_heun_reverse_chain(
            bundle_u, bundle_v, x_boot_u, x_boot_v,
            init_u_win=init_u_win_0, init_v_win=init_v_win_0,
            est_u_init=est_u0, est_v_init=est_v0,
            n_cln=n_cln, N_steps=N_steps,
            gauss_seidel=gauss_seidel,
            lambda_heun=_lambda_heun_for_frame(0),
            cross_update_start_frac=cross_update_start_frac,
            splitting_mode=resolved_mode,
        )

    # Edit 3: clean composite (carried prefix + denoised tail) seeds both the
    # rolling window (with schedule-aligned noise) and the buffer.
    x_base_u = torch.cat([x_cond_u[:, :, :n_cln, :], est_u0[:, :, n_cln:, :]], dim=2)
    x_base_v = torch.cat([x_cond_v[:, :, :n_cln, :], est_v0[:, :, n_cln:, :]], dim=2)
    x_win_u = (
        _apply_shifted_sigma_initial_noise(x_base_u, edm=bundle_u.edm, n_cln=n_cln)
        if noise_initial_window else x_base_u.clone()
    )
    x_win_v = (
        _apply_shifted_sigma_initial_noise(x_base_v, edm=bundle_v.edm, n_cln=n_cln)
        if noise_initial_window else x_base_v.clone()
    )
    x_traj_u[:, :, :W, :] = x_base_u
    x_traj_v[:, :, :W, :] = x_base_v
    n_valid = W

    frames_u: List[Tensor] = [x0_init_u[:, :, :n_cln, :]]
    frames_v: List[Tensor] = [x0_init_v[:, :, :n_cln, :]]
    t_start = n_cln

    # ---- Rolling loop ----
    for k in range(int(num_frames)):
        if verbose:
            print(f"[ERDM 1D Coupled] Frame {k + 1}/{num_frames}")

        t0_cond = max(0, min(t_start - n_cln + 1, T_cond - W))
        t0_buf = n_valid - (W - 1)   # buffer index of window slot 0 (== t0_cond)

        init_u_win = _slice_window_from_full(init_u_norm, t0_cond, W)
        init_v_win = _slice_window_from_full(init_v_norm, t0_cond, W)

        # Cross estimates from the buffer, in TARGET space (Edit 3).
        est_u_win = _slice_window_from_buffer(x_traj_u, n_valid, t0_buf, W)
        est_v_win = _slice_window_from_buffer(x_traj_v, n_valid, t0_buf, W)

        # Shift; fresh noise only on the new final slot; pin carried prefix.
        x1_u = torch.cat([
            x_win_u[:, :, 1:, :],
            torch.zeros(B, 1, 1, X, device=device, dtype=x_win_u.dtype),
        ], dim=2)
        x1_v = torch.cat([
            x_win_v[:, :, 1:, :],
            torch.zeros(B, 1, 1, X, device=device, dtype=x_win_v.dtype),
        ], dim=2)
        sigma_roll_u = _per_frame_sigma(0.0, W, n_cln, bundle_u.edm, B, device)
        sigma_roll_v = _per_frame_sigma(0.0, W, n_cln, bundle_v.edm, B, device)
        x1_u[:, :, -1, :] = x1_u[:, :, -1, :] + sigma_roll_u[:, -1].view(B, 1, 1) * \
            torch.randn(B, 1, X, device=device, dtype=x_win_u.dtype)
        x1_v[:, :, -1, :] = x1_v[:, :, -1, :] + sigma_roll_v[:, -1].view(B, 1, 1) * \
            torch.randn(B, 1, X, device=device, dtype=x_win_v.dtype)
        x1_u[:, :, :n_cln, :] = x_win_u[:, :, 1:1 + n_cln, :]
        x1_v[:, :, :n_cln, :] = x_win_v[:, :, 1:1 + n_cln, :]

        x_win_u, x_win_v, D_win_u, D_win_v = _erdm_coupled_heun_reverse_chain(
            bundle_u, bundle_v, x1_u, x1_v,
            init_u_win=init_u_win, init_v_win=init_v_win,
            est_u_init=est_u_win, est_v_init=est_v_win,
            n_cln=n_cln, N_steps=N_steps,
            gauss_seidel=gauss_seidel,
            lambda_heun=_lambda_heun_for_frame(k),
            cross_update_start_frac=cross_update_start_frac,
            splitting_mode=resolved_mode,
        )

        # Edit 4: rolling bootstrap re-noises from the DENOISED estimate at
        # the advertised t=0 sigma levels; prefix pinned from the raw window.
        for j_boot in range(int(n_boot_roll)):
            if verbose:
                print(f"  Rolling bootstrap {j_boot + 1}/{n_boot_roll}")
            x_boot_u = D_win_u + sigma_roll_u.view(B, 1, W, 1) * torch.randn_like(D_win_u)
            x_boot_v = D_win_v + sigma_roll_v.view(B, 1, W, 1) * torch.randn_like(D_win_v)
            x_boot_u[:, :, :n_cln, :] = x_win_u[:, :, :n_cln, :]
            x_boot_v[:, :, :n_cln, :] = x_win_v[:, :, :n_cln, :]
            x_win_u, x_win_v, D_win_u, D_win_v = _erdm_coupled_heun_reverse_chain(
                bundle_u, bundle_v, x_boot_u, x_boot_v,
                init_u_win=init_u_win, init_v_win=init_v_win,
                est_u_init=D_win_u, est_v_init=D_win_v,
                n_cln=n_cln, N_steps=N_steps,
                gauss_seidel=gauss_seidel,
                lambda_heun=_lambda_heun_for_frame(k),
                cross_update_start_frac=cross_update_start_frac,
                splitting_mode=resolved_mode,
            )

        new_u = x_win_u[:, :, n_cln - 1, :]
        new_v = x_win_v[:, :, n_cln - 1, :]
        frames_u.append(new_u.unsqueeze(2))
        frames_v.append(new_v.unsqueeze(2))

        # Edit 5: denoised write-back with exact carried prefix.
        wb_u = D_win_u.clone()
        wb_v = D_win_v.clone()
        wb_u[:, :, :n_cln, :] = x_win_u[:, :, :n_cln, :]
        wb_v[:, :, :n_cln, :] = x_win_v[:, :, :n_cln, :]

        # Refresh every overlapped slot with its newest denoised estimate.
        x_traj_u[:, :, t0_buf:t0_buf + W - 1, :] = wb_u[:, :, :W - 1, :]
        x_traj_v[:, :, t0_buf:t0_buf + W - 1, :] = wb_v[:, :, :W - 1, :]

        # Newly entered slot: relax toward a linear-extrapolation prior.
        prior_u = 2.0 * x_traj_u[:, :, n_valid - 1, :] - x_traj_u[:, :, n_valid - 2, :]
        prior_v = 2.0 * x_traj_v[:, :, n_valid - 1, :] - x_traj_v[:, :, n_valid - 2, :]
        x_traj_u[:, :, n_valid, :] = (
            lambda_roll * wb_u[:, :, W - 1, :] + (1.0 - lambda_roll) * prior_u
        )
        x_traj_v[:, :, n_valid, :] = (
            lambda_roll * wb_v[:, :, W - 1, :] + (1.0 - lambda_roll) * prior_v
        )

        n_valid += 1
        t_start += 1

    x_samples_u = torch.cat(frames_u, dim=2)
    x_samples_v = torch.cat(frames_v, dim=2)
    return x_samples_u * sd_o_u + mu_o_u, x_samples_v * sd_o_v + mu_o_v

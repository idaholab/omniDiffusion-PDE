# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""
Data-space DDPM inference: conditional DDIM sampling and joint Jacobi PoE.

No autoencoder / latent-space machinery — operates directly in data space.
Designed for checkpoints from ``train_2D_DDPMDataSpace.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from compositionalDiff.models.unetAttn_gated_causal_simple import UNetDenoiser

# ------------------------------------------------------------------
# Bundle dataclass
# ------------------------------------------------------------------
@dataclass
class DDPMDataSpaceBundle:
    """Container holding all components needed for data-space DDPM inference."""

    unet: nn.Module             # trained UNet (EMA weights applied)
    alphas_cumprod: Tensor      # [S] noise schedule
    mu_c: Tensor                # [1,2,1,1] conditioning normalisation stats
    sd_c: Tensor                # [1,2,1,1]
    mu_o: Tensor                # [1,1,1,1] target normalisation stats
    sd_o: Tensor                # [1,1,1,1]
    target_field: str
    emb_dim: int = 128


# ------------------------------------------------------------------
# Time-embedding helper (identical to training script)
# ------------------------------------------------------------------
def _build_time_embeddings(
    t_idx: Tensor,
    emb_dim: int = 128,
    pde_idx: Optional[Tensor] = None,
    pde_emb_dim: Optional[int] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    device = t_idx.device
    half_dim = emb_dim // 2
    emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
    emb = t_idx[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    pde_emb = None
    if pde_idx is not None and pde_emb_dim is not None:
        half_dim_pde = pde_emb_dim // 2
        emb_pde = torch.log(torch.tensor(10000.0)) / (half_dim_pde - 1)
        emb_pde = torch.exp(torch.arange(half_dim_pde, device=device) * -emb_pde)
        emb_pde = pde_idx[:, None].float() * emb_pde[None, :]
        pde_emb = torch.cat([torch.sin(emb_pde), torch.cos(emb_pde)], dim=-1)

    return emb, pde_emb


# ------------------------------------------------------------------
# Loader
# ------------------------------------------------------------------
def _as_plain_mapping(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}


def _infer_unet_channels(state_dict: Mapping[str, Tensor]) -> Tuple[int, int, int]:
    """Infer input, output, and base channels from UNet convolution weights."""
    first_key = "unet.enc1.0.conv1.weight"
    out_key = "unet.out.weight"
    if first_key not in state_dict or out_key not in state_dict:
        missing = [key for key in (first_key, out_key) if key not in state_dict]
        raise KeyError(
            "Cannot infer UNet channels because checkpoint is missing "
            f"{missing}"
        )

    first_weight = state_dict[first_key]
    out_weight = state_dict[out_key]
    if first_weight.ndim < 2 or out_weight.ndim < 2:
        raise ValueError(
            "Unexpected UNet convolution weight shapes: "
            f"{first_key}={tuple(first_weight.shape)}, "
            f"{out_key}={tuple(out_weight.shape)}"
        )
    return int(first_weight.shape[1]), int(out_weight.shape[0]), int(first_weight.shape[0])


def _infer_blocks_per_stage(state_dict: Mapping[str, Tensor]) -> int:
    block_indices = set()
    pattern = re.compile(r"^unet\.enc1\.(\d+)\.")
    for key in state_dict:
        match = pattern.match(key)
        if match is not None:
            block_indices.add(int(match.group(1)))
    if not block_indices:
        raise KeyError("Cannot infer blocks_per_stage from checkpoint UNet weights")
    expected = set(range(max(block_indices) + 1))
    if block_indices != expected:
        raise ValueError(f"Non-contiguous enc1 block indices in checkpoint: {block_indices}")
    return len(block_indices)


def _resolve_unet_architecture(
    ckpt: Mapping[str, Any],
    state_dict: Mapping[str, Tensor],
) -> Tuple[Dict[str, Any], int]:
    """Resolve the causal UNet constructor from checkpoint metadata.

    Newer checkpoints store variable architecture choices in
    ``unet_arch_hparams``. Historical fixed training values are used only for
    fields that older checkpoints did not persist.
    """
    arch = _as_plain_mapping(ckpt.get("unet_arch_hparams"))
    lightning_hparams = _as_plain_mapping(ckpt.get("hyper_parameters"))

    inferred_c_in, inferred_c_out, inferred_c_base = _infer_unet_channels(state_dict)
    inferred_blocks = _infer_blocks_per_stage(state_dict)

    def resolve(name: str, fallback: Any) -> Any:
        if name in arch:
            return arch[name]
        if name in lightning_hparams:
            return lightning_hparams[name]
        return fallback

    causal_flag = arch.get("causal_temporal_attention")
    if causal_flag is False:
        raise ValueError(
            "Checkpoint metadata declares non-causal temporal attention, but "
            "this loader is for train_2D_DDPMDataSpace causal checkpoints."
        )

    transolver_stages = tuple(resolve("transolver_stages", ()))
    transolver_k = resolve("transolver_k", 128)
    if isinstance(transolver_k, (tuple, list)):
        transolver_k = tuple(int(value) for value in transolver_k)
    else:
        transolver_k = int(transolver_k)

    temporal_attn_stages = tuple(
        resolve(
            "temporal_attn_stages",
            ("enc1", "enc2", "enc3", "mid", "dec3", "dec2", "dec1"),
        )
    )
    channel_attn_stages = tuple(
        resolve(
            "channel_attn_stages",
            ("enc1", "enc2", "enc3", "mid", "dec3", "dec2", "dec1"),
        )
    )

    kwargs: Dict[str, Any] = {
        "c_in": int(resolve("c_in", inferred_c_in)),
        "c_out": int(resolve("c_out", inferred_c_out)),
        "c_base": int(resolve("c_base", inferred_c_base)),
        "ndim": int(resolve("ndim", 2)),
        "diff_emb_dim": int(resolve("diff_emb_dim", 128)),
        "pde_emb_dim": resolve("pde_emb_dim", None),
        "dropout": float(resolve("dropout", 0.05)),
        "attn_resolutions": tuple(int(v) for v in resolve("attn_resolutions", (2, 4, 8, 16))),
        "heads": int(resolve("heads", 8)),
        "dim_head": int(resolve("dim_head", 64)),
        "blocks_per_stage": int(resolve("blocks_per_stage", inferred_blocks)),
        "use_temporal_attn": bool(resolve("use_temporal_attn", True)),
        "temporal_attn_stages": temporal_attn_stages,
        "temporal_max_tokens": int(resolve("temporal_max_tokens", 8388608)),
        "use_channel_attn": bool(resolve("use_channel_attn", False)),
        "channel_attn_stages": channel_attn_stages,
        "channel_attn_heads": int(resolve("channel_attn_heads", 4)),
        "channel_attn_dim_head": int(resolve("channel_attn_dim_head", 32)),
        "transolver_stages": transolver_stages,
        "transolver_k": transolver_k,
        "transolver_slice_dim": int(resolve("transolver_slice_dim", 64)),
    }

    expected = {
        "c_in": inferred_c_in,
        "c_out": inferred_c_out,
        "c_base": inferred_c_base,
        "blocks_per_stage": inferred_blocks,
    }
    disagreements = {
        name: (kwargs[name], inferred)
        for name, inferred in expected.items()
        if kwargs[name] != inferred
    }
    if disagreements:
        raise ValueError(
            "Checkpoint UNet metadata disagrees with its weights: "
            f"{disagreements}"
        )

    pde_emb_dim = kwargs["pde_emb_dim"]
    if pde_emb_dim is not None:
        kwargs["pde_emb_dim"] = int(pde_emb_dim)
    return kwargs, int(kwargs["diff_emb_dim"])


def load_ddpm_dataspace(
    ckpt_path: str,
    device: torch.device | str = "cpu",
) -> DDPMDataSpaceBundle:
    """Load a Lightning checkpoint from ``train_2D_DDPMDataSpace.py``.

    Builds the UNet with the same architecture used during training,
    loads EMA weights when available, and extracts normalisation stats.
    """
    device = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"]

    # ---- reconstruct the causal UNet from checkpoint metadata ----
    unet_kwargs, emb_dim = _resolve_unet_architecture(ckpt, state_dict)
    unet = UNetDenoiser(**unet_kwargs)

    # ---- load UNet weights ----
    unet_sd = {
        k.replace("unet.", "", 1): v
        for k, v in state_dict.items()
        if k.startswith("unet.")
    }
    unet.load_state_dict(unet_sd, strict=True)

    # ---- apply EMA shadow weights if present ----
    if "ema_state_dict" in ckpt:
        ema_shadow = ckpt["ema_state_dict"]
        for name, param in unet.named_parameters():
            if name in ema_shadow:
                param.data.copy_(ema_shadow[name])
        print("[load_ddpm_dataspace] Applied EMA shadow weights")

    unet.to(device).eval()

    # ---- extract alphas_cumprod ----
    alphas_key = "ddpm.alphas_cumprod"
    if alphas_key in state_dict:
        alphas_cumprod = state_dict[alphas_key].to(device)
    else:
        raise KeyError(f"'{alphas_key}' not found in checkpoint state_dict")

    # ---- normalisation stats ----
    mu_c = ckpt["mu_c"].to(device)
    sd_c = ckpt["sd_c"].to(device)
    mu_o = ckpt["mu_o"].to(device)
    sd_o = ckpt["sd_o"].to(device)
    target_field = ckpt.get("target_field", "U")

    print(f"[load_ddpm_dataspace] field={target_field}, S={alphas_cumprod.shape[0]}, device={device}")
    print(f"  mu_c shape={tuple(mu_c.shape)}, mu_o shape={tuple(mu_o.shape)}")
    print(
        "  causal UNet: "
        f"c_in={unet_kwargs['c_in']}, c_out={unet_kwargs['c_out']}, "
        f"c_base={unet_kwargs['c_base']}, "
        f"blocks_per_stage={unet_kwargs['blocks_per_stage']}, "
        f"dropout={unet_kwargs['dropout']}, "
        f"transolver_stages={unet_kwargs['transolver_stages']}"
    )

    return DDPMDataSpaceBundle(
        unet=unet,
        alphas_cumprod=alphas_cumprod,
        mu_c=mu_c,
        sd_c=sd_c,
        mu_o=mu_o,
        sd_o=sd_o,
        target_field=target_field,
        emb_dim=emb_dim,
    )


# ------------------------------------------------------------------
# Conditional DDIM sampler
# ------------------------------------------------------------------
@torch.no_grad()
def generate_conditional(
    bundle: DDPMDataSpaceBundle,
    prescribed: Tensor,   # [B,1,T,X]  raw (un-normalised)
    init: Tensor,         # [B,1,T,X]  raw (un-normalised)
    *,
    num_steps: int = 1000,
    eta: float = 0.0,
    return_all: bool = False,
) -> Tensor:
    """Single-field DDIM conditional sampler in data space.

    Returns denormalised prediction ``[B,1,T,X]``.
    """
    device = bundle.unet.parameters().__next__().device
    prescribed = prescribed.to(device)
    init = init.to(device)

    mu_c = bundle.mu_c.to(device)
    sd_c = bundle.sd_c.to(device)
    mu_o = bundle.mu_o.to(device)
    sd_o = bundle.sd_o.to(device)

    # ---- normalise conditioning ----
    presc_norm = (prescribed - mu_c[:, 0:1]) / sd_c[:, 0:1]
    init_norm = (init - mu_c[:, 1:2]) / sd_c[:, 1:2]

    # ---- init noise ----
    B, _, T, X = prescribed.shape
    x_t = torch.randn(B, 1, T, X, device=device)

    # ---- DDIM schedule ----
    alphas_bar = bundle.alphas_cumprod.to(device)
    S = int(alphas_bar.shape[0])

    steps = int(num_steps)
    if steps < 2:
        raise ValueError("num_steps must be >= 2")

    t_seq = torch.linspace(S - 1, 0, steps, device=device)
    t_seq = torch.round(t_seq).long()
    t_seq = torch.unique_consecutive(t_seq)
    if t_seq.numel() < 2:
        raise RuntimeError("timestep schedule collapsed")

    all_preds = [] if return_all else None

    # ---- reverse diffusion ----
    for j in range(t_seq.numel()):
        t = t_seq[j].item()
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        if j == t_seq.numel() - 1:
            t_prev = -1
            alpha_prev = torch.tensor(1.0, device=device, dtype=x_t.dtype)
        else:
            t_prev = t_seq[j + 1].item()
            alpha_prev = alphas_bar[t_prev].to(dtype=x_t.dtype)

        alpha_t = alphas_bar[t].to(dtype=x_t.dtype)

        # time embedding
        t_emb, pde_emb = _build_time_embeddings(t_tensor, emb_dim=bundle.emb_dim)

        # predict eps
        x_in = torch.cat([x_t, presc_norm, init_norm], dim=1)   # [B,3,T,X]
        eps_pred = bundle.unet(x_in, t_emb, pde_emb)

        # x0 prediction
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)
        x0_pred = (x_t - sqrt_one_minus_alpha_t * eps_pred) / (sqrt_alpha_t + 1e-12)

        # DDIM sigma
        if t_prev == -1:
            sigma_t = torch.tensor(0.0, device=device, dtype=x_t.dtype)
        else:
            frac = (1.0 - alpha_prev) / (1.0 - alpha_t + 1e-12)
            inside = torch.clamp(1.0 - alpha_t / (alpha_prev + 1e-12), min=0.0)
            sigma_t = eta * torch.sqrt(torch.clamp(frac, min=0.0)) * torch.sqrt(inside)

        c_eps = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma_t**2, min=0.0))

        # update
        noise = torch.randn_like(x_t) if (eta > 0.0 and t_prev != -1) else 0.0
        x_t = torch.sqrt(alpha_prev) * x0_pred + c_eps * eps_pred + sigma_t * noise

        if return_all:
            all_preds.append(x_t.detach().clone())

    # ---- denormalise ----
    x_final = x_t * sd_o + mu_o

    if return_all:
        return x_final, all_preds
    return x_final


# ------------------------------------------------------------------
# Joint Jacobi PoE sampler
# ------------------------------------------------------------------
@torch.no_grad()
def joint_sample_jacobi_poe(
    bundle_u: DDPMDataSpaceBundle,
    bundle_v: DDPMDataSpaceBundle,
    init_u: Tensor,   # [B,1,T,X]  raw
    init_v: Tensor,   # [B,1,T,X]  raw
    *,
    num_steps: int = 50,
    eta: float = 0.0,
    init_guess: str = "noise",
    return_all: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Joint two-field PoE via Jacobi-coupled DDIM in data space.

    At each reverse step the x0-hat from one field is denormalised back to
    physical units, then re-normalised as the *prescribed conditioning* for
    the other field.  This gives the Jacobi coupling without any
    autoencoder or latent machinery.

    Returns ``(u_final, v_final)`` each ``[B,1,T,X]`` in physical units.
    """
    device_u = next(bundle_u.unet.parameters()).device
    device_v = next(bundle_v.unet.parameters()).device
    if device_u != device_v:
        raise ValueError(f"bundle_u on {device_u} but bundle_v on {device_v}")
    device = device_u

    init_u = init_u.to(device)
    init_v = init_v.to(device)
    B, _, T, X = init_u.shape

    # ---- normalise init conditioning for each model ----
    mu_c_u, sd_c_u = bundle_u.mu_c.to(device), bundle_u.sd_c.to(device)
    mu_c_v, sd_c_v = bundle_v.mu_c.to(device), bundle_v.sd_c.to(device)
    mu_o_u, sd_o_u = bundle_u.mu_o.to(device), bundle_u.sd_o.to(device)
    mu_o_v, sd_o_v = bundle_v.mu_o.to(device), bundle_v.sd_o.to(device)

    init_u_norm = (init_u - mu_c_u[:, 1:2]) / sd_c_u[:, 1:2]
    init_v_norm = (init_v - mu_c_v[:, 1:2]) / sd_c_v[:, 1:2]

    # ---- init noisy samples ----
    x_u = torch.randn(B, 1, T, X, device=device)
    x_v = torch.randn(B, 1, T, X, device=device)

    # ---- init Jacobi x0hat guesses ----
    if init_guess == "zeros":
        x0hat_u_prev = torch.zeros(B, 1, T, X, device=device)
        x0hat_v_prev = torch.zeros(B, 1, T, X, device=device)
    elif init_guess == "noise":
        x0hat_u_prev = x_u.clone()
        x0hat_v_prev = x_v.clone()
    else:
        raise ValueError("init_guess must be 'zeros' or 'noise'")

    # ---- DDIM schedule (shared) ----
    alphas_u = bundle_u.alphas_cumprod.to(device)
    alphas_v = bundle_v.alphas_cumprod.to(device)
    if alphas_u.shape[0] != alphas_v.shape[0]:
        raise ValueError("alphas_cumprod length mismatch between u and v models")
    alphas_bar = alphas_u
    S = int(alphas_bar.shape[0])

    steps = int(num_steps)
    if steps < 2:
        raise ValueError("num_steps must be >= 2")

    t_seq = torch.linspace(S - 1, 0, steps, device=device)
    t_seq = torch.round(t_seq).long()
    t_seq = torch.unique_consecutive(t_seq)
    if t_seq.numel() < 2:
        raise RuntimeError("timestep schedule collapsed")

    u_all = [] if return_all else None
    v_all = [] if return_all else None

    one = torch.tensor(1.0, device=device, dtype=x_u.dtype)

    # ---- reverse diffusion with Jacobi coupling ----
    for j in range(t_seq.numel()):
        t = int(t_seq[j].item())
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        if j == t_seq.numel() - 1:
            t_prev = -1
            alpha_prev = one
        else:
            t_prev = int(t_seq[j + 1].item())
            alpha_prev = alphas_bar[t_prev].to(dtype=x_u.dtype)

        alpha_t = alphas_bar[t].to(dtype=x_u.dtype)

        t_emb, pde_emb = _build_time_embeddings(t_tensor, emb_dim=bundle_u.emb_dim)

        # ---- cross-link: convert previous x0hats to prescribed conditioning ----
        # x0hat lives in target-normalised space → denorm to physical → re-norm as prescribed
        v_raw = x0hat_v_prev * sd_o_v + mu_o_v
        presc_for_u = (v_raw - mu_c_u[:, 0:1]) / sd_c_u[:, 0:1]

        u_raw = x0hat_u_prev * sd_o_u + mu_o_u
        presc_for_v = (u_raw - mu_c_v[:, 0:1]) / sd_c_v[:, 0:1]

        # ---- predict eps for both fields ----
        x_in_u = torch.cat([x_u, presc_for_u, init_u_norm], dim=1)  # [B,3,T,X]
        x_in_v = torch.cat([x_v, presc_for_v, init_v_norm], dim=1)

        eps_u = bundle_u.unet(x_in_u, t_emb, pde_emb)
        eps_v = bundle_v.unet(x_in_v, t_emb, pde_emb)

        # ---- compute x0 hats ----
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)

        x0hat_u = (x_u - sqrt_one_minus_alpha_t * eps_u) / (sqrt_alpha_t + 1e-12)
        x0hat_v = (x_v - sqrt_one_minus_alpha_t * eps_v) / (sqrt_alpha_t + 1e-12)

        # ---- DDIM sigma ----
        if t_prev == -1:
            sigma_t = torch.tensor(0.0, device=device, dtype=x_u.dtype)
        else:
            frac = (1.0 - alpha_prev) / (1.0 - alpha_t + 1e-12)
            inside = torch.clamp(1.0 - alpha_t / (alpha_prev + 1e-12), min=0.0)
            sigma_t = eta * torch.sqrt(torch.clamp(frac, min=0.0)) * torch.sqrt(inside)

        c_eps = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma_t**2, min=0.0))

        # ---- update x_u, x_v ----
        if eta > 0.0 and t_prev != -1:
            noise_u = torch.randn_like(x_u)
            noise_v = torch.randn_like(x_v)
        else:
            noise_u = 0.0
            noise_v = 0.0

        x_u = torch.sqrt(alpha_prev) * x0hat_u + c_eps * eps_u + sigma_t * noise_u
        x_v = torch.sqrt(alpha_prev) * x0hat_v + c_eps * eps_v + sigma_t * noise_v

        # ---- advance Jacobi state ----
        x0hat_u_prev = x0hat_u
        x0hat_v_prev = x0hat_v

        if return_all:
            u_all.append(x_u.detach().clone())
            v_all.append(x_v.detach().clone())

    # ---- denormalise to physical units ----
    u_final = x_u * sd_o_u + mu_o_u
    v_final = x_v * sd_o_v + mu_o_v

    if return_all:
        return u_all, v_all, u_final, v_final
    return u_final, v_final


@torch.no_grad()
def joint_sample_gaussSeidel_poe(
    bundle_u: DDPMDataSpaceBundle,
    bundle_v: DDPMDataSpaceBundle,
    init_u: Tensor,   # [B,1,T,X]  raw
    init_v: Tensor,   # [B,1,T,X]  raw
    *,
    num_steps: int = 1000,
    eta: float = 0.0,
    init_guess: str = "noise",
    lambda_relax: float = 0.2,
    return_all: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Joint two-field composition via Gauss–Seidel-coupled DDIM with relaxation.

    Differences vs the prior Jacobi version:
      - Gauss–Seidel: update u first (conditioned on ṽ), then update v
        conditioned on the *updated* ũ within the same diffusion step.
      - Relaxation: maintain smoothed conditioning estimates (ũ, ṽ) in
        physical space:
            ũ ← (1-λ) ũ + λ u_est,   ṽ ← (1-λ) ṽ + λ v_est
        where u_est, v_est are the current x0-hat denoised estimates.

    Returns (u_final, v_final) in physical units, each [B,1,T,X].
    """
    if not (0.0 < lambda_relax <= 1.0):
        raise ValueError(f"lambda_relax must be in (0,1], got {lambda_relax}")

    device_u = next(bundle_u.unet.parameters()).device
    device_v = next(bundle_v.unet.parameters()).device
    if device_u != device_v:
        raise ValueError(f"bundle_u on {device_u} but bundle_v on {device_v}")
    device = device_u

    init_u = init_u.to(device)
    init_v = init_v.to(device)
    B, _, T, X = init_u.shape

    # ---- stats ----
    mu_c_u, sd_c_u = bundle_u.mu_c.to(device), bundle_u.sd_c.to(device)
    mu_c_v, sd_c_v = bundle_v.mu_c.to(device), bundle_v.sd_c.to(device)
    mu_o_u, sd_o_u = bundle_u.mu_o.to(device), bundle_u.sd_o.to(device)
    mu_o_v, sd_o_v = bundle_v.mu_o.to(device), bundle_v.sd_o.to(device)

    # init conditioning (IC) normalized for each model
    init_u_norm = (init_u - mu_c_u[:, 1:2]) / sd_c_u[:, 1:2]
    init_v_norm = (init_v - mu_c_v[:, 1:2]) / sd_c_v[:, 1:2]

    # ---- init noisy samples (target-normalized space) ----
    x_u = torch.randn(B, 1, T, X, device=device)
    x_v = torch.randn(B, 1, T, X, device=device)

    # ---- initialize relaxed conditioning estimates in *physical* space ----
    if init_guess == "zeros":
        u_tilde_raw = torch.zeros(B, 1, T, X, device=device)
        v_tilde_raw = torch.zeros(B, 1, T, X, device=device)
    elif init_guess == "noise":
        u_tilde_raw = x_u * sd_o_u + mu_o_u
        v_tilde_raw = x_v * sd_o_v + mu_o_v
    else:
        raise ValueError("init_guess must be 'zeros' or 'noise'")

    # ---- DDIM schedule (shared) ----
    alphas_u = bundle_u.alphas_cumprod.to(device)
    alphas_v = bundle_v.alphas_cumprod.to(device)
    if alphas_u.shape[0] != alphas_v.shape[0]:
        raise ValueError("alphas_cumprod length mismatch between u and v models")
    alphas_bar = alphas_u
    S = int(alphas_bar.shape[0])

    steps = int(num_steps)
    if steps < 2:
        raise ValueError("num_steps must be >= 2")

    t_seq = torch.linspace(S - 1, 0, steps, device=device)
    t_seq = torch.round(t_seq).long()
    t_seq = torch.unique_consecutive(t_seq)
    if t_seq.numel() < 2:
        raise RuntimeError("timestep schedule collapsed")

    u_all = [] if return_all else None
    v_all = [] if return_all else None

    one = torch.tensor(1.0, device=device, dtype=x_u.dtype)

    for j in range(t_seq.numel()):
        t = int(t_seq[j].item())
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        if j == t_seq.numel() - 1:
            t_prev = -1
            alpha_prev = one
        else:
            t_prev = int(t_seq[j + 1].item())
            alpha_prev = alphas_bar[t_prev].to(dtype=x_u.dtype)

        alpha_t = alphas_bar[t].to(dtype=x_u.dtype)

        t_emb, pde_emb = _build_time_embeddings(t_tensor, emb_dim=bundle_u.emb_dim)

        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)

        # DDIM sigma (shared)
        if t_prev == -1:
            sigma_t = torch.tensor(0.0, device=device, dtype=x_u.dtype)
        else:
            frac = (1.0 - alpha_prev) / (1.0 - alpha_t + 1e-12)
            inside = torch.clamp(1.0 - alpha_t / (alpha_prev + 1e-12), min=0.0)
            sigma_t = eta * torch.sqrt(torch.clamp(frac, min=0.0)) * torch.sqrt(inside)

        c_eps = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma_t**2, min=0.0))

        # ==========================================================
        # (1) Gauss–Seidel update U using current v_tilde_raw
        # ==========================================================
        presc_for_u = (v_tilde_raw - mu_c_u[:, 0:1]) / sd_c_u[:, 0:1]
        x_in_u = torch.cat([x_u, presc_for_u, init_u_norm], dim=1)  # [B,3,T,X]
        eps_u = bundle_u.unet(x_in_u, t_emb, pde_emb)

        x0hat_u = (x_u - sqrt_one_minus_alpha_t * eps_u) / (sqrt_alpha_t + 1e-12)

        noise_u = torch.randn_like(x_u) if (eta > 0.0 and t_prev != -1) else 0.0
        x_u = torch.sqrt(alpha_prev) * x0hat_u + c_eps * eps_u + sigma_t * noise_u

        # Relaxed denoised estimate for conditioning (physical units)
        u_est_raw = x0hat_u * sd_o_u + mu_o_u
        u_tilde_raw = (1.0 - lambda_relax) * u_tilde_raw + lambda_relax * u_est_raw

        # ==========================================================
        # (2) Gauss–Seidel update V using UPDATED u_tilde_raw
        # ==========================================================
        presc_for_v = (u_tilde_raw - mu_c_v[:, 0:1]) / sd_c_v[:, 0:1]
        x_in_v = torch.cat([x_v, presc_for_v, init_v_norm], dim=1)  # [B,3,T,X]
        eps_v = bundle_v.unet(x_in_v, t_emb, pde_emb)

        x0hat_v = (x_v - sqrt_one_minus_alpha_t * eps_v) / (sqrt_alpha_t + 1e-12)

        noise_v = torch.randn_like(x_v) if (eta > 0.0 and t_prev != -1) else 0.0
        x_v = torch.sqrt(alpha_prev) * x0hat_v + c_eps * eps_v + sigma_t * noise_v

        v_est_raw = x0hat_v * sd_o_v + mu_o_v
        v_tilde_raw = (1.0 - lambda_relax) * v_tilde_raw + lambda_relax * v_est_raw

        if return_all:
            u_all.append((x_u * sd_o_u + mu_o_u).detach().clone())
            v_all.append((x_v * sd_o_v + mu_o_v).detach().clone())

    # final denormalize to physical
    u_final = x_u * sd_o_u + mu_o_u
    v_final = x_v * sd_o_v + mu_o_v

    if return_all:
        return u_all, v_all, u_final, v_final
    return u_final, v_final


# ------------------------------------------------------------------
# M2PDE-style joint sampler (Zhang et al., ICML 2025)
# ------------------------------------------------------------------
# @torch.no_grad()
# def joint_sample_m2pde(
#     bundle_u: DDPMDataSpaceBundle,
#     bundle_v: DDPMDataSpaceBundle,
#     init_u: Tensor,   # [B,1,T,X]  raw
#     init_v: Tensor,   # [B,1,T,X]  raw
#     *,
#     num_steps: int = 250,
#     eta: float = 0.0,
#     K_outer: int = 2,
#     lambda_relax: float = 0.5,
#     return_all: bool = False,
# ) -> Tuple[Tensor, Tensor]:
#     """Joint two-field composition following M2PDE (Zhang et al., ICML 2025).

#     Faithful implementation of M2PDE Algorithm 1:
#       - **Outer loop** (K iterations): Re-run the full denoising chain K times.
#         The previous outer loop's final estimates serve as conditioning for
#         the next outer loop.
#       - **Inner loop** (S diffusion steps): Gauss-Seidel DDIM reverse.
#         Update U first (conditioned on current V estimate), then update V
#         conditioned on the *updated* U estimate.
#       - **Relaxation**: At each diffusion step, conditioning for field i is a
#         blend of the current x0-hat and the previous outer loop's estimate:
#             cond_i = lambda * z_i^e_current + (1-lambda) * z_i^e_prev_outer
#         First outer loop (k=1) uses lambda=1 (no blending with prev).

#     Args:
#         K_outer: Number of outer loops (M2PDE uses K=2).
#         lambda_relax: Relaxation factor (M2PDE uses 0.5).
#         num_steps: Diffusion steps per outer loop (M2PDE uses S=250).

#     Returns (u_final, v_final) in physical units, each [B,1,T,X].
#     """
#     device_u = next(bundle_u.unet.parameters()).device
#     device_v = next(bundle_v.unet.parameters()).device
#     if device_u != device_v:
#         raise ValueError(f"bundle_u on {device_u} but bundle_v on {device_v}")
#     device = device_u

#     init_u = init_u.to(device)
#     init_v = init_v.to(device)
#     B, _, T, X = init_u.shape

#     # ---- stats ----
#     mu_c_u, sd_c_u = bundle_u.mu_c.to(device), bundle_u.sd_c.to(device)
#     mu_c_v, sd_c_v = bundle_v.mu_c.to(device), bundle_v.sd_c.to(device)
#     mu_o_u, sd_o_u = bundle_u.mu_o.to(device), bundle_u.sd_o.to(device)
#     mu_o_v, sd_o_v = bundle_v.mu_o.to(device), bundle_v.sd_o.to(device)

#     # init conditioning (IC) normalized for each model
#     init_u_norm = (init_u - mu_c_u[:, 1:2]) / sd_c_u[:, 1:2]
#     init_v_norm = (init_v - mu_c_v[:, 1:2]) / sd_c_v[:, 1:2]

#     # ---- DDIM schedule (shared, built once) ----
#     alphas_bar = bundle_u.alphas_cumprod.to(device)
#     S = int(alphas_bar.shape[0])

#     steps = int(num_steps)
#     if steps < 2:
#         raise ValueError("num_steps must be >= 2")

#     t_seq = torch.linspace(S - 1, 0, steps, device=device)
#     t_seq = torch.round(t_seq).long()
#     t_seq = torch.unique_consecutive(t_seq)
#     if t_seq.numel() < 2:
#         raise RuntimeError("timestep schedule collapsed")

#     one = torch.tensor(1.0, device=device, dtype=torch.float32)

#     # ---- M2PDE Alg 1, line 1: initialize estimated fields (target-norm space) ----
#     u_est_norm = torch.randn(B, 1, T, X, device=device)
#     v_est_norm = torch.randn(B, 1, T, X, device=device)

#     u_all = [] if return_all else None
#     v_all = [] if return_all else None

#     # ==================================================================
#     # Outer loop (M2PDE Alg 1, line 2): K iterations
#     # ==================================================================
#     for k in range(1, K_outer + 1):
#         print(f"  [M2PDE] Outer loop {k}/{K_outer}")

#         # M2PDE Alg 1, lines 3-4: save previous outer-loop estimates
#         u_est_prev_norm = u_est_norm.clone()
#         v_est_prev_norm = v_est_norm.clone()

#         # M2PDE Alg 1, lines 5-6: re-init current estimates & noisy samples
#         u_est_norm = torch.randn(B, 1, T, X, device=device)
#         v_est_norm = torch.randn(B, 1, T, X, device=device)
#         x_u = torch.randn(B, 1, T, X, device=device)
#         x_v = torch.randn(B, 1, T, X, device=device)

#         # M2PDE Alg 1, line 8: lambda schedule
#         # k=1: lambda=1 (no previous estimate to blend with)
#         # k>1: lambda=lambda_relax (blend current with previous outer)
#         lam = lambda_relax if k > 1 else 1.0

#         # ==============================================================
#         # Inner loop (M2PDE Alg 1, line 7): denoising s = S,...,1
#         # ==============================================================
#         for j in range(t_seq.numel()):
#             t = int(t_seq[j].item())
#             t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

#             if j == t_seq.numel() - 1:
#                 alpha_prev = one
#             else:
#                 t_prev = int(t_seq[j + 1].item())
#                 alpha_prev = alphas_bar[t_prev].to(dtype=x_u.dtype)

#             alpha_t = alphas_bar[t].to(dtype=x_u.dtype)
#             t_emb, pde_emb = _build_time_embeddings(t_tensor, emb_dim=bundle_u.emb_dim)

#             sqrt_alpha_t = torch.sqrt(alpha_t)
#             sqrt_one_minus = torch.sqrt(1.0 - alpha_t)

#             # DDIM sigma
#             if j == t_seq.numel() - 1:
#                 sigma_t = torch.tensor(0.0, device=device, dtype=x_u.dtype)
#             else:
#                 frac = (1.0 - alpha_prev) / (1.0 - alpha_t + 1e-12)
#                 inside = torch.clamp(1.0 - alpha_t / (alpha_prev + 1e-12), min=0.0)
#                 sigma_t = eta * torch.sqrt(torch.clamp(frac, min=0.0)) * torch.sqrt(inside)

#             c_eps = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma_t ** 2, min=0.0))

#             # ==========================================================
#             # (1) Gauss-Seidel: update U conditioned on V estimate
#             # M2PDE Alg 1, line 11: cond = lam * z_current + (1-lam) * z_prev_outer
#             # ==========================================================
#             v_cond_norm = lam * v_est_norm + (1.0 - lam) * v_est_prev_norm
#             v_cond_raw = v_cond_norm * sd_o_v + mu_o_v
#             presc_for_u = (v_cond_raw - mu_c_u[:, 0:1]) / sd_c_u[:, 0:1]

#             x_in_u = torch.cat([x_u, presc_for_u, init_u_norm], dim=1)
#             eps_u = bundle_u.unet(x_in_u, t_emb, pde_emb)

#             x0hat_u = (x_u - sqrt_one_minus * eps_u) / (sqrt_alpha_t + 1e-12)

#             noise_u = torch.randn_like(x_u) if (eta > 0.0 and j < t_seq.numel() - 1) else 0.0
#             x_u = torch.sqrt(alpha_prev) * x0hat_u + c_eps * eps_u + sigma_t * noise_u

#             # M2PDE Alg 1, line 12: update U estimate
#             u_est_norm = x0hat_u.detach()

#             # ==========================================================
#             # (2) Gauss-Seidel: update V conditioned on UPDATED U
#             # ==========================================================
#             u_cond_norm = lam * u_est_norm + (1.0 - lam) * u_est_prev_norm
#             u_cond_raw = u_cond_norm * sd_o_u + mu_o_u
#             presc_for_v = (u_cond_raw - mu_c_v[:, 0:1]) / sd_c_v[:, 0:1]

#             x_in_v = torch.cat([x_v, presc_for_v, init_v_norm], dim=1)
#             eps_v = bundle_v.unet(x_in_v, t_emb, pde_emb)

#             x0hat_v = (x_v - sqrt_one_minus * eps_v) / (sqrt_alpha_t + 1e-12)

#             noise_v = torch.randn_like(x_v) if (eta > 0.0 and j < t_seq.numel() - 1) else 0.0
#             x_v = torch.sqrt(alpha_prev) * x0hat_v + c_eps * eps_v + sigma_t * noise_v

#             # M2PDE Alg 1, line 12: update V estimate
#             v_est_norm = x0hat_v.detach()

#         # End of inner loop - store per-outer-loop results
#         if return_all:
#             u_all.append((x_u * sd_o_u + mu_o_u).detach().clone())
#             v_all.append((x_v * sd_o_v + mu_o_v).detach().clone())

#     # ---- final denormalize to physical ----
#     u_final = x_u * sd_o_u + mu_o_u
#     v_final = x_v * sd_o_v + mu_o_v

#     if return_all:
#         return u_all, v_all, u_final, v_final
#     return u_final, v_final

@torch.no_grad()
def joint_sample_m2pde(
    bundle_u: DDPMDataSpaceBundle,
    bundle_v: DDPMDataSpaceBundle,
    init_u: Tensor,   # [B,1,T,X]  raw
    init_v: Tensor,   # [B,1,T,X]  raw
    *,
    num_steps: int = 250,
    eta: float = 1.0,          # <= set >0 to include σ_s w (M2PDE-style stochasticity)
    K_outer: int = 2,
    return_all: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Joint two-field composition following M2PDE (Zhang et al., ICML 2025), closer to Algorithm 1.

    Changes vs your previous version:
      (1) Uses the M2PDE diffusion-step-dependent relaxation schedule for k>1:
            lam(s) = 1 - s/S,  with s decreasing from S-1 -> 0.
          For k=1, lam(s)=1 (no blending with previous outer loop).
      (2) Includes the σ_s w stochastic term by setting eta>0 in the DDIM update
          (eta=1.0 approximates an ancestral-like update; set eta=0 for deterministic DDIM).

    Returns (u_final, v_final) in physical units, each [B,1,T,X].
    """
    device_u = next(bundle_u.unet.parameters()).device
    device_v = next(bundle_v.unet.parameters()).device
    if device_u != device_v:
        raise ValueError(f"bundle_u on {device_u} but bundle_v on {device_v}")
    device = device_u

    init_u = init_u.to(device)
    init_v = init_v.to(device)
    B, _, T, X = init_u.shape

    # ---- stats ----
    mu_c_u, sd_c_u = bundle_u.mu_c.to(device), bundle_u.sd_c.to(device)
    mu_c_v, sd_c_v = bundle_v.mu_c.to(device), bundle_v.sd_c.to(device)
    mu_o_u, sd_o_u = bundle_u.mu_o.to(device), bundle_u.sd_o.to(device)
    mu_o_v, sd_o_v = bundle_v.mu_o.to(device), bundle_v.sd_o.to(device)

    # init conditioning (IC) normalized for each model
    init_u_norm = (init_u - mu_c_u[:, 1:2]) / sd_c_u[:, 1:2]
    init_v_norm = (init_v - mu_c_v[:, 1:2]) / sd_c_v[:, 1:2]

    # ---- DDIM schedule (shared) ----
    alphas_bar = bundle_u.alphas_cumprod.to(device)
    S_full = int(alphas_bar.shape[0])

    steps = int(num_steps)
    if steps < 2:
        raise ValueError("num_steps must be >= 2")

    t_seq = torch.linspace(S_full - 1, 0, steps, device=device)
    t_seq = torch.round(t_seq).long()
    t_seq = torch.unique_consecutive(t_seq)
    if t_seq.numel() < 2:
        raise RuntimeError("timestep schedule collapsed")

    one = torch.tensor(1.0, device=device, dtype=torch.float32)

    # ---- M2PDE Alg 1 init (z^e) ----
    u_est_norm = torch.randn(B, 1, T, X, device=device)
    v_est_norm = torch.randn(B, 1, T, X, device=device)

    u_all = [] if return_all else None
    v_all = [] if return_all else None

    # ==================================================================
    # Outer loop (K iterations)
    # ==================================================================
    for k in range(1, K_outer + 1):
        print(f"  [M2PDE] Outer loop {k}/{K_outer}")

        u_est_prev_norm = u_est_norm.clone()
        v_est_prev_norm = v_est_norm.clone()

        # Re-init current estimates + noisy states for this outer loop
        u_est_norm = torch.randn(B, 1, T, X, device=device)
        v_est_norm = torch.randn(B, 1, T, X, device=device)
        x_u = torch.randn(B, 1, T, X, device=device)
        x_v = torch.randn(B, 1, T, X, device=device)

        # ==============================================================
        # Inner loop: denoising steps
        # ==============================================================
        for j in range(t_seq.numel()):
            t = int(t_seq[j].item())
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

            if j == t_seq.numel() - 1:
                alpha_prev = one
                t_prev = -1
            else:
                t_prev = int(t_seq[j + 1].item())
                alpha_prev = alphas_bar[t_prev].to(dtype=x_u.dtype)

            alpha_t = alphas_bar[t].to(dtype=x_u.dtype)
            t_emb, pde_emb = _build_time_embeddings(t_tensor, emb_dim=bundle_u.emb_dim)

            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus = torch.sqrt(1.0 - alpha_t)

            # ----------------------------------------------------------
            # (1) M2PDE lambda schedule: lam(s) = 1 - s/S for k>1
            # Here s := t / (S_full-1) in [0,1]; t decreases during reverse.
            # We use S_full (training schedule length) so it is invariant to num_steps.
            # k=1: lam = 1
            # ----------------------------------------------------------
            if k == 1:
                lam = 1.0
            else:
                # Normalize by (S_full-1) so t=0 -> lam=1, t=S_full-1 -> lam=0
                denom = max(S_full - 1, 1)
                lam = 1.0 - (float(t) / float(denom))
                lam = float(max(0.0, min(1.0, lam)))

            # ----------------------------------------------------------
            # DDIM sigma term: include σ_s w by setting eta>0
            # ----------------------------------------------------------
            if t_prev == -1:
                sigma_t = torch.tensor(0.0, device=device, dtype=x_u.dtype)
            else:
                frac = (1.0 - alpha_prev) / (1.0 - alpha_t + 1e-12)
                inside = torch.clamp(1.0 - alpha_t / (alpha_prev + 1e-12), min=0.0)
                sigma_t = eta * torch.sqrt(torch.clamp(frac, min=0.0)) * torch.sqrt(inside)

            c_eps = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma_t ** 2, min=0.0))

            # ==========================================================
            # (U update) condition on V estimate blended with prev outer
            # ==========================================================
            v_cond_norm = lam * v_est_norm + (1.0 - lam) * v_est_prev_norm
            v_cond_raw = v_cond_norm * sd_o_v + mu_o_v
            presc_for_u = (v_cond_raw - mu_c_u[:, 0:1]) / sd_c_u[:, 0:1]

            x_in_u = torch.cat([x_u, presc_for_u, init_u_norm], dim=1)
            eps_u = bundle_u.unet(x_in_u, t_emb, pde_emb)

            x0hat_u = (x_u - sqrt_one_minus * eps_u) / (sqrt_alpha_t + 1e-12)
            ### Clamp here
            x0hat_u = x0hat_u.clamp(-5.0, 5.0)

            noise_u = torch.randn_like(x_u) if (eta > 0.0 and t_prev != -1) else 0.0
            x_u = torch.sqrt(alpha_prev) * x0hat_u + c_eps * eps_u + sigma_t * noise_u
            u_est_norm = x0hat_u.detach()

            # ==========================================================
            # (V update) condition on UPDATED U blended with prev outer
            # ==========================================================
            u_cond_norm = lam * u_est_norm + (1.0 - lam) * u_est_prev_norm
            u_cond_raw = u_cond_norm * sd_o_u + mu_o_u
            presc_for_v = (u_cond_raw - mu_c_v[:, 0:1]) / sd_c_v[:, 0:1]

            x_in_v = torch.cat([x_v, presc_for_v, init_v_norm], dim=1)
            eps_v = bundle_v.unet(x_in_v, t_emb, pde_emb)

            x0hat_v = (x_v - sqrt_one_minus * eps_v) / (sqrt_alpha_t + 1e-12)
            ### Clamp here
            x0hat_v = x0hat_v.clamp(-5.0, 5.0)

            noise_v = torch.randn_like(x_v) if (eta > 0.0 and t_prev != -1) else 0.0
            x_v = torch.sqrt(alpha_prev) * x0hat_v + c_eps * eps_v + sigma_t * noise_v
            v_est_norm = x0hat_v.detach()

        if return_all:
            u_all.append((x_u * sd_o_u + mu_o_u).detach().clone())
            v_all.append((x_v * sd_o_v + mu_o_v).detach().clone())

    u_final = x_u * sd_o_u + mu_o_u
    v_final = x_v * sd_o_v + mu_o_v

    if return_all:
        return u_all, v_all, u_final, v_final
    return u_final, v_final

# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""
Inference for the FNO-AR-joint baseline (temporal bundling + pushforward,
Brandstetter et al., 2022), trained by ``train_2D_FNO_AR_joint.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# =============================================================================
# Model definitions (identical to train_2D_FNO_AR_joint.py; duplicated here
# so this inference module is self-contained, matching the convention used
# throughout this project's other inference_*.py files)
# =============================================================================

class SpectralConv1d(nn.Module):
    """1D Fourier spectral convolution (truncated frequency domain)."""

    def __init__(self, in_channels: int, out_channels: int, modes_x: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        scale = 1.0 / (in_channels * out_channels)
        self.w = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_x, 2))

    @staticmethod
    def _cmul(a: Tensor, b: Tensor) -> Tensor:
        return torch.einsum("bix,iox->box", a, b)

    def forward(self, x: Tensor) -> Tensor:
        B, C, X = x.shape
        x_ft = torch.fft.rfft(x.float())
        w = torch.view_as_complex(self.w.contiguous().float())
        out_ft = torch.zeros(B, self.out_channels, X // 2 + 1,
                             dtype=torch.cfloat, device=x.device)
        m = min(self.modes_x, X // 2 + 1)
        out_ft[:, :, :m] = self._cmul(x_ft[:, :, :m], w[:, :, :m])
        return torch.fft.irfft(out_ft, n=X).to(x.dtype)


class FourierLayer1d(nn.Module):
    def __init__(self, width: int, modes_x: int):
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes_x)
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return x + F.gelu(self.spectral(x) + self.pointwise(x))


class FNOARJoint(nn.Module):
    """Autoregressive joint-field FNO block predictor.

    forward(history): [B, n_fields, F_hist, X] -> [B, n_fields, k_bundle, X]
    """

    def __init__(
        self,
        n_fields: int = 2,
        F_hist: int = 10,
        k_bundle: int = 10,
        width: int = 128,
        modes_x: int = 16,
        n_layers: int = 4,
        add_grid: bool = True,
    ):
        super().__init__()
        self.n_fields = int(n_fields)
        self.F_hist = int(F_hist)
        self.k_bundle = int(k_bundle)
        self.add_grid = bool(add_grid)

        c_in = self.n_fields * self.F_hist + (1 if self.add_grid else 0)
        c_out = self.n_fields * self.k_bundle

        self.lift = nn.Conv1d(c_in, width, kernel_size=1)
        self.layers = nn.ModuleList([FourierLayer1d(width, modes_x) for _ in range(n_layers)])
        self.project = nn.Sequential(
            nn.Conv1d(width, width * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width * 4, c_out, kernel_size=1),
        )
        self._grid_cache: Optional[Tensor] = None

    def _grid(self, B: int, X: int, device, dtype) -> Tensor:
        if (self._grid_cache is None or self._grid_cache.shape[-1] != X
                or self._grid_cache.device != device):
            self._grid_cache = torch.linspace(0, 1, X, device=device).view(1, 1, X)
        return self._grid_cache.to(dtype).expand(B, 1, X)

    def forward(self, history: Tensor) -> Tensor:
        B, C, Fh, X = history.shape
        if C != self.n_fields or Fh != self.F_hist:
            raise ValueError(
                f"history must be [B,{self.n_fields},{self.F_hist},X]; got {tuple(history.shape)}"
            )
        x = history.reshape(B, C * Fh, X)
        if self.add_grid:
            x = torch.cat([x, self._grid(B, X, x.device, x.dtype)], dim=1)
        x = self.lift(x)
        for layer in self.layers:
            x = layer(x)
        out = self.project(x)
        return out.reshape(B, self.n_fields, self.k_bundle, X)


# =============================================================================
# Container -- mirrors ERDMDataSpaceJointBundle's role
# =============================================================================

@dataclass
class FNOARJointBundle:
    """Container holding all FNO-AR-joint inference components.

    Note: unlike ERDMDataSpaceJointBundle, there is a single normalization
    stat pair (mu_out/sd_out) -- history and target are the same physical
    field, no separate static conditioning channel exists for this baseline.
    """
    model: nn.Module
    mu_out: Tensor   # [1,2,1,1] ([U,V])
    sd_out: Tensor   # [1,2,1,1]
    F_hist: int
    k_bundle: int
    pushforward_prob: float
    cond_noise_std: float
    target_channel_names: Tuple[str, str] = ("U", "V")


# =============================================================================
# Loader
# =============================================================================

def load_fno_ar_joint(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
) -> FNOARJointBundle:
    """Load a checkpoint produced by train_2D_FNO_AR_joint.py."""
    device = torch.device(device)
    print(f"\n[FNO-AR-joint Loading] Checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError("Expected a Lightning checkpoint dict.")
    sd = ckpt.get("state_dict")
    if sd is None:
        raise KeyError("Checkpoint missing 'state_dict'.")

    model_type = ckpt.get("model_type")
    if model_type != "fno_ar_joint":
        raise ValueError(
            f"Expected model_type='fno_ar_joint', got {model_type!r}."
        )

    if "ar_params" not in ckpt:
        raise KeyError("Checkpoint missing 'ar_params'.")
    ar = ckpt["ar_params"]
    F_hist = int(ar["F_hist"])
    k_bundle = int(ar["k_bundle"])
    pushforward_prob = float(ar["pushforward_prob"])
    cond_noise_std = float(ar["cond_noise_std"])

    if "fno_arch_hparams" not in ckpt:
        raise KeyError("Checkpoint missing 'fno_arch_hparams'.")
    arch = ckpt["fno_arch_hparams"]
    n_fields = int(arch.get("n_fields", 2))
    width = int(arch["width"])
    modes_x = int(arch["modes_x"])
    n_layers = int(arch["n_layers"])
    add_grid = bool(arch["add_grid"])

    print(f"  AR params: F_hist={F_hist}, k_bundle={k_bundle}, "
          f"pushforward_prob={pushforward_prob}, cond_noise_std={cond_noise_std}")
    print(f"  FNO1D: width={width}, modes_x={modes_x}, n_layers={n_layers}, "
          f"add_grid={add_grid}")

    model = FNOARJoint(
        n_fields=n_fields, F_hist=F_hist, k_bundle=k_bundle,
        width=width, modes_x=modes_x, n_layers=n_layers, add_grid=add_grid,
    )
    model_sd = {k.replace("model.", "", 1): v for k, v in sd.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(model_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"FNOARJoint state_dict mismatch: missing={len(missing)}, "
            f"unexpected={len(unexpected)}. Missing (first 5): {missing[:5]}. "
            f"Unexpected (first 5): {unexpected[:5]}."
        )
    print("[FNO-AR-joint Loading] Model: all weights loaded successfully")

    if "ema_state_dict" in ckpt:
        ema_shadow = ckpt["ema_state_dict"]
        i, applied = 0, 0
        for p in model.parameters():
            if p.requires_grad:
                if i < len(ema_shadow):
                    p.data.copy_(ema_shadow[i])
                    applied += 1
                    i += 1
                else:
                    print(f"  [Warning] EMA shadow list too short at param {i}")
                    break
        print(f"[FNO-AR-joint Loading] Applied {applied} EMA weights")
    else:
        print("[FNO-AR-joint Loading] No EMA weights found")

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if "mu_out" not in ckpt or "sd_out" not in ckpt:
        raise RuntimeError("Checkpoint missing 'mu_out'/'sd_out'.")
    mu_out = ckpt["mu_out"].to(device)
    sd_out = ckpt["sd_out"].to(device)
    if mu_out.shape[1] != 2 or sd_out.shape[1] != 2:
        raise ValueError(
            f"mu_out/sd_out must have 2 channels [U,V]; got "
            f"{tuple(mu_out.shape)}/{tuple(sd_out.shape)}"
        )
    print(f"[FNO-AR-joint Loading] Stats loaded: mu_out shape={tuple(mu_out.shape)}")
    print("[FNO-AR-joint Loading] Complete!\n")

    return FNOARJointBundle(
        model=model, mu_out=mu_out, sd_out=sd_out,
        F_hist=F_hist, k_bundle=k_bundle,
        pushforward_prob=pushforward_prob, cond_noise_std=cond_noise_std,
    )


# =============================================================================
# Normalization helpers -- mirror ERDM-joint's normalise_target/denormalise_target
# =============================================================================

def normalise_target(bundle: FNOARJointBundle, target_raw: Tensor) -> Tensor:
    if target_raw.ndim != 4 or target_raw.shape[1] != 2:
        raise ValueError(f"target_raw must be [B,2,T,X]; got {tuple(target_raw.shape)}")
    return (target_raw.to(bundle.mu_out.device) - bundle.mu_out) / (bundle.sd_out + 1e-12)


def denormalise_target(bundle: FNOARJointBundle, target_norm: Tensor) -> Tensor:
    return target_norm.to(bundle.mu_out.device) * bundle.sd_out + bundle.mu_out


# =============================================================================
# Autoregressive rollout -- mirrors erdm_rolling_sample_joint's raw-in /
# physical-units-out contract
# =============================================================================

@torch.no_grad()
def fno_ar_joint_rolling_sample(
    bundle: FNOARJointBundle,
    history_raw: Tensor,     # [B, 2, >=F_hist, X] raw physical [U,V] history
    *,
    num_frames: int,
    verbose: bool = True,
) -> Tuple[Tensor, List[Tensor]]:
    """Autoregressive FNO-AR-joint rollout (the deterministic-oracle baseline).

    Args:
        bundle: FNOARJointBundle from load_fno_ar_joint().
        history_raw: Raw physical-unit [U,V] history, [B, 2, T0, X] with
            T0 >= bundle.F_hist. Only the first F_hist frames are used as
            the teacher-forced bootstrap; any extra frames are ignored.
        num_frames: Number of additional frames to generate autoregressively
            (in blocks of bundle.k_bundle; the last block is truncated if
            num_frames is not a multiple of k_bundle).
        verbose: Print per-block progress.

    Returns:
        x_out: Physical-unit [B, 2, F_hist + num_frames, X] ([U, V] order).
            The first F_hist frames are the given history (NOT generated);
            frames F_hist onward are the model's autoregressive predictions.
            To align total length with an ERDM-joint rollout of length
            L_total, call with num_frames = L_total - bundle.F_hist.
        hist: list of normalized history buffers, one per generated block
            (diagnostics; mirrors the `hist` return of erdm_rolling_sample_joint).
    """
    device = next(bundle.model.parameters()).device
    history_raw = history_raw.to(device)
    if history_raw.ndim != 4 or history_raw.shape[1] != 2:
        raise ValueError(f"history_raw must be [B,2,T0,X]; got {tuple(history_raw.shape)}")
    F_hist, k_bundle = bundle.F_hist, bundle.k_bundle
    if history_raw.shape[2] < F_hist:
        raise ValueError(
            f"history_raw has {history_raw.shape[2]} frames, need >= F_hist={F_hist}"
        )

    history_norm = normalise_target(bundle, history_raw[:, :, :F_hist, :])

    frames_norm: List[Tensor] = [history_norm]
    hist: List[Tensor] = [history_norm]
    history = history_norm.clone()
    produced = 0
    block_idx = 0
    while produced < int(num_frames):
        step = min(k_bundle, int(num_frames) - produced)
        if verbose:
            block_idx += 1
            print(f"[FNO-AR-joint] Block {block_idx} "
                  f"({produced + step}/{num_frames} frames)")
        pred = bundle.model(history)[:, :, :step]
        frames_norm.append(pred)
        history = torch.cat([history, pred], dim=2)[:, :, -F_hist:]
        hist.append(history)
        produced += step

    x_norm = torch.cat(frames_norm, dim=2)  # [B, 2, F_hist+num_frames, X]
    x_out = denormalise_target(bundle, x_norm)
    return x_out, hist


__all__ = [
    "FNOARJoint",
    "FNOARJointBundle",
    "load_fno_ar_joint",
    "normalise_target",
    "denormalise_target",
    "fno_ar_joint_rolling_sample",
]
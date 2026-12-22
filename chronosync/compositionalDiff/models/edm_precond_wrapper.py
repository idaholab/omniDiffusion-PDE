# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""EDM preconditioning wrapper around the raw UNet denoiser.

Implements the Karras 2022 preconditioning:
    D_θ(z_noisy; σ) = c_skip(σ) · z_noisy + c_out(σ) · F_θ(c_in(σ) · z_noisy, zc, emb)

Key design decisions:
    - Takes z_noisy and zc separately (not pre-concatenated) so c_in scaling
      only applies to the noisy target, not conditioning.
    - diff_emb is passed through unchanged to the raw UNet — the global
      sinusoidal embedding from mean(σ_w) is computed in the loss function.
    - The raw UNet (self.denoiser) has the same forward(x, diff_emb, pde_emb)
      interface as the existing UNetDenoiser.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class EDMPrecondWrapper(nn.Module):
    """EDM preconditioning wrapper around a raw UNet denoiser."""

    def __init__(self, denoiser: nn.Module, sigma_data: float = 1.0):
        super().__init__()
        self.denoiser = denoiser
        self.sigma_data = sigma_data

    def _preconditioning(self, sigma: torch.Tensor):
        """Compute (c_skip, c_out, c_in, c_noise) from per-frame sigma."""
        sd2 = self.sigma_data ** 2
        s2 = sigma ** 2
        c_skip = sd2 / (s2 + sd2)
        c_out = sigma * self.sigma_data / (s2 + sd2).sqrt()
        c_in = 1.0 / (s2 + sd2).sqrt()
        c_noise = 0.25 * torch.log(sigma.clamp(min=1e-10))
        return c_skip, c_out, c_in, c_noise

    def forward(
        self,
        z_noisy: torch.Tensor,   # [B, C, W, X_lat]  — noisy target
        zc: torch.Tensor,        # [B, C, W, X_lat]  — projected conditioning
        sigma_w: torch.Tensor,   # [B, W]             — per-frame noise levels
        diff_emb: torch.Tensor,  # [B, emb_dim]       — global diffusion embedding
        pde_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = z_noisy.shape[0]
        W = z_noisy.shape[2]
        tail_ones = [1] * (z_noisy.dim() - 3)  # spatial dims after [B,C,W]

        c_skip, c_out, c_in, _ = self._preconditioning(sigma_w)

        # Reshape for broadcasting: [B,W] -> [B,1,W,1(,...)]
        c_skip = c_skip.view(B, 1, W, *tail_ones)
        c_out = c_out.view(B, 1, W, *tail_ones)
        c_in = c_in.view(B, 1, W, *tail_ones)

        # Scale ONLY the noisy input (not conditioning)
        z_scaled = c_in * z_noisy                        # [B,C,W,X_lat]
        z_in = torch.cat([z_scaled, zc], dim=1)         # [B,2C,W,X_lat]

        # Raw UNet forward
        F_out = self.denoiser(z_in, diff_emb, pde_emb)  # [B,C,W,X_lat]

        # EDM output
        D_theta = c_skip * z_noisy + c_out * F_out
        return D_theta

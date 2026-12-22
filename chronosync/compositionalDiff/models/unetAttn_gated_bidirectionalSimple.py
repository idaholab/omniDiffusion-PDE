# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""Bidirectional counterpart of :mod:`unetAttn_gated_causal_simple`.

All U-Net structure is inherited from the simple causal implementation. The
only behavioral change is that every ``TemporalAttentionTX`` module uses
unmasked attention across the jointly denoised time block.

This wrapper works for both [B,C,T,X] and [B,C,T,X,Y] because the shared
TemporalAttentionTX implementation folds the spatial sites before attending
along T. Therefore the exact same wrapper can be used by the 2D-space + time
RBC M2PDE-AR trainer with ``UNetDenoiser(..., ndim=3)``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from compositionalDiff.models import unetAttn_gated_causal_simple as _simple


# Re-export the shared building blocks so callers can use this module as a
# drop-in architecture replacement.
FiLM = _simple.FiLM
DualFiLM = _simple.DualFiLM
ResBlockFiLM = _simple.ResBlockFiLM
SpatialAttention = _simple.SpatialAttention
TransolverSpatialAttention = _simple.TransolverSpatialAttention
DownsampleX2D = _simple.DownsampleX2D
UpsampleX2D = _simple.UpsampleX2D
DownsampleXY3D = _simple.DownsampleXY3D
UpsampleXY3D = _simple.UpsampleXY3D
ChannelAttention = _simple.ChannelAttention


class TemporalAttentionTX(_simple.TemporalAttentionTX):
    """Temporal attention with no causal mask."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B,C,T,X] or [B,C,T,X,Y]. For 5D, fold (X,Y) into a single
        # spatial dimension so the 4D implementation remains unchanged.
        orig_ndim = x.dim()
        if orig_ndim == 5:
            B0, C0, T0, X0, Y0 = x.shape
            x = x.reshape(B0, C0, T0, X0 * Y0)
        elif orig_ndim != 4:
            raise ValueError(
                f"TemporalAttentionTX expects 4D or 5D input, got {orig_ndim}D"
            )

        B, C, T, X = x.shape
        if self.max_tokens is not None and (B * X * T) > self.max_tokens:
            if orig_ndim == 5:
                return x.reshape(B0, C0, T0, X0, Y0)
            return x

        xn = self.norm(x)
        seq = xn.permute(0, 3, 1, 2).contiguous().view(B * X, C, T)

        q = self.to_q(seq)
        k = self.to_k(seq)
        v = self.to_v(seq)

        h = self.heads
        d = self.dim_head
        inner = h * d
        q = q.view(B * X, h, d, T).permute(0, 1, 3, 2).contiguous()
        k = k.view(B * X, h, d, T).permute(0, 1, 3, 2).contiguous()
        v = v.view(B * X, h, d, T).permute(0, 1, 3, 2).contiguous()

        q_ = q.view(B * X * h, T, d)
        k_ = k.view(B * X * h, T, d)
        v_ = v.view(B * X * h, T, d)

        if self.use_sdpa:
            out = F.scaled_dot_product_attention(
                q_, k_, v_, dropout_p=0.0, is_causal=False
            )
        else:
            scores = (q_ @ k_.transpose(-1, -2)) * self.scale
            out = torch.softmax(scores, dim=-1) @ v_

        out = (
            out.view(B * X, h, T, d)
            .permute(0, 1, 3, 2)
            .contiguous()
            .view(B * X, inner, T)
        )
        out = self.proj(out)
        out = out.view(B, X, C, T).permute(0, 2, 3, 1).contiguous()

        result = x + out
        if orig_ndim == 5:
            result = result.reshape(B0, C0, T0, X0, Y0)
        return result


def _replace_temporal_attention_modules(module: torch.nn.Module) -> None:
    """Replace causal temporal modules while preserving initialized weights."""
    for name, child in tuple(module.named_children()):
        if isinstance(child, _simple.TemporalAttentionTX):
            replacement = TemporalAttentionTX(
                channels=int(child.channels),
                heads=int(child.heads),
                dim_head=int(child.dim_head),
                max_tokens=child.max_tokens,
                use_sdpa=bool(child.use_sdpa),
            )
            replacement.load_state_dict(child.state_dict())
            setattr(module, name, replacement)
        else:
            _replace_temporal_attention_modules(child)


class UNetDenoiser(_simple.UNetDenoiser):
    """Shared ERDM U-Net architecture with bidirectional block attention."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _replace_temporal_attention_modules(self)


__all__ = [
    "FiLM",
    "DualFiLM",
    "ResBlockFiLM",
    "SpatialAttention",
    "TransolverSpatialAttention",
    "DownsampleX2D",
    "UpsampleX2D",
    "DownsampleXY3D",
    "UpsampleXY3D",
    "TemporalAttentionTX",
    "ChannelAttention",
    "UNetDenoiser",
]
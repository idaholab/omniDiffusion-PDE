# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

# ---- time FiLM ----
class FiLM(nn.Module):
    def __init__(self, emb_dim: int, feat_dim: int, use_ln: bool = True):
        super().__init__()
        self.ln = nn.LayerNorm(emb_dim) if use_ln else nn.Identity()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, feat_dim * 2),
            nn.SiLU(),
            nn.Linear(feat_dim * 2, feat_dim * 2),
        )
        # identity-param init: start with gamma=0, beta=0
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @staticmethod
    def apply_modulation(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        # Broadcast [B, C] -> [B, C, ...]
        while gamma.dim() < x.dim():
            gamma = gamma.unsqueeze(-1)
            beta  = beta .unsqueeze(-1)
        return x * (1 + gamma) + beta

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb_n = self.ln(emb)
        gamma, beta = self.mlp(emb_n).chunk(2, dim=-1)  # [B, C], [B, C]
        return gamma, beta

class DualFiLM(nn.Module):
    """
    Gated additive fusion:
      scale = 1 + λ_d * gamma_diff + λ_p * gamma_pde
      shift =     λ_d *  beta_diff + λ_p *  beta_pde
    Both FiLM heads are identity at init (gamma=0, beta=0), so block starts as pure norm.
    Gates are learnable and start near 0.
    """
    def __init__(self, diff_emb_dim: int, feat_dim: int, pde_emb_dim: int | None = None,
                 use_ln: bool = True, gate_init: float = 0.0):
        super().__init__()
        self.diff_head = FiLM(diff_emb_dim, feat_dim, use_ln=use_ln)
        self.pde_head  = FiLM(pde_emb_dim,  feat_dim, use_ln=use_ln) if pde_emb_dim is not None else None

        # Learnable scalar gates for diffusion and PDE contributions
        # We pass them through a sigmoid so effective weight is in (0,1)
        self.gate_d = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32))
        self.gate_p = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32)) if self.pde_head is not None else None

        # For backward compatibility if you exposed .mlp before:
        self.mlp = self.diff_head.mlp

    def forward(self, x: torch.Tensor, diff_emb: torch.Tensor, pde_emb: torch.Tensor | None = None) -> torch.Tensor:
        # Diffusion FiLM
        gamma_d, beta_d = self.diff_head(diff_emb)                 # [B, C], [B, C]
        lam_d = torch.sigmoid(self.gate_d)                         # scalar in (0,1)

        # PDE FiLM (optional)
        if (self.pde_head is not None) and (pde_emb is not None):
            gamma_p, beta_p = self.pde_head(pde_emb)               # [B, C], [B, C]
            lam_p = torch.sigmoid(self.gate_p)
        else:
            # no PDE conditioning: zero contribution
            gamma_p = beta_p = 0.0
            lam_p   = 0.0

        # Gated additive fusion (Option A)
        gamma_eff = lam_d * gamma_d + lam_p * gamma_p              # [B, C]
        beta_eff  = lam_d * beta_d  + lam_p * beta_p               # [B, C]

        return FiLM.apply_modulation(x, gamma_eff, beta_eff)

# ---- basic ops that switch between 2D/3D ----
def _conv(ndim):
    if ndim == 3: return nn.Conv3d
    if ndim == 2: return nn.Conv2d
    if ndim == 1: return nn.Conv1d
    raise ValueError("ndim must be 1, 2, or 3")

def _pool(ndim):
    if ndim == 3: return nn.MaxPool3d
    if ndim == 2: return nn.MaxPool2d
    if ndim == 1: return nn.MaxPool1d
    raise ValueError("ndim must be 1, 2, or 3")

def _upsample(ndim):
    if ndim == 3: return nn.ConvTranspose3d
    if ndim == 2: return nn.ConvTranspose2d
    if ndim == 1: return nn.ConvTranspose1d
    raise ValueError("ndim must be 1, 2, or 3")

def _norm(c):
    """Create GroupNorm with num_groups that divides num_channels evenly"""
    # Find largest divisor of c that is <= 8
    for num_groups in range(min(8, c), 0, -1):
        if c % num_groups == 0:
            return nn.GroupNorm(num_groups=num_groups, num_channels=c)
    # Fallback (should never reach here)
    return nn.GroupNorm(num_groups=1, num_channels=c)

# ---- Residual block with FiLM (time conditioning) ----
class ResBlockFiLM(nn.Module):
    def __init__(
        self,
        ndim,
        c_in,
        c_out,
        diff_emb_dim,
        pde_emb_dim=None,
        dropout=0.0,
    ):
        super().__init__()
        Conv = _conv(ndim)
        self.norm1 = _norm(c_in)
        self.act1  = nn.SiLU()
        self.film1 = DualFiLM(diff_emb_dim, c_in, pde_emb_dim)
        self.conv1 = Conv(c_in, c_out, 3, padding=1)

        self.norm2 = _norm(c_out)
        self.act2  = nn.SiLU()
        self.film2 = DualFiLM(diff_emb_dim, c_out, pde_emb_dim)
        self.drop  = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = Conv(c_out, c_out, 3, padding=1)

        self.skip  = Conv(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, diff_emb, pde_emb=None):
        h = self.norm1(x)
        h = self.film1(h, diff_emb, pde_emb)
        h = self.act1(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = self.film2(h, diff_emb, pde_emb)
        h = self.act2(h)
        h = self.drop(h)
        h = self.conv2(h)
        return self.skip(x) + h

# ---- Multi-head spatial self-attention (2D or 3D) ----
class SpatialAttention(nn.Module):
    """
    Global (full) self-attention over flattened spatial tokens (H*W or D*H*W).

    IMPORTANT: Memory scales as O(n^2) where n = prod(spatial dims). For 3D volumes,
    full attention at high resolutions is typically infeasible. To prevent catastrophic
    allocations, this module supports gating via `max_tokens`: when n exceeds the
    threshold, attention is skipped and the input is returned unchanged.

    For moderate token counts, this implementation will use PyTorch's
    `scaled_dot_product_attention` when available (more memory-efficient than
    materializing the full attention matrix), but the primary protection is the
    `max_tokens` gate.
    """
    def __init__(
        self,
        ndim: int,
        channels: int,
        heads: int = 4,
        dim_head: int = 32,
        *,
        max_tokens: int | None = 32768, # 32768 2048
        use_sdpa: bool = True,
        warn_on_skip: bool = True,
    ):
        super().__init__()
        Conv = _conv(ndim)
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head
        self.norm = _norm(channels)
        self.to_q = Conv(channels, inner, 1)
        self.to_k = Conv(channels, inner, 1)
        self.to_v = Conv(channels, inner, 1)
        self.proj = Conv(inner, channels, 1)
        self.scale = dim_head ** -0.5

        self.max_tokens = max_tokens
        self.warn_on_skip = warn_on_skip
        self._warned_skip = False

        # Use fused/memory-efficient attention when available, but still gate by tokens.
        self._use_sdpa = bool(use_sdpa and hasattr(F, "scaled_dot_product_attention"))

    def _maybe_warn_skip(self, n_tokens: int, spat: list[int]):
        if not self.warn_on_skip or self._warned_skip:
            return
        # Only rank 0 prints if distributed is initialized.
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                if torch.distributed.get_rank() != 0:
                    return
        except Exception:
            pass
        self._warned_skip = True
        print(
            f"[SpatialAttention] Skipping attention because tokens={n_tokens} exceeds "
            f"max_tokens={self.max_tokens}. spatial={tuple(spat)}",
            flush=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Per-frame spatial attention:

        - 4D: x [B, C, T, X]      -> attention over X for each t (NO attention across T)
        - 5D: x [B, C, T, X, Y]   -> attention over X*Y for each t (NO attention across T)

        Notes:
        * This assumes your "2D" use-case is time+1D-space, not images.
        * If you also use true images [B,C,H,W], see the flag note below.
        """
        b, c, *spat = x.shape
        h = self.heads
        d_head = self.dim_head

        x_n = self.norm(x)
        q = self.to_q(x_n)
        k = self.to_k(x_n)
        v = self.to_v(x_n)

        # -------------------------
        # 4D case: [B,C,T,X]
        # -------------------------
        if len(spat) == 2:
            T, X = spat

            # Tokens per frame = X (NOT T*X)
            n = X

            if self.max_tokens is not None and n > self.max_tokens:
                if hasattr(self, "_maybe_warn_skip"):
                    self._maybe_warn_skip(n, (X,))
                return x

            # q,k,v: [B, h*d_head, T, X]
            # reshape to [B, T, h, X, d_head]
            def _reshape_4d(t: torch.Tensor) -> torch.Tensor:
                t = t.view(b, h, d_head, T, X)               # [B,h,d,T,X]
                t = t.permute(0, 3, 1, 4, 2).contiguous()    # [B,T,h,X,d]
                return t

            q4 = _reshape_4d(q)
            k4 = _reshape_4d(k)
            v4 = _reshape_4d(v)

            # Fold (B,T,h) into batch for SDPA: B' = B*T*h, L = X
            q_ = q4.view(b * T * h, X, d_head)
            k_ = k4.view(b * T * h, X, d_head)
            v_ = v4.view(b * T * h, X, d_head)

            if getattr(self, "_use_sdpa", True):
                out = F.scaled_dot_product_attention(q_, k_, v_, dropout_p=0.0, is_causal=False)
            else:
                attn = torch.softmax((q_ @ k_.transpose(-1, -2)) * self.scale, dim=-1)
                out = attn @ v_

            # Back to [B, h*d_head, T, X]
            out = out.view(b, T, h, X, d_head).permute(0, 2, 4, 1, 3).contiguous()  # [B,h,d,T,X]
            out = out.view(b, h * d_head, T, X)

            out = self.proj(out)
            return x + out

        # -------------------------
        # 5D case: [B,C,T,X,Y]
        # -------------------------
        if len(spat) == 3:
            T, X, Y = spat
            n = X * Y  # tokens per frame

            if self.max_tokens is not None and n > self.max_tokens:
                if hasattr(self, "_maybe_warn_skip"):
                    self._maybe_warn_skip(n, (X, Y))
                return x

            # q,k,v: [B, h*d_head, T, X, Y]
            # reshape to [B, T, h, n, d_head]
            def _reshape_5d(t: torch.Tensor) -> torch.Tensor:
                t = t.view(b, h, d_head, T, n)               # [B,h,d,T,n]
                t = t.permute(0, 3, 1, 4, 2).contiguous()    # [B,T,h,n,d]
                return t

            q5 = _reshape_5d(q)
            k5 = _reshape_5d(k)
            v5 = _reshape_5d(v)

            q_ = q5.view(b * T * h, n, d_head)
            k_ = k5.view(b * T * h, n, d_head)
            v_ = v5.view(b * T * h, n, d_head)

            if getattr(self, "_use_sdpa", True):
                out = F.scaled_dot_product_attention(q_, k_, v_, dropout_p=0.0, is_causal=False)
            else:
                attn = torch.softmax((q_ @ k_.transpose(-1, -2)) * self.scale, dim=-1)
                out = attn @ v_

            out = out.view(b, T, h, n, d_head).permute(0, 2, 4, 1, 3).contiguous()  # [B,h,d,T,n]
            out = out.view(b, h * d_head, T, X, Y)

            out = self.proj(out)
            return x + out

        raise ValueError(f"Unexpected tensor rank for SpatialAttention: x.shape={tuple(x.shape)}")

# -------------------------
# Transolver-style per-frame spatial attention
# -------------------------
class TransolverSpatialAttention(nn.Module):
    """Per-frame spatial self-attention via learned slice tokens.

    Replaces dense softmax(Q K^T) over N spatial tokens (N = X or X*Y) with
    attention over K << N learned "slice" tokens. Positions are gathered to
    slices via a soft assignment W = softmax_k(phi(x) . S_k), attention runs
    on the K slice tokens, and the result is scattered back via the same W.

    Per-(b, t) independent — no attention across T (temporal attention is
    handled separately by TemporalAttentionTX).

    Cost per frame: O(N*K*d) gather/scatter + O(K^2*d) attention, vs the
    O(N^2*d) dense baseline.

    Shapes:
        4D: [B,C,T,X]    -> N = X
        5D: [B,C,T,X,Y]  -> N = X*Y
    """
    def __init__(
        self,
        ndim: int,
        channels: int,
        heads: int = 4,
        dim_head: int = 32,
        *,
        num_slices: int = 128,
        slice_dim: int = 64,
        use_sdpa: bool = True,
    ):
        super().__init__()
        Conv = _conv(ndim)
        self.ndim = int(ndim)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.num_slices = int(num_slices)
        self.slice_dim = int(slice_dim)
        inner = self.heads * self.dim_head

        self.norm = _norm(channels)

        # Slice assignment: phi(x) in R^{slice_dim}, S in R^{K x slice_dim}.
        self.phi = Conv(channels, self.slice_dim, 1)
        self.slice_embed = nn.Parameter(torch.randn(self.num_slices, self.slice_dim) * 0.02)

        # Value projection over position features (later aggregated by W).
        self.to_v_pos = Conv(channels, inner, 1)

        # Attention among K slice tokens.
        self.to_q = nn.Linear(inner, inner, bias=True)
        self.to_k = nn.Linear(inner, inner, bias=True)
        self.to_v = nn.Linear(inner, inner, bias=True)

        # Output projection back to C; zero-init => identity at init.
        self.proj = Conv(inner, channels, 1)
        nn.init.zeros_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        self.scale = self.dim_head ** -0.5
        self._use_sdpa = bool(use_sdpa and hasattr(F, "scaled_dot_product_attention"))

    def _slice_attention(self, Z: torch.Tensor, lead: tuple[int, int]) -> torch.Tensor:
        """Run multi-head self-attention over the K slice tokens.

        Args:
            Z:    [B, T, K, inner]
            lead: (B, T) batch+time sizes for reshape.
        Returns:
            [B, T, K, inner]
        """
        B, T = lead
        K = self.num_slices
        h, d = self.heads, self.dim_head
        inner = h * d

        q = self.to_q(Z).view(B, T, K, h, d).permute(0, 1, 3, 2, 4).contiguous()
        k = self.to_k(Z).view(B, T, K, h, d).permute(0, 1, 3, 2, 4).contiguous()
        v = self.to_v(Z).view(B, T, K, h, d).permute(0, 1, 3, 2, 4).contiguous()

        q = q.view(B * T * h, K, d)
        k = k.view(B * T * h, K, d)
        v = v.view(B * T * h, K, d)

        if self._use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            attn = torch.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)
            out = attn @ v

        return out.view(B, T, h, K, d).permute(0, 1, 3, 2, 4).contiguous().view(B, T, K, inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, *spat = x.shape
        inner = self.heads * self.dim_head
        K = self.num_slices

        x_n = self.norm(x)

        # 4D: [B,C,T,X]
        if len(spat) == 2:
            T, X = spat
            N = X
            phi_flat = self.phi(x_n).permute(0, 2, 3, 1).contiguous()  # [B,T,X,ds]
            W = torch.softmax(phi_flat @ self.slice_embed.t(), dim=-1)  # [B,T,X,K]

            v_pos = self.to_v_pos(x_n).permute(0, 2, 3, 1).contiguous()  # [B,T,X,inner]

            Z_num = torch.einsum('btxk,btxi->btki', W, v_pos)             # [B,T,K,inner]
            denom = W.sum(dim=2).clamp(min=1e-6).unsqueeze(-1)            # [B,T,K,1]
            Z = Z_num / denom                                             # [B,T,K,inner]

            Z_out = self._slice_attention(Z, lead=(b, T))                 # [B,T,K,inner]

            Y = torch.einsum('btxk,btki->btxi', W, Z_out)                 # [B,T,X,inner]
            Y = Y.permute(0, 3, 1, 2).contiguous()                        # [B,inner,T,X]

            return x + self.proj(Y)

        # 5D: [B,C,T,X,Y]
        if len(spat) == 3:
            T, X, Yd = spat
            N = X * Yd
            phi_flat = self.phi(x_n).view(b, self.slice_dim, T, N)        # [B,ds,T,N]
            phi_flat = phi_flat.permute(0, 2, 3, 1).contiguous()          # [B,T,N,ds]
            W = torch.softmax(phi_flat @ self.slice_embed.t(), dim=-1)    # [B,T,N,K]

            v_pos = self.to_v_pos(x_n).view(b, inner, T, N)
            v_pos = v_pos.permute(0, 2, 3, 1).contiguous()                # [B,T,N,inner]

            Z_num = torch.einsum('btnk,btni->btki', W, v_pos)
            denom = W.sum(dim=2).clamp(min=1e-6).unsqueeze(-1)
            Z = Z_num / denom

            Z_out = self._slice_attention(Z, lead=(b, T))

            Y2 = torch.einsum('btnk,btki->btni', W, Z_out)                # [B,T,N,inner]
            Y2 = Y2.permute(0, 3, 1, 2).contiguous().view(b, inner, T, X, Yd)

            return x + self.proj(Y2)

        raise ValueError(f"Unexpected tensor rank for TransolverSpatialAttention: x.shape={tuple(x.shape)}")


# -------------------------
# X-only down/up for [B,C,T,X]
# -------------------------
class DownsampleX2D(nn.Module):
    """Downsample only X for tensors [B,C,T,X]."""
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class UpsampleX2D(nn.Module):
    """Upsample only X for tensors [B,C,T,X]."""
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        # transposed conv that doubles X only
        self.deconv = nn.ConvTranspose2d(c_in, c_out, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)

# -------------------------
# XY-only down/up for [B,C,T,X,Y]
# T is preserved so rolling-frame causality and per-frame sigma conditioning
# survive the encoder/decoder path.
# -------------------------
class DownsampleXY3D(nn.Module):
    """Downsample X and Y (but NOT T) for tensors [B,C,T,X,Y]."""
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv3d(c, c, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class UpsampleXY3D(nn.Module):
    """Upsample X and Y (but NOT T) for tensors [B,C,T,X,Y]."""
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.deconv = nn.ConvTranspose3d(c_in, c_out, kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)

# -------------------------
# Temporal attention for [B,C,T,X] and [B,C,T,X,Y]
# -------------------------
class TemporalAttentionTX(nn.Module):
    """
    Self-attention along T for tensors [B,C,T,X] or [B,C,T,X,Y].
    Each spatial position (x, or (x,y)) is an independent token sequence over T.
    For 5D input, (X,Y) is folded into a single spatial dim before attention
    and unfolded after — no cross-(x,y) mixing, only cross-T.
    """
    def __init__(
        self,
        channels: int,
        heads: int = 4,
        dim_head: int = 32,
        *,
        max_tokens: Optional[int] = 32768,  # gate on (B*X, T) tokens to avoid blowups
        use_sdpa: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head

        # same GN helper you already use
        def _norm(c):
            for g in range(min(8, c), 0, -1):
                if c % g == 0:
                    return nn.GroupNorm(g, c)
            return nn.GroupNorm(1, c)

        self.norm = _norm(channels)
        self.to_q = nn.Conv1d(channels, inner, kernel_size=1)
        self.to_k = nn.Conv1d(channels, inner, kernel_size=1)
        self.to_v = nn.Conv1d(channels, inner, kernel_size=1)
        self.proj = nn.Conv1d(inner, channels, kernel_size=1)

        self.scale = dim_head ** -0.5
        self.max_tokens = max_tokens
        self.use_sdpa = bool(use_sdpa and hasattr(F, "scaled_dot_product_attention"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [B,C,T,X] or [B,C,T,X,Y]. For 5D, fold (X,Y) into a single
        # spatial dim so the 4D body below works unchanged.
        orig_ndim = x.dim()
        if orig_ndim == 5:
            B0, C0, T0, X0, Y0 = x.shape
            x = x.reshape(B0, C0, T0, X0 * Y0)
        elif orig_ndim != 4:
            raise ValueError(f"TemporalAttentionTX expects 4D or 5D input, got {orig_ndim}D")

        B, C, T, X = x.shape

        # Gate: number of sequences = B*X, length = T
        if self.max_tokens is not None:
            # approximate work ~ (B*X)*T
            if (B * X * T) > self.max_tokens:
                if orig_ndim == 5:
                    return x.reshape(B0, C0, T0, X0, Y0)
                return x

        xn = self.norm(x)

        # reshape to sequences over T per spatial position:
        # [B,C,T,X] -> [B,X,C,T] -> [B*X,C,T]
        seq = xn.permute(0, 3, 1, 2).contiguous().view(B * X, C, T)

        q = self.to_q(seq)  # [B*X, inner, T]
        k = self.to_k(seq)
        v = self.to_v(seq)

        h = self.heads
        d = self.dim_head
        inner = h * d

        # [B*X, inner, T] -> [B*X, h, T, d]
        q = q.view(B * X, h, d, T).permute(0, 1, 3, 2).contiguous()
        k = k.view(B * X, h, d, T).permute(0, 1, 3, 2).contiguous()
        v = v.view(B * X, h, d, T).permute(0, 1, 3, 2).contiguous()

        # fold heads into batch for SDPA: [B*X*h, T, d]
        q_ = q.view(B * X * h, T, d)
        k_ = k.view(B * X * h, T, d)
        v_ = v.view(B * X * h, T, d)

        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q_, k_, v_, dropout_p=0.0, is_causal=True)
        else:
            scores = (q_ @ k_.transpose(-1, -2)) * self.scale
            causal_mask = torch.triu(torch.ones(T, T, device=q_.device, dtype=torch.bool), diagonal=1)
            scores.masked_fill_(causal_mask.unsqueeze(0), float('-inf'))
            attn = torch.softmax(scores, dim=-1)
            out = attn @ v_

        # back: [B*X*h, T, d] -> [B*X, inner, T]
        out = out.view(B * X, h, T, d).permute(0, 1, 3, 2).contiguous().view(B * X, inner, T)

        out = self.proj(out)  # [B*X, C, T]

        # restore: [B*X,C,T] -> [B,X,C,T] -> [B,C,T,X]
        out = out.view(B, X, C, T).permute(0, 2, 3, 1).contiguous()

        result = x + out
        if orig_ndim == 5:
            result = result.reshape(B0, C0, T0, X0, Y0)
        return result


class ChannelAttention(nn.Module):
    """
    Self-attention across the feature-channel dimension.

    At every spatial-temporal site (b, t, x) (or (b, t, x, y)), the C channel
    scalars are treated as a length-C token sequence. Each scalar is embedded
    into an `inner`-dim vector, a learnable per-channel positional embedding
    is added, and standard multi-head self-attention runs over the C tokens.
    An output projection maps each attended token back to a scalar and adds it
    residually to the input channel value.

    Cost: O(C^2) per spatial-temporal site — trivial for C <= ~1024.

    Shapes:
      4D input [B, C, T, X]     -> output [B, C, T, X]
      5D input [B, C, T, X, Y]  -> output [B, C, T, X, Y]

    The output projection is zero-initialized so the block is identity at init
    and existing checkpoints resume cleanly when loaded with strict=False.
    """
    def __init__(
        self,
        channels: int,
        heads: int = 4,
        dim_head: int = 32,
        *,
        use_sdpa: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head

        self.norm = _norm(channels)

        # Embed each channel-scalar into `inner`-dim token; add learned
        # per-channel positional embedding so the model knows which channel
        # each token represents.
        self.in_embed = nn.Linear(1, inner, bias=True)
        self.pos_embed = nn.Parameter(torch.zeros(channels, inner))
        nn.init.normal_(self.pos_embed, std=0.02)

        self.to_q = nn.Linear(inner, inner, bias=False)
        self.to_k = nn.Linear(inner, inner, bias=False)
        self.to_v = nn.Linear(inner, inner, bias=False)
        # Map attended token back to a scalar per channel.
        self.proj_out = nn.Linear(inner, 1, bias=True)

        # Identity at init.
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

        self.scale = dim_head ** -0.5
        self.use_sdpa = bool(use_sdpa and hasattr(F, "scaled_dot_product_attention"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            B, C, T, X = x.shape
            tail = (T, X)
            N = T * X
        elif x.dim() == 5:
            B, C, T, X, Y = x.shape
            tail = (T, X, Y)
            N = T * X * Y
        else:
            raise ValueError(f"ChannelAttention expects 4D or 5D tensor, got {tuple(x.shape)}")

        xn = self.norm(x)

        # [B, C, *tail] -> [B*N, C, 1]
        flat = xn.reshape(B, C, N).permute(0, 2, 1).contiguous()  # [B, N, C]
        tokens_scalar = flat.reshape(B * N, C, 1)                  # [B*N, C, 1]

        # Embed scalars + per-channel positional code.
        tokens = self.in_embed(tokens_scalar) + self.pos_embed.unsqueeze(0)  # [B*N, C, inner]

        q = self.to_q(tokens)
        k = self.to_k(tokens)
        v = self.to_v(tokens)

        h, d = self.heads, self.dim_head
        BN = B * N
        q = q.view(BN, C, h, d).permute(0, 2, 1, 3).contiguous().view(BN * h, C, d)
        k = k.view(BN, C, h, d).permute(0, 2, 1, 3).contiguous().view(BN * h, C, d)
        v = v.view(BN, C, h, d).permute(0, 2, 1, 3).contiguous().view(BN * h, C, d)

        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            attn = torch.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)
            out = attn @ v

        # Merge heads: [BN*h, C, d] -> [BN, C, h*d]
        out = out.view(BN, h, C, d).permute(0, 2, 1, 3).contiguous().view(BN, C, h * d)

        # Per-token scalar update; zero-init => identity at init.
        out = self.proj_out(out).squeeze(-1)        # [BN, C]
        out = out.view(B, N, C).permute(0, 2, 1).contiguous().view(B, C, *tail)

        return x + out


# ---- U-Net with ResBlocks + optional Attention at chosen resolutions ----

### This is with both spatial and temporal attention (could be useful when rolling)

class UNetDenoiser(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_base: int = 64,
        ndim: int = 2,
        diff_emb_dim: int = 128,
        pde_emb_dim: Optional[int] = None,
        dropout: float = 0.0,
        attn_resolutions=(2,4,8,16),
        heads: int = 4,
        dim_head: int = 32,
        # blocks_per_stage may be:
        #   int N: legacy uniform — (N, N, N) for enc1/enc2/enc3 (mirrored to
        #          decoder) plus 2 mid blocks (mid1+mid2).
        #   4-tuple (a, b, c, m): per-stage counts for (enc1, enc2, enc3, mid).
        #          Decoder mirrors the encoder counts (dec3=c, dec2=b, dec1=a).
        blocks_per_stage=2,
        # Per-stage channel multiplier on c_base, length 4 = (enc1, enc2, enc3, mid).
        # Default (1,2,4,8) reproduces the original width schedule.
        # SimpleDiffusion-style heavy bottleneck: try (1,2,4,4) or (1,2,2,2).
        stage_mult: tuple = (1, 2, 4, 8),
        c_out: int = 1,
        # Simple-Diffusion-style patch embed: drop spatial resolution by
        # `patch_size` at the very start (X only for ndim=2, X,Y for ndim=3).
        # T is always preserved. patch_size=1 disables (legacy behavior).
        # The matching unembed at the head is a strided ConvTranspose.
        patch_size: int = 1,
        # Heavy dropout applied only at the lowest-resolution stages
        # (enc3 / mid / dec3). High-res stages still use `dropout`. If None,
        # falls back to `dropout` (uniform — legacy behavior).
        dropout_low: Optional[float] = None,
        # NEW:
        use_temporal_attn: bool = True,
        temporal_attn_stages: tuple[str, ...] = ("enc1", "enc2", "enc3", "mid", "dec3", "dec2", "dec1"),  # ("enc3","mid","dec3") etc.
        temporal_max_tokens: int = 8388608,
        # Cross-channel (feature) attention. Models inter-channel coupling
        # at every spatial-temporal site, which matters when the denoiser
        # operates on multi-channel latents whose channels must evolve jointly.
        use_channel_attn: bool = False,
        channel_attn_stages: tuple[str, ...] = ("enc1", "enc2", "enc3", "mid", "dec3", "dec2", "dec1"),
        channel_attn_heads: int = 4,
        channel_attn_dim_head: int = 32,
        # Transolver-style spatial attention (learned slice tokens).
        # For each named stage, the SpatialAttention at that site is replaced
        # by a TransolverSpatialAttention. Only stages whose resolution is
        # enabled via attn_resolutions are built; transolver_stages just
        # picks the implementation for those. Empty tuple = all dense.
        transolver_stages: tuple[str, ...] = (),
        transolver_k=128,           # int -> broadcast; tuple parallel to transolver_stages -> per-stage K
        transolver_slice_dim: int = 64,
    ):
        super().__init__()
        self.ndim = ndim
        self.c_out = c_out

        # ---- Simple-Diffusion patch embed config ----
        self.patch_size = int(patch_size)
        if self.patch_size < 1:
            raise ValueError(f"patch_size must be >= 1, got {self.patch_size}")

        # ---- Resolve stage_mult and per-stage block counts ----
        if not isinstance(stage_mult, (tuple, list)) or len(stage_mult) != 4:
            raise ValueError(
                f"stage_mult must be a length-4 tuple (enc1,enc2,enc3,mid); got {stage_mult}"
            )
        stage_mult_t = tuple(int(m) for m in stage_mult)

        if isinstance(blocks_per_stage, (tuple, list)):
            if len(blocks_per_stage) != 4:
                raise ValueError(
                    f"blocks_per_stage tuple must have length 4 (enc1,enc2,enc3,mid); "
                    f"got {blocks_per_stage}"
                )
            bps = tuple(int(b) for b in blocks_per_stage)
        else:
            n = int(blocks_per_stage)
            bps = (n, n, n, 2)  # legacy: uniform enc/dec, 2 mid blocks
        if any(b < 1 for b in bps):
            raise ValueError(f"blocks_per_stage entries must be >= 1, got {bps}")
        self.stage_mult = stage_mult_t
        self.blocks_per_stage = bps
        # Resolve dropout policy: dropout_low overrides dropout at low-res stages.
        d_high = float(dropout)
        d_low = float(dropout if dropout_low is None else dropout_low)
        self.dropout_high = d_high
        self.dropout_low = d_low

        # Persist Transolver config so on_save_checkpoint / inference can read it.
        self.transolver_stages = tuple(transolver_stages)

        # Resolve transolver_k to a per-stage dict. Accept either an int
        # (same K for every listed stage) or a tuple/list with the same
        # length as transolver_stages (stage -> K by position).
        if isinstance(transolver_k, (tuple, list)):
            if len(transolver_k) != len(self.transolver_stages):
                raise ValueError(
                    f"transolver_k tuple length {len(transolver_k)} must match "
                    f"transolver_stages length {len(self.transolver_stages)} "
                    f"(transolver_stages={self.transolver_stages})"
                )
            self.transolver_k_map = {s: int(k) for s, k in zip(self.transolver_stages, transolver_k)}
        else:
            self.transolver_k_map = {s: int(transolver_k) for s in self.transolver_stages}

        # Keep the original input form (int or tuple) for checkpointing.
        self.transolver_k = transolver_k if isinstance(transolver_k, int) else tuple(int(k) for k in transolver_k)
        self.transolver_slice_dim = int(transolver_slice_dim)

        _ts = set(self.transolver_stages)
        _tk_map = self.transolver_k_map
        _tsd = self.transolver_slice_dim

        def _make_spatial_attn(stage_name: str, channels: int):
            if stage_name in _ts:
                return TransolverSpatialAttention(
                    ndim, channels, heads, dim_head,
                    num_slices=_tk_map[stage_name], slice_dim=_tsd,
                )
            return SpatialAttention(ndim, channels, heads, dim_head)

        Conv = nn.Conv2d if ndim == 2 else (_conv(ndim))
        # Per-stage channel widths from stage_mult.
        chs = [int(c_base * m) for m in stage_mult_t]

        # Spatial-only down/upsampling so T is preserved across the U-Net.
        # For rolling-frame denoising, pooling T destroys per-frame sigma
        # conditioning and breaks causality.
        # ---- Patch embed: strided conv that drops spatial res by `patch_size`
        # at the very start, preserving T. The matching head is a strided
        # ConvTranspose that maps chs[0] -> c_out and restores resolution. At
        # patch_size=1 we keep the legacy path (no patch embed, 1x1 head).
        P = self.patch_size
        if ndim == 2:
            if P > 1:
                self.patch_embed = nn.Conv2d(c_in, chs[0], kernel_size=(1, P), stride=(1, P))
                self.patch_unembed = nn.ConvTranspose2d(chs[0], c_out, kernel_size=(1, P), stride=(1, P))
            else:
                self.patch_embed = None
                self.patch_unembed = None
            self.down1 = DownsampleX2D(chs[0])
            self.down2 = DownsampleX2D(chs[1])
            self.down3 = DownsampleX2D(chs[2])
            self.up3   = UpsampleX2D(chs[3], chs[2])
            self.up2   = UpsampleX2D(chs[2], chs[1])
            self.up1   = UpsampleX2D(chs[1], chs[0])
        elif ndim == 3:
            if P > 1:
                self.patch_embed = nn.Conv3d(c_in, chs[0], kernel_size=(1, P, P), stride=(1, P, P))
                self.patch_unembed = nn.ConvTranspose3d(chs[0], c_out, kernel_size=(1, P, P), stride=(1, P, P))
            else:
                self.patch_embed = None
                self.patch_unembed = None
            self.down1 = DownsampleXY3D(chs[0])
            self.down2 = DownsampleXY3D(chs[1])
            self.down3 = DownsampleXY3D(chs[2])
            self.up3   = UpsampleXY3D(chs[3], chs[2])
            self.up2   = UpsampleXY3D(chs[2], chs[1])
            self.up1   = UpsampleXY3D(chs[1], chs[0])
        else:
            raise ValueError(f"UNetDenoiser supports ndim in (2, 3); got {ndim}")

        # First encoder block consumes c_in directly only when there is no
        # patch embed; otherwise the patch embed has already produced chs[0].
        enc1_in = chs[0] if self.patch_embed is not None else c_in
        # Per-stage block counts (enc1, enc2, enc3, mid).
        b_enc1, b_enc2, b_enc3, b_mid = bps

        # --- encoder blocks (reuse your ResBlockFiLM) ---
        # SimpleDiffusion dropout policy: heavy dropout only at low-res stages
        # (enc3, mid, dec3). High-res stages (enc1/enc2/dec1/dec2) keep
        # `dropout` (typically 0). When dropout_low is None, this collapses
        # to uniform dropout (legacy behavior).
        self.enc1 = nn.ModuleList([ResBlockFiLM(ndim, enc1_in if i==0 else chs[0], chs[0], diff_emb_dim, pde_emb_dim, d_high)
                                   for i in range(b_enc1)])
        self.attn1 = _make_spatial_attn("enc1", chs[0]) if (2 in attn_resolutions or 1 in attn_resolutions) else None

        self.enc2 = nn.ModuleList([ResBlockFiLM(ndim, chs[0] if i==0 else chs[1], chs[1], diff_emb_dim, pde_emb_dim, d_high)
                                   for i in range(b_enc2)])
        self.attn2 = _make_spatial_attn("enc2", chs[1]) if (4 in attn_resolutions) else None

        self.enc3 = nn.ModuleList([ResBlockFiLM(ndim, chs[1] if i==0 else chs[2], chs[2], diff_emb_dim, pde_emb_dim, d_low)
                                   for i in range(b_enc3)])
        self.attn3 = _make_spatial_attn("enc3", chs[2]) if (8 in attn_resolutions) else None

        # --- temporal attention modules (work for [B,C,T,X] and [B,C,T,X,Y]) ---
        self.use_temporal_attn = bool(use_temporal_attn)
        if self.use_temporal_attn:
            self.tattn_enc3 = TemporalAttentionTX(chs[2], heads=heads, dim_head=dim_head, max_tokens=temporal_max_tokens) if ("enc3" in temporal_attn_stages) else None
            self.tattn_mid  = TemporalAttentionTX(chs[3], heads=heads, dim_head=dim_head, max_tokens=temporal_max_tokens) if ("mid"  in temporal_attn_stages) else None
            self.tattn_dec3 = TemporalAttentionTX(chs[2], heads=heads, dim_head=dim_head, max_tokens=temporal_max_tokens) if ("dec3" in temporal_attn_stages) else None
        else:
            self.tattn_enc3 = self.tattn_mid = self.tattn_dec3 = None

        # --- cross-channel (feature) attention modules ---
        self.use_channel_attn = bool(use_channel_attn)
        if self.use_channel_attn:
            ca_h = int(channel_attn_heads)
            ca_d = int(channel_attn_dim_head)
            self.cattn_enc1 = ChannelAttention(chs[0], heads=ca_h, dim_head=ca_d) if ("enc1" in channel_attn_stages) else None
            self.cattn_enc2 = ChannelAttention(chs[1], heads=ca_h, dim_head=ca_d) if ("enc2" in channel_attn_stages) else None
            self.cattn_enc3 = ChannelAttention(chs[2], heads=ca_h, dim_head=ca_d) if ("enc3" in channel_attn_stages) else None
            self.cattn_mid  = ChannelAttention(chs[3], heads=ca_h, dim_head=ca_d) if ("mid"  in channel_attn_stages) else None
            self.cattn_dec3 = ChannelAttention(chs[2], heads=ca_h, dim_head=ca_d) if ("dec3" in channel_attn_stages) else None
            self.cattn_dec2 = ChannelAttention(chs[1], heads=ca_h, dim_head=ca_d) if ("dec2" in channel_attn_stages) else None
            self.cattn_dec1 = ChannelAttention(chs[0], heads=ca_h, dim_head=ca_d) if ("dec1" in channel_attn_stages) else None
        else:
            self.cattn_enc1 = self.cattn_enc2 = self.cattn_enc3 = None
            self.cattn_mid  = None
            self.cattn_dec3 = self.cattn_dec2 = self.cattn_dec1 = None

        # --- mid: stack of b_mid ResBlocks, attention applied once after the
        # first block (which also widens chs[2] -> chs[3]). Remaining blocks
        # are chs[3] -> chs[3]. Heavy capacity for SimpleDiffusion lives here.
        mid_blocks = [ResBlockFiLM(ndim, chs[2], chs[3], diff_emb_dim, pde_emb_dim, d_low)]
        for _ in range(b_mid - 1):
            mid_blocks.append(ResBlockFiLM(ndim, chs[3], chs[3], diff_emb_dim, pde_emb_dim, d_low))
        self.mid_blocks = nn.ModuleList(mid_blocks)
        self.mid_attn = _make_spatial_attn("mid", chs[3]) if (16 in attn_resolutions) else None

        # --- decoder (mirrors encoder block counts) ---
        self.dec3 = nn.ModuleList([ResBlockFiLM(ndim, chs[2]*(2 if i==0 else 1), chs[2], diff_emb_dim, pde_emb_dim, d_low)
                                   for i in range(b_enc3)])
        self.dec_attn3 = _make_spatial_attn("dec3", chs[2]) if (8 in attn_resolutions) else None

        self.dec2 = nn.ModuleList([ResBlockFiLM(ndim, chs[1]*(2 if i==0 else 1), chs[1], diff_emb_dim, pde_emb_dim, d_high)
                                   for i in range(b_enc2)])
        self.dec_attn2 = _make_spatial_attn("dec2", chs[1]) if (4 in attn_resolutions) else None

        self.dec1 = nn.ModuleList([ResBlockFiLM(ndim, chs[0]*(2 if i==0 else 1), chs[0], diff_emb_dim, pde_emb_dim, d_high)
                                   for i in range(b_enc1)])
        self.dec_attn1 = _make_spatial_attn("dec1", chs[0]) if (2 in attn_resolutions or 1 in attn_resolutions) else None

        # When patch_unembed is in use, it produces c_out at the original
        # resolution; the 1x1 head is replaced by it. Otherwise legacy 1x1.
        if self.patch_unembed is None:
            self.out = Conv(chs[0], c_out, 1)
        else:
            self.out = None

    def _resize_to_match(self, x, target_shape):
        if x.shape[2:] == target_shape:
            return x
        # for ndim==2, tensor is [B,C,T,X]
        return F.interpolate(x, size=target_shape, mode="nearest")

    def forward(self, x, diff_emb, pde_emb=None):
        hs = []
        # SimpleDiffusion-style patch embed: drop spatial resolution by
        # `patch_size` (X only for ndim=2, X,Y for ndim=3) before the U-Net
        # body, so all stages run at low resolution. T is preserved.
        if self.patch_embed is not None:
            x = self.patch_embed(x)
        h = x

        for block in self.enc1:
            h = block(h, diff_emb, pde_emb)
        if self.attn1 is not None:
            h = self.attn1(h)
        if self.cattn_enc1 is not None:
            h = self.cattn_enc1(h)
        hs.append(h)
        h = self.down1(h)

        for block in self.enc2:
            h = block(h, diff_emb, pde_emb)
        if self.attn2 is not None:
            h = self.attn2(h)
        if self.cattn_enc2 is not None:
            h = self.cattn_enc2(h)
        hs.append(h)
        h = self.down2(h)

        for block in self.enc3:
            h = block(h, diff_emb, pde_emb)
        if self.attn3 is not None:
            h = self.attn3(h)
        if self.cattn_enc3 is not None:
            h = self.cattn_enc3(h)
        if self.tattn_enc3 is not None:
            h = self.tattn_enc3(h)
        hs.append(h)
        h = self.down3(h)

        # mid: first block widens chs[2]->chs[3]; attn runs once after it;
        # remaining blocks (if any) operate at chs[3].
        h = self.mid_blocks[0](h, diff_emb, pde_emb)
        if self.mid_attn is not None:
            h = self.mid_attn(h)
        if self.cattn_mid is not None:
            h = self.cattn_mid(h)
        if self.tattn_mid is not None:
            h = self.tattn_mid(h)
        for blk in self.mid_blocks[1:]:
            h = blk(h, diff_emb, pde_emb)

        # dec3
        h = self.up3(h)
        skip = hs.pop()
        h = self._resize_to_match(h, skip.shape[2:])
        h = torch.cat([h, skip], dim=1)
        for block in self.dec3:
            h = block(h, diff_emb, pde_emb)
        if self.dec_attn3 is not None:
            h = self.dec_attn3(h)
        if self.cattn_dec3 is not None:
            h = self.cattn_dec3(h)
        if self.tattn_dec3 is not None:
            h = self.tattn_dec3(h)

        # dec2
        h = self.up2(h)
        skip = hs.pop()
        h = self._resize_to_match(h, skip.shape[2:])
        h = torch.cat([h, skip], dim=1)
        for block in self.dec2:
            h = block(h, diff_emb, pde_emb)
        if self.dec_attn2 is not None:
            h = self.dec_attn2(h)
        if self.cattn_dec2 is not None:
            h = self.cattn_dec2(h)

        # dec1
        h = self.up1(h)
        skip = hs.pop()
        h = self._resize_to_match(h, skip.shape[2:])
        h = torch.cat([h, skip], dim=1)
        for block in self.dec1:
            h = block(h, diff_emb, pde_emb)
        if self.dec_attn1 is not None:
            h = self.dec_attn1(h)
        if self.cattn_dec1 is not None:
            h = self.cattn_dec1(h)

        if self.patch_unembed is not None:
            return self.patch_unembed(h)
        return self.out(h)

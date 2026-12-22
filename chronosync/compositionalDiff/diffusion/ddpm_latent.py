# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

from __future__ import annotations

from typing import Optional, Tuple, Dict, Any
import torch, torch.nn as nn, torch.nn.functional as F
from compositionalDiff.utils.utils import sinusoidal_embedding
import numpy as np

def _build_time_embeddings(
    diff_idx: torch.Tensor,
    emb_dim: int,
    *,
    pde_idx: Optional[torch.Tensor] = None,
    pde_emb_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Create diffusion and optional PDE sinusoidal embeddings."""
    diff_emb = sinusoidal_embedding(diff_idx.float() + 1.0, emb_dim)
    pde_emb = None
    if pde_idx is not None:
        if pde_emb_dim is None:
            raise ValueError("pde_emb_dim must be provided when pde_idx is set")
        pde_emb = sinusoidal_embedding(pde_idx.float() + 1.0, pde_emb_dim)
    return diff_emb, pde_emb

def _relative_normalize(loss_scalar: torch.Tensor, ref: torch.Tensor, eps: float) -> torch.Tensor:
    # normalize to a dimensionless ratio ~ MSE / signal_power (robust across scales)
    denom = ref.pow(2).mean().detach().clamp_min(eps)
    return loss_scalar / denom

def rolling_diffusion_loss_eps_2d(
    model,
    ddpm,
    x0: torch.Tensor,
    cond: torch.Tensor,
    *,
    emb_dim: int = 128,
    roll_steps: int = 16,
    min_snr: bool = False,
    beta: float = 0.1,
    n_cln: int = 0,
    pde_t_idx: Optional[torch.Tensor] = None,
    pde_emb_dim: Optional[int] = None,
    conditioning_noise: bool = False,

    # ---- staging controls (critical) ----
    train_x_ae: bool = False,             # False during DDPM stage
    train_cond_encoder: bool = True,      # True during DDPM stage
    current_epoch: Optional[int] = None,
    ae_freeze_after_epoch: Optional[int] = None,

    # ---- loss weights ----
    lambda_eps: float = 1.0,
    lambda_x0_recon: float = 0.0,         # optional extra loss; usually 0 in DDPM stage

    # ---- scaling / normalization ----
    normalize_terms: bool = False,
    norm_eps: float = 1e-8,
    recon_loss_type: str = "mse",         # "mse" or "l1"

    return_components: bool = False,
) -> torch.Tensor:
    """
    Option A (joint latent, 2D only):
      x0  : [B, Cx, T, X]     (Cx=2 for [u,v])
      cond: [B, Cc, T, X]     (Cc=2 for [cond,init])

    Key requirement:
      - You MUST allow gradients through model.encode_cond during DDPM training,
        even when model.encode_x is frozen.

    This function implements that by separating:
      - train_x_ae (encode_x/decode_x grad)
      - train_cond_encoder (encode_cond grad)
    """
    device = x0.device

    # --- shape checks (2D only) ---
    if x0.ndim != 4 or cond.ndim != 4:
        raise ValueError(f"Expected x0,cond with shape [B,C,T,X]. Got x0={tuple(x0.shape)} cond={tuple(cond.shape)}")

    B, Cx, T, X = x0.shape
    _, Cc, Tc, Xc = cond.shape
    if (Tc, Xc) != (T, X):
        raise ValueError(f"cond mismatch: x0(T,X)=({T},{X}) cond(T,X)=({Tc},{Xc})")

    # ---- AE train active? ----
    x_ae_train_active = bool(train_x_ae)
    if x_ae_train_active and (ae_freeze_after_epoch is not None) and (current_epoch is not None):
        if current_epoch >= int(ae_freeze_after_epoch):
            x_ae_train_active = False

    # --- window selection ---
    W = min(int(roll_steps), int(T))
    if not (0 <= int(n_cln) < int(W)):
        raise ValueError(f"Need 0 <= n_cln < W. Got n_cln={n_cln}, W={W}")

    t0 = torch.randint(0, T - W + 1, (1,), device=device).item() if T > W else 0
    x_win = x0[:, :, t0:t0 + W, :]        # [B,Cx,W,X]
    c_win = cond[:, :, t0:t0 + W, :]      # [B,Cc,W,X]

    # --- encode ---
    # x latent (freeze in DDPM stage)
    if x_ae_train_active:
        z_win = model.encode_x(x_win)
    else:
        with torch.no_grad():
            z_win = model.encode_x(x_win)

    # cond latent (train jointly with DDPM unless explicitly disabled)
    if train_cond_encoder:
        zc_win = model.encode_cond(c_win)
    else:
        with torch.no_grad():
            zc_win = model.encode_cond(c_win)

    # --- schedules ---
    S = ddpm.alphas_cumprod.shape[0]
    t = torch.rand(B, device=device)  # [B]
    y = torch.bernoulli(torch.full((B,), float(beta), device=device))  # [B]

    w = torch.arange(W, device=device).view(1, W).expand(B, W)
    W_eff = W - int(n_cln)
    w_eff = w - int(n_cln)

    t_lin_w = ((w_eff + t.view(B, 1)) / max(W_eff, 1)).clamp(0.0, 1.0)
    t_init_w = (w_eff / max(W_eff, 1) + t.view(B, 1)).clamp(0.0, 1.0)
    t_w = torch.where(y.view(B, 1) == 1, t_init_w, t_lin_w)  # [B,W]

    t_idx_global = (t * (S - 1)).clamp(0, S - 1).long()    # [B]
    t_idx = (t_w * (S - 1)).clamp(0, S - 1).long()         # [B,W]

    # --- noise in latent space ---
    a_bar = ddpm.alphas_cumprod[t_idx]  # [B,W]
    tail_ones = [1] * (z_win.dim() - 3)  # dims after [B,C,W] is [X’]

    alpha = a_bar.sqrt().view(B, 1, W, *tail_ones)
    sigma = (1.0 - a_bar).sqrt().view(B, 1, W, *tail_ones)

    eps = torch.randn_like(z_win)
    z_t = alpha * z_win + sigma * eps

    if conditioning_noise:
        eps_c = torch.randn_like(zc_win)
        zc_t = alpha * zc_win + sigma * eps_c
    else:
        zc_t = zc_win

    z_in = torch.cat([z_t, zc_t], dim=1)

    # --- embeddings ---
    if pde_t_idx is not None and not torch.is_tensor(pde_t_idx):
        raise TypeError("pde_t_idx must be a tensor when provided")
    if pde_t_idx is not None:
        pde_t_idx = pde_t_idx.to(device=device)

    t_emb, pde_emb = _build_time_embeddings(
        t_idx_global,
        emb_dim=emb_dim,
        pde_idx=pde_t_idx,
        pde_emb_dim=pde_emb_dim,
    )

    # --- predict eps ---
    eps_pred = model.denoise_latent(z_in, t_emb, pde_emb)
    if eps_pred.shape != z_win.shape:
        raise RuntimeError(f"eps_pred shape {tuple(eps_pred.shape)} != z_win {tuple(z_win.shape)}")

    # --- mask ---
    mask = (t_w > 0.0) & (t_w < 1.0)                 # [B,W]
    mask_exp = mask.view(B, 1, W, *tail_ones)        # broadcast

    # --- eps loss ---
    err = (eps_pred - eps).pow(2)
    if min_snr:
        snr = a_bar / (1.0 - a_bar + 1e-8)  # [B,W]
        weights = torch.clamp(snr, max=5.0) / (snr + 1e-8)
        weights = weights.view(B, 1, W, *tail_ones)
        err = weights * err

    loss_eps = (err * mask_exp).sum() / (mask_exp.sum() + 1e-8)

    if normalize_terms:
        denom_eps = (eps.pow(2) * mask_exp).sum().detach() / (mask_exp.sum().detach() + 1e-8)
        denom_eps = denom_eps.clamp_min(float(norm_eps))
        loss_eps = loss_eps / denom_eps

    # --- optional x0 recon (rarely needed; default 0) ---
    if recon_loss_type.lower() == "mse":
        rec_fn = lambda a, b: (a - b).pow(2).mean()
    elif recon_loss_type.lower() == "l1":
        rec_fn = lambda a, b: (a - b).abs().mean()
    else:
        raise ValueError(f"Unknown recon_loss_type='{recon_loss_type}'")

    loss_x0r = torch.tensor(0.0, device=device)
    if float(lambda_x0_recon) > 0.0:
        z0_hat = (z_t - sigma * eps_pred) / (alpha + 1e-8)
        x0_hat = model.decode_x(z0_hat, target_shape=x_win.shape)
        loss_x0r = rec_fn(x0_hat, x_win)
        if normalize_terms:
            loss_x0r = _relative_normalize(loss_x0r, x_win, eps=float(norm_eps))

    total = float(lambda_eps) * loss_eps + float(lambda_x0_recon) * loss_x0r

    if return_components:
        return total, {
            "loss_total": total.detach(),
            "loss_eps": loss_eps.detach(),
            "loss_x0_recon": loss_x0r.detach(),
            "x_ae_train_active": torch.tensor(float(x_ae_train_active), device=device),
            "train_cond_encoder": torch.tensor(float(train_cond_encoder), device=device),
        }

    return total

# def diffusion_loss_eps_latent_2d(
#     model,
#     ddpm,
#     x0: torch.Tensor,                 # [B, Cx, T, X]
#     cond: torch.Tensor,               # [B, Cc, T, X]
#     *,
#     emb_dim: int = 128,
#     pde_emb_dim: Optional[int] = None,
#     min_snr: bool = False,
#     pde_t_idx: Optional[torch.Tensor] = None,
#     conditioning_noise: bool = False,

#     # ---- staging controls (match your rolling latent loss style) ----
#     train_x_ae: bool = False,         # False during DDPM stage
#     train_cond_encoder: bool = True,  # True during DDPM stage

#     # ---- optional debugging ----
#     return_components: bool = False,
# ) -> torch.Tensor:
#     """
#     Classic DDPM epsilon objective in *latent-x* space:

#       z_t = sqrt(a_bar) * z0 + sqrt(1-a_bar) * eps
#       loss = E[ || eps_pred(z_t, zc_t, t) - eps ||^2 ]

#     where:
#       z0  = model.encode_x(x0)        (latent for x)
#       zc0 = model.encode_cond(cond)   (latent for conditioning)

#     This mirrors your original-space diffusion_loss_eps, but operates on latents
#     and calls model.denoise_latent(...).

#     Assumptions:
#       - x0 and cond are already normalized in pixel space if you use normalization.
#       - model.encode_x / encode_cond produce [B, zC*, T, X'] and share the same
#         downsample factor in X.
#     """
#     device = x0.device
#     if x0.ndim != 4 or cond.ndim != 4:
#         raise ValueError(f"Expected x0,cond as [B,C,T,X]. Got x0={tuple(x0.shape)} cond={tuple(cond.shape)}")
#     B, _, T, X = x0.shape
#     if cond.shape[0] != B or cond.shape[2] != T or cond.shape[3] != X:
#         raise ValueError(f"cond must match x0 in [B,T,X]. Got x0={tuple(x0.shape)} cond={tuple(cond.shape)}")

#     # ---- Encode (optionally freezing x AE and/or cond encoder) ----
#     if train_x_ae:
#         z0 = model.encode_x(x0)
#     else:
#         with torch.no_grad():
#             z0 = model.encode_x(x0)

#     if train_cond_encoder:
#         zc0 = model.encode_cond(cond)
#     else:
#         with torch.no_grad():
#             zc0 = model.encode_cond(cond)

#     # shape sanity: [B, zCx, T, X'] and [B, zCc, T, X']
#     if z0.ndim != 4 or zc0.ndim != 4:
#         raise RuntimeError(f"Expected latent tensors [B,zC,T,X']. Got z0={tuple(z0.shape)} zc0={tuple(zc0.shape)}")
#     if z0.shape[0] != B or zc0.shape[0] != B or z0.shape[2] != zc0.shape[2] or z0.shape[3] != zc0.shape[3]:
#         raise RuntimeError(f"Latent shape mismatch. z0={tuple(z0.shape)} zc0={tuple(zc0.shape)}")

#     # ---- Sample diffusion step ----
#     S = int(ddpm.alphas_cumprod.shape[0])
#     t_idx = torch.randint(0, S, (B,), device=device)                  # [B]
#     a_bar = ddpm.alphas_cumprod[t_idx].to(device=device)              # [B]

#     # expand to latent shape (broadcast over [zC, T, X'])
#     alpha = a_bar.sqrt().view(B, 1, 1, 1)
#     sigma = (1.0 - a_bar).sqrt().view(B, 1, 1, 1)

#     # ---- Noise latent-x ----
#     eps = torch.randn_like(z0)
#     z_t = alpha * z0 + sigma * eps

#     # ---- Optionally noise latent conditioning ----
#     if conditioning_noise:
#         eps_c = torch.randn_like(zc0)
#         zc_t = alpha * zc0 + sigma * eps_c
#     else:
#         zc_t = zc0

#     # ---- Build model input and embeddings ----
#     z_in = torch.cat([z_t, zc_t], dim=1)                              # [B, zCx+zCc, T, X']

#     if pde_t_idx is not None and not torch.is_tensor(pde_t_idx):
#         raise TypeError("pde_t_idx must be a tensor when provided")
#     if pde_t_idx is not None:
#         pde_t_idx = pde_t_idx.to(device=device)

#     t_emb, pde_emb = _build_time_embeddings(
#         t_idx,
#         emb_dim=emb_dim,
#         pde_idx=pde_t_idx,
#         pde_emb_dim=pde_emb_dim,
#     )

#     eps_pred = model.denoise_latent(z_in, t_emb, pde_emb)             # [B, zCx, T, X']
#     if eps_pred.shape != z0.shape:
#         raise RuntimeError(f"eps_pred shape {tuple(eps_pred.shape)} != z0 shape {tuple(z0.shape)}")

#     # ---- Loss ----
#     if min_snr:
#         snr = a_bar / (1.0 - a_bar + 1e-8)                            # [B]
#         w = torch.clamp(snr, max=5.0) / (snr + 1e-8)                  # [B]
#         w = w.view(B, 1, 1, 1)                                        # broadcast
#         loss = (w * (eps_pred - eps).pow(2)).mean()
#     else:
#         loss = (eps_pred - eps).pow(2).mean()

#     if return_components:
#         return loss, {
#             "loss": loss.detach(),
#             "t_idx": t_idx.detach(),
#             "a_bar": a_bar.detach(),
#             "conditioning_noise": torch.tensor(float(conditioning_noise), device=device),
#             "min_snr": torch.tensor(float(min_snr), device=device),
#             "train_x_ae": torch.tensor(float(train_x_ae), device=device),
#             "train_cond_encoder": torch.tensor(float(train_cond_encoder), device=device),
#         }

#     return loss

# def diffusion_loss_eps_latent_2d(
#     model,        # LatentAEUNetDenoiserSpatial2D
#     ddpm,         # DDPMConditional
#     x0: torch.Tensor,    # [B,2,T,X] (assumed already normalized in x-space if you do that in training)
#     cond: torch.Tensor,  # [B,2,T,X] where cond[:,0]=GRF field (either u or v), cond[:,1]=init
#     *,
#     prescribed_is_u: torch.Tensor,  # [B] bool/int/float; 1 => GRF is u, 0 => GRF is v
#     emb_dim: int = 128,
#     pde_emb_dim: Optional[int] = None,
#     min_snr: bool = False,
#     pde_t_idx: Optional[torch.Tensor] = None,
#     conditioning_noise: bool = False,

#     # AE freezing behavior (match your latent rolling loss style)
#     train_x_ae: bool = False,
#     train_cond_encoder: bool = True,
# ) -> torch.Tensor:
#     """
#     Classic DDPM eps loss but in latent space (2D tensors [B,C,T,X]) with a
#     conditioning indicator channel that disambiguates which variable is prescribed.

#     Requires cond_encoder input channels = 3 (GRF, init, is_u_prescribed).
#     """
#     if x0.ndim != 4 or cond.ndim != 4:
#         raise ValueError(f"Expected x0,cond [B,C,T,X]. Got x0={tuple(x0.shape)} cond={tuple(cond.shape)}")
#     B, Cx, T, X = x0.shape
#     if Cx != 2:
#         raise ValueError(f"Expected x0 with C=2 for [u,v]. Got C={Cx}")
#     if cond.shape[0] != B or cond.shape[2:] != (T, X) or cond.shape[1] != 2:
#         raise ValueError(f"Expected cond [B,2,T,X] matching x0. Got cond={tuple(cond.shape)}")

#     device = x0.device
#     prescribed_is_u = prescribed_is_u.to(device=device)
#     if prescribed_is_u.ndim != 1 or prescribed_is_u.shape[0] != B:
#         raise ValueError(f"prescribed_is_u must be [B]. Got {tuple(prescribed_is_u.shape)}")

#     # --- build indicator channel in pixel space: [B,1,T,X] ---
#     ind = prescribed_is_u.float().view(B, 1, 1, 1).expand(B, 1, T, X)

#     # --- augmented conditioning: [B,3,T,X] ---
#     cond_plus = torch.cat([cond, ind], dim=1)

#     # --- encode x0 and cond ---
#     if train_x_ae:
#         z0 = model.encode_x(x0)
#     else:
#         with torch.no_grad():
#             z0 = model.encode_x(x0)

#     if train_cond_encoder:
#         zc = model.encode_cond(cond_plus)
#     else:
#         with torch.no_grad():
#             zc = model.encode_cond(cond_plus)

#     # --- sample diffusion timestep ---
#     S = ddpm.alphas_cumprod.shape[0]
#     t_idx = torch.randint(0, S, (B,), device=device)

#     a_bar = ddpm.alphas_cumprod[t_idx]  # [B]
#     alpha = a_bar.sqrt().view(B, 1, 1, 1)
#     sigma = (1.0 - a_bar).sqrt().view(B, 1, 1, 1)

#     # --- forward noising in latent-x space ---
#     eps = torch.randn_like(z0)
#     z_t = alpha * z0 + sigma * eps

#     # optionally noise conditioning latents (usually keep False unless you trained it that way)
#     if conditioning_noise:
#         eps_c = torch.randn_like(zc)
#         zc_t = alpha * zc + sigma * eps_c
#     else:
#         zc_t = zc

#     # --- embeddings ---
#     if pde_t_idx is not None and not torch.is_tensor(pde_t_idx):
#         raise TypeError("pde_t_idx must be a tensor when provided")
#     if pde_t_idx is not None:
#         pde_t_idx = pde_t_idx.to(device=device)

#     t_emb, pde_emb = _build_time_embeddings(
#         t_idx,
#         emb_dim=emb_dim,
#         pde_idx=pde_t_idx,
#         pde_emb_dim=pde_emb_dim,
#     )

#     # --- predict eps in latent ---
#     z_in = torch.cat([z_t, zc_t], dim=1)          # [B, zCx+zCc, T, X']
#     eps_pred = model.denoise_latent(z_in, t_emb, pde_emb)

#     if eps_pred.shape != z0.shape:
#         raise RuntimeError(f"eps_pred {tuple(eps_pred.shape)} must match z0 {tuple(z0.shape)}")

#     # --- loss ---
#     if min_snr:
#         snr = a_bar / (1.0 - a_bar + 1e-8)                    # [B]
#         w = torch.clamp(snr, max=5.0) / (snr + 1e-8)          # [B]
#         w = w.view(B, 1, 1, 1)
#         loss = (w * (eps_pred - eps).pow(2)).mean()
#     else:
#         loss = (eps_pred - eps).pow(2).mean()

#     return loss


def diffusion_loss_eps_latent_2d(
    model,
    ddpm,
    x0: torch.Tensor,           # [B,2,T,X]
    cond: torch.Tensor,         # [B,2,T,X] (GRF, init)
    *,
    prescribed_is_u: torch.Tensor,  # [B] {0,1}
    emb_dim: int = 128,
    pde_emb_dim: Optional[int] = None,
    min_snr: bool = False,
    pde_t_idx: Optional[torch.Tensor] = None,
    conditioning_noise: bool = False,
    train_x_ae: bool = False,
    train_cond_encoder: bool = True,
) -> torch.Tensor:

    # --- checks omitted for brevity (same as your code) ---

    device = x0.device
    prescribed_is_u = prescribed_is_u.to(device=device)

    # --- encode x0 and cond (no indicator channel) ---
    if train_x_ae:
        z0 = model.encode_x(x0)
    else:
        with torch.no_grad():
            z0 = model.encode_x(x0)

    if train_cond_encoder:
        zc = model.encode_cond(cond)   # expect cond_encoder input channels = 2 now
    else:
        with torch.no_grad():
            zc = model.encode_cond(cond)

    # --- sample diffusion timestep ---
    S = ddpm.alphas_cumprod.shape[0]
    t_idx = torch.randint(0, S, (x0.shape[0],), device=device)
    a_bar = ddpm.alphas_cumprod[t_idx]  # [B]
    alpha = a_bar.sqrt().view(-1, 1, 1, 1)
    sigma = (1.0 - a_bar).sqrt().view(-1, 1, 1, 1)

    # --- forward noising in latent-x space ---
    eps = torch.randn_like(z0)
    z_t = alpha * z0 + sigma * eps

    if conditioning_noise:
        eps_c = torch.randn_like(zc)
        zc_t = alpha * zc + sigma * eps_c
    else:
        zc_t = zc

    # --- embeddings ---
    t_emb, pde_emb = _build_time_embeddings(
        t_idx,
        emb_dim=emb_dim,
        pde_idx=pde_t_idx,
        pde_emb_dim=pde_emb_dim,
    )

    # --- binary flag embedding; add to t_emb ---
    # Option A: nn.Embedding(2, emb_dim) inside model, accessed via model.flag_embed
    # Option B: quick inline one-hot -> linear
    flag = prescribed_is_u.long()                        # [B]
    # one-hot: [B,2]
    onehot = torch.nn.functional.one_hot(flag, num_classes=2).float()
    # project to emb_dim
    # (Define once in model init: self.flag_proj = nn.Linear(2, emb_dim))
    flag_emb = model.flag_proj(onehot)                   # [B,emb_dim]
    # fuse (add is simplest; cat if your UNet expects a bigger conditioning vector)
    t_emb = t_emb + flag_emb

    # --- predict eps ---
    z_in = torch.cat([z_t, zc_t], dim=1)
    eps_pred = model.denoise_latent(z_in, t_emb, pde_emb)

    # --- loss ---
    if min_snr:
        snr = a_bar / (1.0 - a_bar + 1e-8)
        w = torch.clamp(snr, max=5.0) / (snr + 1e-8)
        w = w.view(-1, 1, 1, 1)
        loss = (w * (eps_pred - eps).pow(2)).mean()
    else:
        loss = (eps_pred - eps).pow(2).mean()

    return loss


def make_beta_schedule(S, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, S)

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)

class DDPMConditional(nn.Module):
    def __init__(self, model, steps=250, device="None"):
        super().__init__()
        self.model = model
        self.S = steps
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            # elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
            #     device = torch.device("mps")
            else:
                device = torch.device("cpu")
        betas = make_beta_schedule(steps).to(device) # cosine_beta_schedule(steps).to(device) #
        alphas = 1. - betas
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', torch.cumprod(alphas, dim=0))

        # ---- register normalization buffers ONCE (empty by default) ----
        self.register_buffer("mu_c", torch.zeros(0, device=device), persistent=True)
        self.register_buffer("sd_c", torch.zeros(0, device=device), persistent=True)
        self.register_buffer("mu_o", torch.zeros(0, device=device), persistent=True)
        self.register_buffer("sd_o", torch.zeros(0, device=device), persistent=True)
        self.register_buffer("_stats_set", torch.tensor(False, device=device), persistent=True)

    @property
    def has_normalization_stats(self) -> bool:
        return bool(self._stats_set.item())

    def _diffusion_emb_dim(self) -> int:
        return int(getattr(self.model, "diff_emb_dim", 128))

    def set_normalization_stats(self, mu_c, sd_c, mu_o, sd_o):
        """Store normalization statistics as buffers for later use."""
        device = self.betas.device

        def _prepare(stat):
            if stat is None:
                return torch.zeros(0, device=device)
            if not torch.is_tensor(stat):
                stat = torch.as_tensor(stat, dtype=torch.float32, device=device)
            else:
                stat = stat.detach().to(device=device, dtype=torch.float32)
            return stat.clone()

        mu_c_t = _prepare(mu_c)
        sd_c_t = _prepare(sd_c)
        mu_o_t = _prepare(mu_o)
        sd_o_t = _prepare(sd_o)

        # IMPORTANT: assign to already-registered buffers (keeps them in state_dict)
        self.mu_c = mu_c_t
        self.sd_c = sd_c_t
        self.mu_o = mu_o_t
        self.sd_o = sd_o_t

        has_stats = all(t.numel() > 0 for t in (mu_c_t, sd_c_t, mu_o_t, sd_o_t))
        self._stats_set = torch.tensor(has_stats, device=device, dtype=torch.bool)

    def _broadcast(self, stats, like):
        shape = [1, stats.numel()] + [1] * (like.dim() - 2)
        return stats.view(*shape)

    def normalize_conditioning(self, cond):
        if not self.has_normalization_stats:
            return cond
        mu = self._broadcast(self.mu_c, cond)
        sd = self._broadcast(self.sd_c, cond)
        return (cond - mu) / (sd + 1e-8)

    def denormalize_output(self, out):
        if not self.has_normalization_stats:
            return out
        mu = self._broadcast(self.mu_o, out)
        sd = self._broadcast(self.sd_o, out)
        return out * sd + mu

    def add_noise(self, x0, s, noise):
        a_bar = self.alphas_cumprod[s].view(-1, *([1]*(x0.dim()-1)))
        return torch.sqrt(a_bar)*x0 + torch.sqrt(1-a_bar)*noise

    def infer_field(self, xs, s, pred):
        a_bar = self.alphas_cumprod[s].view(-1, *([1]*(xs.dim()-1)))
        return (xs - torch.sqrt(1.0 - a_bar)*pred) / torch.sqrt(a_bar)

    def loss(self, x0, cond):
        B = x0.shape[0]
        s = torch.randint(0, self.S, (B,), device=x0.device)  # timestep
        noise = torch.randn_like(x0)
        x_s = self.add_noise(x0, s, noise)
        # concat conditioning:
        x_in = torch.cat([x_s, cond], dim=1)
        # time embedding:
        emb_dim = self._diffusion_emb_dim()
        t_emb = sinusoidal_embedding(s.float() + 1.0, emb_dim)  # 1 to S
        pred = self.model(x_in, t_emb, None)                      # eps_\theta
        x_pred = self.infer_field(x_s, s, pred) # predicted field from predicted noise
        # loss_x0 = ((x_pred - x0)**2).mean()
        return torch.mean((pred - noise)**2) # + 0.5*loss_x0

# =====================================================================
# ERDM (Elucidated Rolling Diffusion Models) — EDM-based rolling noise
# =====================================================================

def _build_sigma_time_embeddings(sigma: torch.Tensor, emb_dim: int) -> torch.Tensor:
    """Sinusoidal embedding from log(σ) — continuous analogue of _build_time_embeddings."""
    log_sigma = 0.25 * torch.log(sigma.clamp(min=1e-10))  # [B] 
    half = emb_dim // 2
    freqs = torch.exp(
        torch.arange(half, device=sigma.device, dtype=sigma.dtype)
        * (-np.log(10000.0) / (half - 1))
    )
    args = log_sigma[:, None] * freqs[None, :]       # [B, half]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, emb_dim]
    if emb_dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class EDMRolling(nn.Module):
    """EDM noise schedule + preconditioning for rolling diffusion (ERDM).

    Key defaults differ from standard EDM (Karras 2022):
        rho = -10   (negative curvature for rolling schedule)
        P_mean = 0.5  (shift lognormal weight to mid-range horizons)
        sigma_data = 1.0  (latents are N(0,1) normalized)
    """

    def __init__(
        self,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = -10.0,
        sigma_data: float = 1.0,
        P_mean: float = 0.5,
        P_std: float = 1.2,
    ):
        super().__init__()
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.sigma_data = sigma_data
        self.P_mean = P_mean
        self.P_std = P_std

        # Plain attributes (NOT registered buffers) to avoid DDP broadcast issues.
        # Saved/loaded explicitly via the Lightning module's checkpoint hooks.
        self.mu_c = None
        self.sd_c = None
        self.mu_o = None
        self.sd_o = None
        self._stats_set = False

    # ---- noise schedule ----
    def sigma_schedule(self, t_wt: torch.Tensor) -> torch.Tensor:
        """Map normalised rolling time t_wt ∈ [0,1] → noise level σ.

        σ(t) = (σ_max^{1/ρ} + t · (σ_min^{1/ρ} − σ_max^{1/ρ}))^ρ

        t_wt=0 → σ_max (fully noisy), t_wt=1 → σ_min (≈clean).
        """
        rho = self.rho
        smin_inv = self.sigma_min ** (1.0 / rho)
        smax_inv = self.sigma_max ** (1.0 / rho)
        sigma = (smax_inv + t_wt * (smin_inv - smax_inv)).clamp(min=1e-10) ** rho
        return sigma

    # ---- EDM preconditioning coefficients ----
    def preconditioning(self, sigma: torch.Tensor):
        """Return (c_skip, c_out, c_in, c_noise) per Karras 2022 §5."""
        sd2 = self.sigma_data ** 2
        s2 = sigma ** 2
        c_skip = sd2 / (s2 + sd2)
        c_out = sigma * self.sigma_data / (s2 + sd2).sqrt()
        c_in = 1.0 / (s2 + sd2).sqrt()
        c_noise = 0.25 * torch.log(sigma.clamp(min=1e-10))
        return c_skip, c_out, c_in, c_noise

    # ---- loss weight ----
    def loss_weight(self, sigma: torch.Tensor) -> torch.Tensor:
        """λ(σ) · f(σ; P_mean, P_std).

        λ(σ) = (σ² + σ_data²) / (σ · σ_data)²   (EDM denoiser weighting)
        f    = lognormal pdf evaluated at σ        (horizon weighting)
        """
        sd = self.sigma_data
        lam = (sigma ** 2 + sd ** 2) / ((sigma * sd) ** 2 + 1e-10)
        log_s = torch.log(sigma.clamp(min=1e-10))
        f = torch.exp(-0.5 * ((log_s - self.P_mean) / self.P_std) ** 2) / (
            self.P_std * np.sqrt(2.0 * np.pi) * sigma.clamp(min=1e-10)
        )
        return lam * f

    # ---- normalization stats (inference compat with DDPMConditional) ----
    @property
    def has_normalization_stats(self) -> bool:
        return bool(self._stats_set)

    def set_normalization_stats(self, mu_c, sd_c, mu_o, sd_o):
        def _prep(s):
            if s is None:
                return None
            if not torch.is_tensor(s):
                s = torch.as_tensor(s, dtype=torch.float32)
            return s.detach().to(dtype=torch.float32).clone()

        self.mu_c = _prep(mu_c)
        self.sd_c = _prep(sd_c)
        self.mu_o = _prep(mu_o)
        self.sd_o = _prep(sd_o)
        self._stats_set = all(t is not None for t in (self.mu_c, self.sd_c, self.mu_o, self.sd_o))


# ---- ERDM loss function with separate frozen encoders ----
def erdm_loss_separate_cond_encoders(
    model,
    edm: EDMRolling,
    x0: torch.Tensor,                 # [B,1,T,X]
    prescribed: torch.Tensor,         # [B,1,T,X]  (already normalized in data space)
    init: torch.Tensor,               # [B,1,T,X]  (already normalized in data space)
    *,
    precond_wrapper: nn.Module,       # EDMPrecondWrapper
    prescribed_encoder: nn.Module,
    init_encoder: nn.Module,
    cond_projection: nn.Module,
    mu_z: torch.Tensor,
    sd_z: torch.Tensor,
    mu_z_presc: torch.Tensor,
    sd_z_presc: torch.Tensor,
    mu_z_init: torch.Tensor,
    sd_z_init: torch.Tensor,
    emb_dim: int = 128,
    roll_steps: int = 16,
    n_cln: int = 1,
) -> torch.Tensor:
    """ERDM rolling-window loss with VE forward noise + EDM preconditioning.

    Core flow:
        1. Encode full trajectories (frozen) + normalize to N(0,1)
        2. Slice random window of size W
        3. Project conditioning: cat → cond_projection
        4. Sample t ~ U(0,1), compute per-frame local times
        5. Compute per-frame σ via edm.sigma_schedule(t_wt)
        6. VE forward noise: z_bar = z0 + σ_w · ε  (no alpha scaling)
        7. EDM preconditioned forward → D_theta
        8. Loss: Σ_w weight(σ_w) · ||D_theta_w − z0_w||²  (masked)
    """
    device = x0.device
    B, Cx, T, X = x0.shape
    W = int(min(roll_steps, T))
    if not (0 <= n_cln < W):
        raise ValueError(f"n_cln must satisfy 0 <= n_cln < W ({W}), got {n_cln}")

    # ---- 1. encode full trajectories (frozen) ----
    with torch.no_grad():
        z0_full = model.encode_x(x0)                  # [B,24,T,X_lat]
        z_presc_full = prescribed_encoder(prescribed)  # [B,24,T,X_lat]
        z_init_full = init_encoder(init)               # [B,24,T,X_lat]

    # normalize to N(0,1)
    z0_full = (z0_full - mu_z) / sd_z
    z_presc_full = (z_presc_full - mu_z_presc) / sd_z_presc
    z_init_full = (z_init_full - mu_z_init) / sd_z_init

    # ---- 2. window selection ----
    t0 = torch.randint(0, T - W + 1, (1,), device=device).item() if T > W else 0
    z0_win = z0_full[:, :, t0:t0 + W, ...]            # [B,24,W,X_lat]
    z_presc = z_presc_full[:, :, t0:t0 + W, ...]
    z_init = z_init_full[:, :, t0:t0 + W, ...]

    # ---- 3. project conditioning ----
    zc = torch.cat([z_presc, z_init], dim=1)           # [B,48,W,X_lat]
    zc_projected = cond_projection(zc)                 # [B,24,W,X_lat]

    # ---- 4. per-frame local times ----
    t = torch.rand(B, device=device)                   # global time in [0,1]
    w = torch.arange(W, device=device).view(1, W).expand(B, W)   # [B,W]
    t_wt = (1.0 - (w.float() - t.view(B, 1)) / W).clamp(0.0, 1.0)  # [B,W]

    # clean prefix
    if n_cln > 0:
        t_wt[:, :n_cln] = 1.0   # t_wt=1 → σ_min ≈ clean

    # ---- 5. per-frame sigma ----
    sigma_w = edm.sigma_schedule(t_wt)                # [B,W]

    # ---- 6. VE forward noise ----
    eps = torch.randn_like(z0_win)
    tail_ones = [1] * (z0_win.dim() - 3)              # [X_lat] dims
    sigma_exp = sigma_w.view(B, 1, W, *tail_ones)     # [B,1,W,1]
    z_bar = z0_win + sigma_exp * eps                   # VE: no alpha scaling

    # ---- 7. per-frame noise channel + time embedding ----
    c_noise_per_frame = 0.25 * torch.log(sigma_w.clamp(min=1e-10))  # [B, W]
    noise_ch = c_noise_per_frame.view(B, 1, W, *tail_ones)          # [B, 1, W, 1]
    noise_ch = noise_ch.expand(B, 1, W, *z0_win.shape[3:])          # [B, 1, W, X_lat]

    # Append noise channel to projected conditioning
    zc_with_noise = torch.cat([zc_projected, noise_ch], dim=1)      # [B, 25, W, X_lat]

    sigma_mean = sigma_w.mean(dim=1)                   # [B]
    diff_emb = _build_sigma_time_embeddings(sigma_mean, emb_dim)  # [B, emb_dim]

    # ---- 8. EDM preconditioned forward ----
    D_theta = precond_wrapper(z_bar, zc_with_noise, sigma_w, diff_emb)  # [B,24,W,X_lat]

    # ---- 9. loss: all non-clean frames contribute ----
    mask = (t_wt < 1.0)                                # [B,W] exclude only clean prefix
    mask_exp = mask.view(B, 1, W, *tail_ones)

    weight = edm.loss_weight(sigma_w)                  # [B,W]
    weight_exp = weight.view(B, 1, W, *tail_ones)

    err = (D_theta - z0_win).pow(2)                    # denoiser target is clean z0
    # mean over channel and spatial dims, then weighted masked mean over frames
    num_spatial_dims = len(tail_ones)
    reduce_dims = (1,) + tuple(range(3, 3 + num_spatial_dims))
    err_per_frame = err.mean(dim=reduce_dims, keepdim=True)  # [B,1,W,1]
    weighted_err = weight_exp * err_per_frame
    loss = (weighted_err * mask_exp).sum() / (mask_exp.sum() + 1e-8)

    return loss

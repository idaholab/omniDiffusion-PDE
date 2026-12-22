# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

# %%
# Data-space ERDM (Elucidated Rolling Diffusion Model) training.
# Same rolling diffusion + EDM preconditioning as train_2D_ERDMEncode.py
# but operates directly in data space — no autoencoder, no latent encoding.
#
# UNet input:  [x_noisy (1 ch), prescribed (1 ch), init (1 ch)] = 3 channels
# UNet output: 1 channel (denoised target field)

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy

from compositionalDiff.diffusion.ddpm_latent import EDMRolling
from compositionalDiff.utils.utils import EMA
from compositionalDiff.models.unetAttn_gated_causal_simple import UNetDenoiser
from compositionalDiff.models.edm_precond_wrapper import EDMPrecondWrapper

# -----------------------------
# Config
# -----------------------------

@dataclass
class TrainConfig:
    data_path: str
    target_field: str = "U"
    out_dir: str = "./checkpoints_ERDM_dataspace_U"
    batch_size: int = 32
    num_workers: int = 0
    val_frac: float = 0.05
    seed: int = 123
    grad_accum_steps: int = 1

    # ERDM diffusion
    erdm_max_epochs: int = 1000
    erdm_lr: float = 1e-4
    erdm_wd: float = 1e-4
    ema_decay: float = 0.999

    # Other field's data normalization stats (for cross-field conditioning at inference)
    mu_o_other: Optional[torch.Tensor] = None
    sd_o_other: Optional[torch.Tensor] = None
    other_field: Optional[str] = None

    # Auto LR scaling
    auto_scale_lr: bool = True
    base_batch_size: int = 32
    base_lr: float = 1e-4

    # Training settings
    conditioning_noise: bool = False

    # EDM-specific params
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = -10.0
    sigma_data: float = 1.0
    P_mean: float = 0.5
    P_std: float = 1.2

    # Rolling params
    rolling_roll_steps: int = 16
    rolling_n_cln: int = 1
    rolling_emb_dim: int = 128

    # UNet architecture
    c_base: int = 128
    dropout: float = 0.05
    # blocks_per_stage may be int (uniform enc/dec, mid fixed at 2) OR a
    # 4-tuple (enc1, enc2, enc3, mid) for SimpleDiffusion-style depth shaping.
    blocks_per_stage: Any = 4
    # Per-stage channel multiplier on c_base (enc1, enc2, enc3, mid).
    # (1,2,4,8) reproduces legacy widths; (1,2,4,4) or (1,2,2,2) shifts
    # capacity toward the bottleneck per the SimpleDiffusion recipe.
    stage_mult: tuple = (1, 2, 4, 8)

    # SimpleDiffusion-style patch embed (X only for 2D, T preserved).
    # patch_size=4 drops spatial resolution 4x at the very first block; the
    # entire U-Net body then runs at the lower resolution. patch_size=1
    # disables (legacy behavior).
    patch_size: int = 4

    # SimpleDiffusion dropout policy: heavy dropout only at the lowest-res
    # stages (enc3, mid, dec3); high-res stages keep `dropout`. When None,
    # falls back to `dropout` everywhere (legacy uniform).
    dropout_low: Optional[float] = 0.10

    # Transolver-style spatial attention (learned slice tokens).
    # For each named stage in transolver_stages, the dense SpatialAttention at
    # that site is replaced by TransolverSpatialAttention (soft slice gather +
    # attention over K slice tokens + scatter back).
    # Empty tuple = dense everywhere (original behavior).
    # Recommended for expensive resolutions: ("enc1","enc2","dec1","dec2").
    #
    # transolver_k can be either:
    #   - int: same K applied to every listed stage, or
    #   - tuple parallel to transolver_stages: per-stage K (larger K near
    #     top of UNet where positions are many; smaller K near the bottleneck).
    #     Example: stages=("enc1","enc2","dec1","dec2"), k=(256,128,256,128).
    transolver_stages: tuple = ()
    transolver_k: Any = 128
    transolver_slice_dim: int = 64


cfg = TrainConfig(
    data_path="FHN_dataset_uv_cond_train.pt",
    target_field="V",
    out_dir='./checkpoints_ERDM_dataspace_FHN_Rolling16_V_sAttn_simpleJoint',
    rolling_roll_steps=16,

    other_field='U',
    mu_o_other=torch.tensor([[[[-0.0056]]]]),
    sd_o_other=torch.tensor([[[[0.8455]]]]),

    transolver_stages=(), # ("enc1","enc2","dec1","dec2"),
    transolver_k=128, # (32,16,32,16), # or pass a simple int for uniform k
    transolver_slice_dim=64,

    # patch_size=4,
    dropout_low=0.1,

    blocks_per_stage=(2, 2, 4, 6), # (4, 4, 4, 2) previous uniform
    stage_mult=(1, 2, 4, 8),
)

# Burger
# U mean = 2.1585e-07; U std = 0.7425
# V mean = -5.8115e-11; V std = 0.7948

# FHN
# U mean = -0.0056; U std = 0.8455#
# V mean = 0.0011; V std = 0.4833#

# -----------------------------
# Dataset & Utils
# -----------------------------
class TorchRDDatasetSingleField(Dataset):
    def __init__(self, torch_path: str, target_field: str):
        super().__init__()
        data: Dict[str, Any] = torch.load(torch_path, map_location="cpu")

        if target_field not in ("U", "V"):
            raise ValueError(f"target_field must be 'U' or 'V', got {target_field}")

        self.target_field = target_field

        if target_field == "U":
            self.target = data["U"].to(torch.float32)
            self.prescribed = data["condU"].to(torch.float32)
            self.init = data["initU"].to(torch.float32)
        else:
            self.target = data["V"].to(torch.float32)
            self.prescribed = data["condV"].to(torch.float32)
            self.init = data["initV"].to(torch.float32)

        if not (self.target.ndim == 3 and self.prescribed.ndim == 3 and self.init.ndim == 3):
            raise ValueError("Expected all fields to be [N,T,X].")

        if not (self.target.shape == self.prescribed.shape == self.init.shape):
            raise ValueError(f"Shape mismatch")

    def __len__(self) -> int:
        return self.target.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        prescribed = self.prescribed[idx]
        init = self.init[idx]
        target = self.target[idx].unsqueeze(0)
        cond = torch.stack([prescribed, init], dim=0)
        return cond, target


def compute_channel_stats(x: torch.Tensor, eps: float = 1e-6):
    mu = x.mean(dim=(0, 2, 3), keepdim=True)
    var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
    sd = (var + eps).sqrt()
    return mu, sd


def normalize(x, mu, sd):
    return (x - mu) / sd


class SingleFieldDataModule(pl.LightningDataModule):
    def __init__(self, *, data_path, target_field, batch_size, num_workers=0,
                 val_frac=0.05, seed=123, pin_memory=True):
        super().__init__()
        self.data_path = data_path
        self.target_field = target_field
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory)

        self.train_set = None
        self.val_set = None
        self.mu_c = None; self.sd_c = None
        self.mu_x = None; self.sd_x = None

    def setup(self, stage=None):
        full = TorchRDDatasetSingleField(self.data_path, target_field=self.target_field)
        n = len(full)
        n_val = max(1, int(self.val_frac * n))
        n_train = n - n_val

        self.train_set, self.val_set = random_split(
            full, lengths=[n_train, n_val],
            generator=torch.Generator().manual_seed(self.seed),
        )

        cond_list, x_list = [], []
        for i in range(len(self.train_set)):
            cond, x0 = self.train_set[i]
            cond_list.append(cond)
            x_list.append(x0)

        cond_all = torch.stack(cond_list, dim=0)
        x_all = torch.stack(x_list, dim=0)

        self.mu_c, self.sd_c = compute_channel_stats(cond_all)
        self.mu_x, self.sd_x = compute_channel_stats(x_all)

        print(f"[DataModule] Target: {self.target_field}, Train: {n_train}, Val: {n_val}")
        print(f"  mu_x: {self.mu_x.squeeze()}, sd_x: {self.sd_x.squeeze()}")
        print(f"  mu_c: {self.mu_c.squeeze()}, sd_c: {self.sd_c.squeeze()}")

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True,
                         num_workers=self.num_workers, pin_memory=self.pin_memory,
                         persistent_workers=(self.num_workers > 0))

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False,
                         num_workers=self.num_workers, pin_memory=self.pin_memory,
                         persistent_workers=(self.num_workers > 0))


# -----------------------------
# Time embedding helper
# -----------------------------
def _build_sigma_time_embeddings(sigma: torch.Tensor, emb_dim: int = 128):
    """Sinusoidal embedding from continuous sigma (log-transformed)."""
    c_noise = 0.25 * torch.log(sigma.clamp(min=1e-10))
    device = c_noise.device
    half_dim = emb_dim // 2
    emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
    emb = c_noise[:, None].float() * emb[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)


# -----------------------------
# Data-space ERDM rolling loss
# -----------------------------
def _make_per_frame_noise_channel(sigma_w: torch.Tensor, shape_like: torch.Tensor) -> torch.Tensor:
    """Create per-frame noise conditioning channel: c_noise = 0.25 * log(sigma).

    Args:
        sigma_w: [B, W] per-frame noise levels.
        shape_like: reference tensor [B, C, W, X] for spatial expansion.

    Returns:
        noise_channel: [B, 1, W, X] per-frame c_noise broadcast across spatial dim.
    """
    B, W = sigma_w.shape
    c_noise = 0.25 * torch.log(sigma_w.clamp(min=1e-10))  # [B, W]
    tail_ones = [1] * (shape_like.dim() - 3)
    noise_ch = c_noise.view(B, 1, W, *tail_ones)  # [B, 1, W, 1]
    return noise_ch.expand(B, 1, W, *shape_like.shape[3:])  # [B, 1, W, X]


def erdm_loss_dataspace(
    x0: torch.Tensor,                 # [B,1,T,X] already normalized
    prescribed: torch.Tensor,         # [B,1,T,X] already normalized
    init: torch.Tensor,               # [B,1,T,X] already normalized
    *,
    edm: EDMRolling,
    precond_wrapper: EDMPrecondWrapper,
    emb_dim: int = 128,
    roll_steps: int = 16,
    n_cln: int = 1,
) -> torch.Tensor:
    """Paper-faithful ERDM rolling-window loss in data space.

    Key differences from simplified version:
      - Per-frame noise conditioning: c_noise = 0.25*log(sigma_w) is appended
        as an extra input channel so the UNet knows each frame's noise level.
      - Global mean-sigma FiLM embedding is still provided for coarse conditioning.
      - All frames with sigma > 0 contribute to the loss (no mask exclusion of
        t_wt=0 or t_wt=1 beyond n_cln pinning).

    UNet input: [c_in*x_noisy(1), prescribed(1), init(1), c_noise_channel(1)] = 4 ch.
    """
    device = x0.device
    B, Cx, T, X = x0.shape
    W = int(min(roll_steps, T))
    if not (0 <= n_cln < W):
        raise ValueError(f"n_cln must satisfy 0 <= n_cln < W ({W}), got {n_cln}")

    # ---- 1. window selection ----
    t0 = torch.randint(0, T - W + 1, (1,), device=device).item() if T > W else 0
    x0_win = x0[:, :, t0:t0 + W, :]              # [B,1,W,X]
    presc_win = prescribed[:, :, t0:t0 + W, :]    # [B,1,W,X]
    init_win = init[:, :, t0:t0 + W, :]           # [B,1,W,X]

    # ---- 2. per-frame local times ----
    t = torch.rand(B, device=device)
    w = torch.arange(W, device=device).view(1, W).expand(B, W)
    t_wt = (1.0 - (w.float() - t.view(B, 1)) / W).clamp(0.0, 1.0)

    # clean prefix: pin first n_cln frames to sigma_min
    if n_cln > 0:
        t_wt[:, :n_cln] = 1.0

    # ---- 3. per-frame sigma ----
    sigma_w = edm.sigma_schedule(t_wt)  # [B,W]

    # ---- 4. VE forward noise ----
    eps = torch.randn_like(x0_win)
    tail_ones = [1] * (x0_win.dim() - 3)
    sigma_exp = sigma_w.view(B, 1, W, *tail_ones)
    x_bar = x0_win + sigma_exp * eps

    # ---- 5. per-frame noise channel + conditioning ----
    noise_channel = _make_per_frame_noise_channel(sigma_w, x0_win)  # [B,1,W,X]
    cond = torch.cat([presc_win, init_win, noise_channel], dim=1)   # [B,3,W,X]

    # ---- 6. global time embedding (coarse conditioning) ----
    sigma_mean = sigma_w.mean(dim=1)
    diff_emb = _build_sigma_time_embeddings(sigma_mean, emb_dim)

    # ---- 7. EDM preconditioned forward ----
    D_theta = precond_wrapper(x_bar, cond, sigma_w, diff_emb)

    # ---- 8. loss: all non-clean frames contribute ----
    # Frames with t_wt < 1.0 are noised and should be denoised
    mask = (t_wt < 1.0)  # exclude only pinned clean prefix
    mask_exp = mask.view(B, 1, W, *tail_ones)

    weight = edm.loss_weight(sigma_w)
    weight_exp = weight.view(B, 1, W, *tail_ones)

    err = (D_theta - x0_win).pow(2)
    num_spatial_dims = len(tail_ones)
    reduce_dims = (1,) + tuple(range(3, 3 + num_spatial_dims))
    err_per_frame = err.mean(dim=reduce_dims, keepdim=True)
    weighted_err = weight_exp * err_per_frame
    loss = (weighted_err * mask_exp).sum() / (mask_exp.sum() + 1e-8)

    return loss


# -----------------------------
# Lightning Module: Data-space ERDM
# -----------------------------
class ERDMDataSpace(pl.LightningModule):
    def __init__(self, *, target_field,
                 lr=2e-4, weight_decay=1e-4,
                 ema_decay=0.999, conditioning_noise=False,
                 # EDM params
                 sigma_min=0.002, sigma_max=80.0, rho=-10.0,
                 sigma_data=1.0, P_mean=0.5, P_std=1.2,
                 # Rolling params
                 rolling_roll_steps=16, rolling_n_cln=1, rolling_emb_dim=128,
                 # UNet architecture
                 c_base=128, dropout=0.05, blocks_per_stage=4,
                 stage_mult=(1, 2, 4, 8),
                 # SimpleDiffusion options
                 patch_size=4, dropout_low: Optional[float] = None,
                 # Transolver options (empty tuple => dense everywhere)
                 transolver_stages=(), transolver_k=128, transolver_slice_dim=64):
        super().__init__()
        self.save_hyperparameters()

        # UNet: 4 input channels:
        #   1 scaled-noisy target + 1 prescribed + 1 init + 1 per-frame c_noise
        # Output: 1 channel (raw F_theta for target field)
        # Normalize blocks_per_stage / stage_mult so we pass plain types in
        # to the UNet (int OR tuple, tuple-of-4 ints).
        if isinstance(blocks_per_stage, (tuple, list)):
            bps_arg = tuple(int(b) for b in blocks_per_stage)
        else:
            bps_arg = int(blocks_per_stage)
        sm_arg = tuple(int(m) for m in stage_mult)

        self.unet = UNetDenoiser(
            c_in=4,   # c_in*x_noisy(1) + prescribed(1) + init(1) + c_noise(1)
            c_out=1,
            c_base=c_base,
            dropout=dropout,
            attn_resolutions=(2, 4, 8, 16),
            heads=8,
            dim_head=64,
            blocks_per_stage=bps_arg,
            stage_mult=sm_arg,
            patch_size=int(patch_size),
            dropout_low=(None if dropout_low is None else float(dropout_low)),
            transolver_stages=tuple(transolver_stages),
            transolver_k=(tuple(int(k) for k in transolver_k)
                          if isinstance(transolver_k, (tuple, list))
                          else int(transolver_k)),
            transolver_slice_dim=int(transolver_slice_dim),
        )

        self.target_field = str(target_field)

        trainable = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        print(f"\n[ERDM-DataSpace-{target_field}] Architecture Summary:")
        print(f"  UNet input: 4 channels (1 scaled-noisy + 1 prescribed + 1 init + 1 per-frame c_noise)")
        print(f"  UNet output: 1 channel")
        print(f"  c_base={c_base}, blocks_per_stage={bps_arg}, stage_mult={sm_arg}, dropout={dropout}")
        print(f"  SimpleDiffusion: patch_size={patch_size}, dropout_low={dropout_low}")
        print(f"  Causal temporal attention: enabled")
        if len(transolver_stages) > 0:
            _k_map = getattr(self.unet, "transolver_k_map", {})
            print(f"  Transolver spatial attn: stages={tuple(transolver_stages)}")
            print(f"    per-stage K: {_k_map}, slice_dim={transolver_slice_dim}")
        else:
            print(f"  Transolver spatial attn: disabled (dense at all attn stages)")
        print(f"  EDM params: sigma_min={sigma_min}, sigma_max={sigma_max}, "
              f"rho={rho}, sigma_data={sigma_data}")
        print(f"  Lognormal weight: P_mean={P_mean}, P_std={P_std}")
        print(f"  Trainable: {trainable:,} params\n")

        # EDM schedule + preconditioning
        self.edm = EDMRolling(
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            rho=rho,
            sigma_data=sigma_data,
            P_mean=P_mean,
            P_std=P_std,
        )

        # Wrap UNet in EDM preconditioning
        self.precond_wrapper = EDMPrecondWrapper(
            denoiser=self.unet,
            sigma_data=sigma_data,
        )

        self.ema = None
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.conditioning_noise = bool(conditioning_noise)

        self.mu_c = None; self.sd_c = None
        self.mu_x = None; self.sd_x = None

        # Rolling params
        self.rolling_roll_steps = int(rolling_roll_steps)
        self.rolling_n_cln = int(rolling_n_cln)
        self.rolling_emb_dim = int(rolling_emb_dim)

    def on_fit_start(self):
        dm = self.trainer.datamodule
        self.mu_c = dm.mu_c.to(self.device)
        self.sd_c = dm.sd_c.to(self.device)
        self.mu_x = dm.mu_x.to(self.device)
        self.sd_x = dm.sd_x.to(self.device)

        self.edm = self.edm.to(self.device)
        self.edm.set_normalization_stats(
            mu_c=self.mu_c, sd_c=self.sd_c,
            mu_o=self.mu_x, sd_o=self.sd_x,
        )
        self.ema = EMA(self.unet, decay=self.hparams.ema_decay)

    def _compute_loss(self, *, x0, prescribed, init) -> torch.Tensor:
        return erdm_loss_dataspace(
            x0, prescribed, init,
            edm=self.edm,
            precond_wrapper=self.precond_wrapper,
            emb_dim=self.rolling_emb_dim,
            roll_steps=self.rolling_roll_steps,
            n_cln=self.rolling_n_cln,
        )

    def training_step(self, batch, batch_idx):
        cond, x0 = batch

        cond_norm = normalize(cond, self.mu_c, self.sd_c)
        prescribed = cond_norm[:, 0:1, :, :]
        init = cond_norm[:, 1:2, :, :]
        x0 = normalize(x0, self.mu_x, self.sd_x)

        loss = self._compute_loss(x0=x0, prescribed=prescribed, init=init)

        self.log("erdm/train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        if (batch_idx % 10 == 0) and self.trainer.is_global_zero:
            print(f"[ERDM-{self.target_field}] epoch={self.current_epoch} "
                  f"batch_idx={batch_idx} loss={loss.detach().item():.6g}", flush=True)

        self.ema.update(self.unet)
        return loss

    def validation_step(self, batch, batch_idx):
        cond, x0 = batch

        cond_norm = normalize(cond, self.mu_c, self.sd_c)
        prescribed = cond_norm[:, 0:1, :, :]
        init = cond_norm[:, 1:2, :, :]
        x0 = normalize(x0, self.mu_x, self.sd_x)

        loss = self._compute_loss(x0=x0, prescribed=prescribed, init=init)

        self.log("erdm/val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.unet.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        from torch.optim.lr_scheduler import LambdaLR

        warmup_epochs = 50
        total_epochs = self.trainer.max_epochs
        min_lr_ratio = 0.01
        decay_power = 1.0

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return epoch / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
                cosine_decay = 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
                cosine_decay = cosine_decay ** decay_power
                return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        scheduler = LambdaLR(opt, lr_lambda=lr_lambda)

        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    def on_train_epoch_start(self):
        if self.trainer.is_global_zero:
            current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
            print(f"\n[ERDM-{self.target_field}] Epoch {self.current_epoch} | LR: {current_lr:.2e}\n")

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint['ema_state_dict'] = self.ema.shadow
            print("[Checkpoint] Saved EMA weights")

        if self.mu_c is not None:
            checkpoint['mu_c'] = self.mu_c.cpu()
            checkpoint['sd_c'] = self.sd_c.cpu()
            checkpoint['mu_o'] = self.mu_x.cpu()
            checkpoint['sd_o'] = self.sd_x.cpu()
            print("[Checkpoint] Saved data normalization stats")

        checkpoint['edm_params'] = {
            'sigma_min': self.edm.sigma_min,
            'sigma_max': self.edm.sigma_max,
            'rho': self.edm.rho,
            'sigma_data': self.edm.sigma_data,
            'P_mean': self.edm.P_mean,
            'P_std': self.edm.P_std,
        }
        checkpoint['diffusion_type'] = 'erdm_dataspace'
        checkpoint['target_field'] = self.target_field

        # Persist Transolver config so inference / reload knows which stages
        # use learned-slice attention vs dense, and with what K per stage.
        _tk_raw = self.hparams.transolver_k
        if isinstance(_tk_raw, (tuple, list)):
            _tk_save = tuple(int(k) for k in _tk_raw)
        else:
            _tk_save = int(_tk_raw)
        _tk_map = dict(getattr(self.unet, "transolver_k_map", {}))

        _drop_low = self.hparams.dropout_low
        # blocks_per_stage may be int or 4-tuple; preserve the input form.
        _bps_raw = self.hparams.blocks_per_stage
        if isinstance(_bps_raw, (tuple, list)):
            _bps_save = tuple(int(b) for b in _bps_raw)
        else:
            _bps_save = int(_bps_raw)
        # Resolved 4-tuple actually built into the UNet (handy for inference
        # cross-check; bypasses the int/tuple ambiguity).
        _bps_resolved = tuple(int(b) for b in getattr(self.unet, "blocks_per_stage", ()))
        _sm_save = tuple(int(m) for m in self.hparams.stage_mult)

        checkpoint['unet_arch_hparams'] = {
            'c_base': int(self.hparams.c_base),
            'blocks_per_stage': _bps_save,           # original input (int or 4-tuple)
            'blocks_per_stage_resolved': _bps_resolved,  # always 4-tuple actually used
            'stage_mult': _sm_save,
            'dropout': float(self.hparams.dropout),
            # SimpleDiffusion knobs (None preserved for dropout_low to mark
            # legacy-uniform behavior at load time).
            'patch_size': int(self.hparams.patch_size),
            'dropout_low': (None if _drop_low is None else float(_drop_low)),
            'transolver_stages': tuple(self.hparams.transolver_stages),
            'transolver_k': _tk_save,                # original input (int or tuple)
            'transolver_k_map': _tk_map,             # resolved {stage: K}
            'transolver_slice_dim': int(self.hparams.transolver_slice_dim),
        }
        print(f"[Checkpoint] Saved EDM parameters + UNet arch "
              f"(patch_size={int(self.hparams.patch_size)}, "
              f"dropout_low={_drop_low}, "
              f"blocks_per_stage={_bps_resolved}, stage_mult={_sm_save}, "
              f"transolver_stages={tuple(self.hparams.transolver_stages)}, "
              f"K_map={_tk_map})")

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)

        if 'ema_state_dict' in checkpoint and self.ema is not None:
            self.ema.shadow = checkpoint['ema_state_dict']
            print("[Checkpoint] Loaded EMA weights")

        if 'mu_c' in checkpoint:
            self.mu_c = checkpoint['mu_c'].to(self.device)
            self.sd_c = checkpoint['sd_c'].to(self.device)
            self.mu_x = checkpoint['mu_o'].to(self.device)
            self.sd_x = checkpoint['sd_o'].to(self.device)

            if hasattr(self, 'edm') and self.edm is not None:
                self.edm.set_normalization_stats(
                    mu_c=self.mu_c, sd_c=self.sd_c,
                    mu_o=self.mu_x, sd_o=self.sd_x,
                )
            print("[Checkpoint] Loaded data normalization stats")


# -----------------------------
# Main
# -----------------------------
def main(cfg: TrainConfig):
    pl.seed_everything(cfg.seed, workers=True)

    if cfg.target_field not in ("U", "V"):
        raise ValueError(f"target_field must be 'U' or 'V'")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"DATA-SPACE ERDM TRAINING (ROLLING)")
    print(f"Target field: {cfg.target_field}")
    print(f"Output: {out_dir}")
    print(f"Diffusion: EDM-based rolling (sigma_min={cfg.sigma_min}, "
          f"sigma_max={cfg.sigma_max}, rho={cfg.rho})")
    print(f"Rolling: W={cfg.rolling_roll_steps}, n_cln={cfg.rolling_n_cln}")
    print("=" * 80)

    dm = SingleFieldDataModule(
        data_path=cfg.data_path,
        target_field=cfg.target_field,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        val_frac=cfg.val_frac,
        seed=cfg.seed,
    )

    erdm_ckpt = ModelCheckpoint(
        dirpath=str(out_dir / "erdm"),
        filename="erdm-{epoch:04d}-{erdm/train_loss:.4f}",
        monitor="erdm/train_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )

    trainer = pl.Trainer(
        default_root_dir=str(out_dir / "erdm"),
        max_epochs=cfg.erdm_max_epochs,
        accelerator="auto",
        devices="auto",
        strategy=DDPStrategy(find_unused_parameters=True),
        callbacks=[erdm_ckpt, LearningRateMonitor(logging_interval="step")],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        accumulate_grad_batches=cfg.grad_accum_steps,
        check_val_every_n_epoch=10,
        precision="bf16-mixed",
    )

    # Auto-scale learning rate
    if cfg.auto_scale_lr:
        world_size = trainer.num_devices if trainer.num_devices > 0 else 1
        effective_batch_size = cfg.batch_size * world_size * cfg.grad_accum_steps
        base_effective_batch = cfg.base_batch_size * 1 * 1

        scale_factor = effective_batch_size / base_effective_batch
        scaled_lr = cfg.base_lr * scale_factor

        print(f"\n[Auto LR Scaling] Enabled")
        print(f"  Base: batch={cfg.base_batch_size}, lr={cfg.base_lr:.2e}")
        print(f"  Current: batch={cfg.batch_size}, GPUs={world_size}, grad_accum={cfg.grad_accum_steps}")
        print(f"  Effective batch: {effective_batch_size}, Scale: {scale_factor:.2f}x")
        print(f"  Scaled LR: {scaled_lr:.2e}")
        actual_lr = scaled_lr
    else:
        actual_lr = cfg.erdm_lr
        print(f"\n[Auto LR Scaling] Disabled - using cfg.erdm_lr={actual_lr:.2e}")

    erdm_module = ERDMDataSpace(
        target_field=cfg.target_field,
        lr=actual_lr,
        weight_decay=cfg.erdm_wd,
        ema_decay=cfg.ema_decay,
        conditioning_noise=cfg.conditioning_noise,
        # EDM params
        sigma_min=cfg.sigma_min,
        sigma_max=cfg.sigma_max,
        rho=cfg.rho,
        sigma_data=cfg.sigma_data,
        P_mean=cfg.P_mean,
        P_std=cfg.P_std,
        # Rolling params
        rolling_roll_steps=cfg.rolling_roll_steps,
        rolling_n_cln=cfg.rolling_n_cln,
        rolling_emb_dim=cfg.rolling_emb_dim,
        # UNet architecture
        c_base=cfg.c_base,
        dropout=cfg.dropout,
        blocks_per_stage=cfg.blocks_per_stage,
        stage_mult=cfg.stage_mult,
        # SimpleDiffusion options
        patch_size=cfg.patch_size,
        dropout_low=cfg.dropout_low,
        # Transolver options
        transolver_stages=cfg.transolver_stages,
        transolver_k=cfg.transolver_k,
        transolver_slice_dim=cfg.transolver_slice_dim,
    )

    trainer.fit(erdm_module, datamodule=dm)

    print(f"\nComplete: {erdm_ckpt.best_model_path}\n")
    print("=" * 80)
    print(f"DATA-SPACE ERDM TRAINING COMPLETE FOR {cfg.target_field}")
    print("=" * 80)

if __name__ == "__main__":
    main(cfg)

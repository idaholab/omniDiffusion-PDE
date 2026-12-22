# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy


# %%
"""Conditional data-space DDPM training for 1D coupled PDE systems.

The model remains single-target and is trained as either U|V or V|U:
  - target U: conditioning = [prescribed V (condU), initial U]
  - target V: conditioning = [prescribed U (condV), initial V]

The denoiser uses the same causal UNet architecture defaults as
train_2D_ERDM.py while retaining the DDPM objectives in this script.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy

from compositionalDiff.diffusion.ddpm_latent import DDPMConditional
from compositionalDiff.utils.utils import EMA
from compositionalDiff.models.unetAttn_gated_causal_simple import UNetDenoiser, ResBlockFiLM

# -----------------------------
# Config
# -----------------------------
@dataclass
class TrainConfig:
    data_path: str
    target_field: str = "U"
    out_dir: str = "./checkpoints_DDPM_dataspace_U"
    batch_size: int = 16 # 16 (FHN) 2 (Burger)
    num_workers: int = 0
    val_frac: float = 0.05
    seed: int = 123
    grad_accum_steps: int = 5 # 2 (FHN) 5 (Burger)

    # DDPM
    ddpm_max_epochs: int = 1500
    ddpm_steps: int = 1000
    ddpm_lr: float = 1e-4
    ddpm_wd: float = 1e-4
    ema_decay: float = 0.999
    min_snr: bool = True
    conditioning_noise: bool = False

    # Loss selection
    loss_type: str = "regular"  # {"regular", "rolling"}

    # Rolling params (used iff loss_type=="rolling")
    rolling_roll_steps: int = 100
    rolling_n_cln: int = 1
    rolling_beta: float = 0.2
    rolling_emb_dim: int = 128

    # Other-field stats for joint composition
    mu_o_other: Optional[torch.Tensor] = None
    sd_o_other: Optional[torch.Tensor] = None
    other_field: Optional[str] = None

    # Memory optimization
    gradient_checkpointing: bool = True

    # Causal UNet architecture. These match train_2D_ERDM.py.
    c_base: int = 128
    dropout: float = 0.05
    blocks_per_stage: int = 4
    transolver_stages: tuple = ()
    transolver_k: Any = 128
    transolver_slice_dim: int = 64

    # Auto LR scaling
    auto_scale_lr: bool = False
    base_batch_size: int = 32 # 32 (FHN) # 30 (Burger)
    base_lr: float = 1e-4

    restart_ckpt: str = None


cfg = TrainConfig(
    loss_type="regular",
    data_path="FHN_dataset_uv_cond_train.pt",
    target_field="V",
    out_dir="./checkpoints_M2PDE_FHN_V",
    gradient_checkpointing=True,
    transolver_stages=(), # ("enc1","enc2","dec1","dec2"),
    transolver_k=128, # (32,16,32,16), # or pass a simple int for uniform k
    transolver_slice_dim=64,

    # patch_size=4,

    blocks_per_stage=(2, 2, 4, 6), # (4, 4, 4, 2) previous uniform
)

# -----------------------------
# Dataset & Utils (reused from latent version)
# -----------------------------
class TorchRDDatasetSingleField(Dataset):
    """Load conditional trajectories for U|V or V|U training."""

    def __init__(self, torch_path: str, target_field: str):
        super().__init__()
        data: Dict[str, Any] = torch.load(torch_path, map_location="cpu")

        if target_field not in ("U", "V"):
            raise ValueError(f"target_field must be 'U' or 'V', got {target_field}")

        self.target_field = target_field

        if target_field == "U":
            self.target = data["U"].to(torch.float32)
            self.prescribed = data["condU"].to(torch.float32)  # prescribed V
            self.init = data["initU"].to(torch.float32)
            self.prescribed_field = "V"
        else:
            self.target = data["V"].to(torch.float32)
            self.prescribed = data["condV"].to(torch.float32)  # prescribed U
            self.init = data["initV"].to(torch.float32)
            self.prescribed_field = "U"

        if not (self.target.ndim == 3 and self.prescribed.ndim == 3 and self.init.ndim == 3):
            raise ValueError("Expected all fields to be [N,T,X].")

        if not (self.target.shape == self.prescribed.shape == self.init.shape):
            raise ValueError("Shape mismatch")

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
def _build_time_embeddings(t_idx, emb_dim=128, pde_idx=None, pde_emb_dim=None):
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


# -----------------------------
# Loss: regular DDPM in data space
# -----------------------------
def diffusion_loss_data_space(
    unet: nn.Module,
    ddpm,
    x0: torch.Tensor,            # [B, 1, T, X]  (already normalized)
    prescribed: torch.Tensor,    # [B, 1, T, X]  (already normalized)
    init: torch.Tensor,          # [B, 1, T, X]  (already normalized)
    *,
    emb_dim: int = 128,
    min_snr: bool = False,
    conditioning_noise: bool = False,
) -> torch.Tensor:
    """
    Standard DDPM epsilon loss operating directly in data space.

    Flow:
      1. Sample timestep t ~ U[0, S)
      2. Forward noise: x_t = alpha * x0 + sigma * eps
      3. Concat: x_in = cat([x_t, prescribed, init], dim=1)  -> [B, 3, T, X]
      4. Time embedding: sinusoidal(t_idx, emb_dim)
      5. Predict: eps_pred = unet(x_in, t_emb)  -> [B, 1, T, X]
      6. Loss: MSE(eps_pred, eps) with optional min-SNR weighting
    """
    device = x0.device
    B = x0.shape[0]

    # Sample timestep
    S = ddpm.alphas_cumprod.shape[0]
    t_idx = torch.randint(0, S, (B,), device=device)
    a_bar = ddpm.alphas_cumprod[t_idx]
    alpha = a_bar.sqrt().view(-1, 1, 1, 1)
    sigma = (1.0 - a_bar).sqrt().view(-1, 1, 1, 1)

    # Forward noise
    eps = torch.randn_like(x0)
    x_t = alpha * x0 + sigma * eps

    # Optionally noise conditioning
    if conditioning_noise:
        eps_c_p = torch.randn_like(prescribed)
        eps_c_i = torch.randn_like(init)
        prescribed_in = alpha * prescribed + sigma * eps_c_p
        init_in = alpha * init + sigma * eps_c_i
    else:
        prescribed_in = prescribed
        init_in = init

    # Concat input: [B, 3, T, X]
    x_in = torch.cat([x_t, prescribed_in, init_in], dim=1)

    # Time embedding
    t_emb, pde_emb = _build_time_embeddings(t_idx, emb_dim=emb_dim)

    # UNet forward
    eps_pred = unet(x_in, t_emb, pde_emb)

    # Loss
    if min_snr:
        snr = a_bar / (1.0 - a_bar + 1e-8)
        w = torch.clamp(snr, max=5.0) / (snr + 1e-8)
        w = w.view(-1, 1, 1, 1)
        loss = (w * (eps_pred - eps).pow(2)).mean()
    else:
        loss = (eps_pred - eps).pow(2).mean()

    return loss


# -----------------------------
# Loss: rolling DDPM in data space
# -----------------------------
def rolling_diffusion_loss_data_space(
    unet: nn.Module,
    ddpm,
    x0: torch.Tensor,            # [B, 1, T, X]  (already normalized)
    prescribed: torch.Tensor,    # [B, 1, T, X]  (already normalized)
    init: torch.Tensor,          # [B, 1, T, X]  (already normalized)
    *,
    emb_dim: int = 128,
    roll_steps: int = 16,
    beta: float = 0.1,
    n_cln: int = 0,
    min_snr: bool = False,
    conditioning_noise: bool = False,
) -> torch.Tensor:
    """
    Rolling-window DDPM epsilon loss in data space with dual schedule.

    Same rolling logic as latent version but without encode/decode:
      1. Random window crop: slice [t0, t0+W) from all three fields
      2. Dual schedule sampling (init vs linear), clean prefix
      3. Per-frame noising: x_t = alpha_w * x0_win + sigma_w * eps
      4. Concat: x_in = cat([x_t, prescribed_win, init_win], dim=1)  -> [B, 3, W, X]
      5. Time embedding from global t
      6. eps_pred = unet(x_in, t_emb)  -> [B, 1, W, X]
      7. Masked loss over valid frames
    """
    device = x0.device
    B, Cx, T, X = x0.shape

    # Window selection
    W = int(min(roll_steps, T))
    if not (0 <= n_cln < W):
        raise ValueError(f"n_cln must satisfy 0 <= n_cln < W ({W}), got {n_cln}")

    t0 = torch.randint(0, T - W + 1, (1,), device=device).item() if T > W else 0
    x0_win = x0[:, :, t0:t0 + W, :]            # [B, 1, W, X]
    presc_win = prescribed[:, :, t0:t0 + W, :]  # [B, 1, W, X]
    init_win = init[:, :, t0:t0 + W, :]         # [B, 1, W, X]

    # Dual schedule sampling
    S = int(ddpm.alphas_cumprod.shape[0])
    t = torch.rand(B, device=device)             # global diffusion time in [0,1]
    y = torch.bernoulli(torch.full((B,), float(beta), device=device))  # schedule selector

    w = torch.arange(W, device=device).view(1, W).expand(B, W)   # [B, W]
    W_eff = W - int(n_cln)
    w_eff = w - int(n_cln)

    t_lin_w  = ((w_eff + t.view(B, 1)) / max(W_eff, 1)).clamp(0.0, 1.0)
    t_init_w = (w_eff / max(W_eff, 1) + t.view(B, 1)).clamp(0.0, 1.0)
    t_w = torch.where(y.view(B, 1) == 1, t_init_w, t_lin_w)     # [B, W]

    # Enforce clean prefix
    if n_cln > 0:
        t_w[:, :n_cln] = 0.0

    # Map to indices
    t_idx_global = (t * (S - 1)).clamp(0, S - 1).long()          # [B]
    t_idx_global = t_idx_global.clamp(max=S - 2)
    t_idx = (t_w * (S - 1)).clamp(0, S - 1).long()               # [B, W]
    t_idx = t_idx.clamp(max=S - 2)

    # Per-frame forward noising
    a_bar = ddpm.alphas_cumprod[t_idx].to(device=device)          # [B, W]
    alpha = a_bar.sqrt().view(B, 1, W, 1)
    sigma = (1.0 - a_bar).sqrt().view(B, 1, W, 1)

    eps = torch.randn_like(x0_win)
    x_t = alpha * x0_win + sigma * eps

    # Optionally noise conditioning
    if conditioning_noise:
        eps_c_p = torch.randn_like(presc_win)
        eps_c_i = torch.randn_like(init_win)
        presc_in = alpha * presc_win + sigma * eps_c_p
        init_in = alpha * init_win + sigma * eps_c_i
    else:
        presc_in = presc_win
        init_in = init_win

    # Concat input: [B, 3, W, X]
    x_in = torch.cat([x_t, presc_in, init_in], dim=1)

    # Time embedding (per-sample global)
    t_emb, pde_emb = _build_time_embeddings(t_idx_global, emb_dim=emb_dim)

    # UNet forward
    eps_pred = unet(x_in, t_emb, pde_emb)

    if eps_pred.shape != x0_win.shape:
        raise RuntimeError(f"eps_pred must match x0_win; got {tuple(eps_pred.shape)} vs {tuple(x0_win.shape)}")

    # Mask frames with t_w > 0 (exclude clean prefix)
    mask = (t_w > 0.0)                                            # [B, W]
    mask_exp = mask.view(B, 1, W, 1)                              # [B, 1, W, 1]

    # Loss
    err = (eps_pred - eps).pow(2)

    if min_snr:
        snr = a_bar / (1.0 - a_bar + 1e-8)                        # [B, W]
        weights = torch.clamp(snr, max=5.0) / (snr + 1e-8)        # [B, W]
        weights = weights.view(B, 1, W, 1)
        err = weights * err

    # Mean over channels & spatial, then masked mean over frames
    err_per_frame = err.mean(dim=(1, 3), keepdim=True)             # [B, 1, W, 1]
    loss = (err_per_frame * mask_exp).sum() / (mask_exp.sum() + 1e-8)

    return loss


# -----------------------------
# Gradient checkpointing
# -----------------------------
def enable_gradient_checkpointing(model: nn.Module):
    """Wrap every ResBlockFiLM.forward with torch.utils.checkpoint.

    Trades ~30% more compute for ~2-3x less activation memory, allowing
    larger batch sizes without changing model outputs.
    """
    from torch.utils.checkpoint import checkpoint as ckpt

    for module in model.modules():
        if isinstance(module, ResBlockFiLM):
            orig = module.forward

            def _make_ckpt_fwd(fn):
                def _fwd(x, diff_emb, pde_emb=None):
                    return ckpt(fn, x, diff_emb, pde_emb, use_reentrant=False)
                return _fwd

            module.forward = _make_ckpt_fwd(orig)


# -----------------------------
# Lightning Module: DDPMDataSpace
# -----------------------------
class DDPMDataSpace(pl.LightningModule):
    def __init__(self, *, target_field, steps=1000, lr=1e-4, weight_decay=1e-4,
                 ema_decay=0.999, min_snr=True, conditioning_noise=False,
                 loss_type: str = "regular",
                 rolling_cfg: Optional[dict] = None,
                 gradient_checkpointing: bool = False,
                 c_base: int = 128, dropout: float = 0.05,
                 blocks_per_stage: int = 4,
                 transolver_stages=(), transolver_k=128,
                 transolver_slice_dim: int = 64):
        super().__init__()
        self.save_hyperparameters()

        # One noisy target + prescribed cross-field + target initial condition.
        self.unet = UNetDenoiser(
            c_in=3,
            c_out=1,
            c_base=c_base,
            dropout=dropout,
            attn_resolutions=(2, 4, 8, 16),
            heads=8,
            dim_head=64,
            blocks_per_stage=blocks_per_stage,
            transolver_stages=tuple(transolver_stages),
            transolver_k=(tuple(int(k) for k in transolver_k)
                          if isinstance(transolver_k, (tuple, list))
                          else int(transolver_k)),
            transolver_slice_dim=int(transolver_slice_dim),
        )

        if gradient_checkpointing:
            enable_gradient_checkpointing(self.unet)

        self.target_field = str(target_field)

        trainable = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        print(f"\n[DDPMDataSpace-{target_field}] Architecture Summary:")
        prescribed_field = "V" if self.target_field == "U" else "U"
        print(f"  Conditional model: {self.target_field}|{prescribed_field}")
        print("  UNet input: 3 channels (1 noisy target + 1 prescribed + 1 init)")
        print("  UNet output: 1 channel (predicted noise)")
        print("  Causal temporal attention: enabled")
        print(f"  c_base={c_base}, blocks_per_stage={blocks_per_stage}, dropout={dropout}")
        if transolver_stages:
            print(f"  Transolver stages={tuple(transolver_stages)}")
            print(f"  Transolver K map={getattr(self.unet, 'transolver_k_map', {})}")
        else:
            print("  Transolver spatial attention: disabled")
        print(f"  Gradient checkpointing: {gradient_checkpointing}")
        print(f"  Trainable params: {trainable:,}")

        # Wrap UNet in DDPMConditional for noise schedule
        self.ddpm = DDPMConditional(self.unet, steps=int(steps), device=torch.device("cpu"))
        self.ema = None

        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.min_snr = bool(min_snr)
        self.conditioning_noise = bool(conditioning_noise)

        # Data-space normalization stats (set in on_fit_start)
        self.mu_c = None; self.sd_c = None
        self.mu_x = None; self.sd_x = None

        # Loss selection
        lt = str(loss_type).lower().strip()
        if lt not in ("regular", "rolling"):
            raise ValueError(f"loss_type must be 'regular' or 'rolling', got {loss_type!r}")
        self.loss_type = lt
        self.rolling_cfg = dict(rolling_cfg or {})

    def _compute_loss(self, *, x0, prescribed, init) -> torch.Tensor:
        if self.loss_type == "regular":
            return diffusion_loss_data_space(
                self.unet, self.ddpm, x0, prescribed, init,
                emb_dim=128,
                min_snr=self.min_snr,
                conditioning_noise=self.conditioning_noise,
            )

        # rolling
        return rolling_diffusion_loss_data_space(
            self.unet, self.ddpm, x0, prescribed, init,
            **self.rolling_cfg,
        )

    def on_fit_start(self):
        dm = self.trainer.datamodule
        self.mu_c = dm.mu_c.to(self.device)
        self.sd_c = dm.sd_c.to(self.device)
        self.mu_x = dm.mu_x.to(self.device)
        self.sd_x = dm.sd_x.to(self.device)

        self.ddpm = self.ddpm.to(self.device)
        self.ddpm.set_normalization_stats(
            mu_c=self.mu_c, sd_c=self.sd_c,
            mu_o=self.mu_x, sd_o=self.sd_x,
        )
        self.ema = EMA(self.unet, decay=self.hparams.ema_decay)

    def training_step(self, batch, batch_idx):
        cond, x0 = batch

        # Normalize in data space
        cond_norm = normalize(cond, self.mu_c, self.sd_c)
        prescribed = cond_norm[:, 0:1, :, :]
        init = cond_norm[:, 1:2, :, :]
        x0 = normalize(x0, self.mu_x, self.sd_x)

        loss = self._compute_loss(x0=x0, prescribed=prescribed, init=init)

        self.log("ddpm/train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        if (batch_idx % 10 == 0) and self.trainer.is_global_zero:
            print(f"[DDPM-{self.target_field}] epoch={self.current_epoch} "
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
        self.log("ddpm/val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.unet.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Warmup + Cosine annealing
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
            print(f"\n[DDPM-{self.target_field}] Epoch {self.current_epoch} | LR: {current_lr:.2e}\n")

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint['ema_state_dict'] = self.ema.shadow
            print("[Checkpoint] Saved EMA weights")

        if self.mu_c is not None:
            checkpoint['mu_c'] = self.mu_c.cpu()
            checkpoint['sd_c'] = self.sd_c.cpu()
            checkpoint['mu_o'] = self.mu_x.cpu()
            checkpoint['sd_o'] = self.sd_x.cpu()
            checkpoint['target_field'] = self.target_field
            print("[Checkpoint] Saved data normalization stats")

        prescribed_field = "V" if self.target_field == "U" else "U"
        checkpoint['diffusion_type'] = 'ddpm_dataspace_conditional'
        checkpoint['conditioning_relationship'] = f"{self.target_field}|{prescribed_field}"
        checkpoint['target_channel_names'] = (self.target_field,)
        checkpoint['conditioning_channel_names'] = (
            f"{prescribed_field}_prescribed",
            f"{self.target_field}_initial",
        )

        transolver_k = self.hparams.transolver_k
        if isinstance(transolver_k, (tuple, list)):
            transolver_k = tuple(int(k) for k in transolver_k)
        else:
            transolver_k = int(transolver_k)
        checkpoint['unet_arch_hparams'] = {
            'c_in': 3,
            'c_out': 1,
            'c_base': int(self.hparams.c_base),
            'blocks_per_stage': int(self.hparams.blocks_per_stage),
            'dropout': float(self.hparams.dropout),
            'transolver_stages': tuple(self.hparams.transolver_stages),
            'transolver_k': transolver_k,
            'transolver_k_map': dict(getattr(self.unet, 'transolver_k_map', {})),
            'transolver_slice_dim': int(self.hparams.transolver_slice_dim),
            'causal_temporal_attention': True,
        }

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

            if hasattr(self, 'ddpm') and self.ddpm is not None:
                self.ddpm.set_normalization_stats(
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
        raise ValueError("target_field must be 'U' or 'V'")

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DATA-SPACE DDPM TRAINING (no autoencoder)")
    prescribed_field = "V" if cfg.target_field == "U" else "U"
    print(f"Conditional model: {cfg.target_field}|{prescribed_field}")
    print(f"Loss type: {cfg.loss_type}")
    print(f"Output: {out_dir}")
    print("=" * 80)

    dm = SingleFieldDataModule(
        data_path=cfg.data_path,
        target_field=cfg.target_field,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        val_frac=cfg.val_frac,
        seed=cfg.seed,
    )

    ddpm_ckpt = ModelCheckpoint(
        dirpath=str(out_dir / "ddpm"),
        filename="ddpm-{epoch:04d}-{ddpm/train_loss:.4f}",
        monitor="ddpm/train_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        every_n_epochs=10,  # save last.ckpt every 10 epochs regardless
    )

    trainer = pl.Trainer(
        default_root_dir=str(out_dir / "ddpm"),
        max_epochs=cfg.ddpm_max_epochs,
        accelerator="auto",
        devices="auto",
        strategy=DDPStrategy(find_unused_parameters=True),
        callbacks=[ddpm_ckpt, LearningRateMonitor(logging_interval="step")],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        accumulate_grad_batches=cfg.grad_accum_steps,
        check_val_every_n_epoch=10,
        precision="bf16-mixed",
    )

    # Auto-scale LR
    if cfg.auto_scale_lr:
        world_size = trainer.num_devices if trainer.num_devices > 0 else 1
        effective_batch_size = cfg.batch_size * world_size * cfg.grad_accum_steps
        base_effective_batch = cfg.base_batch_size * 1 * 1
        scale_factor = effective_batch_size / base_effective_batch
        actual_lr = cfg.base_lr * scale_factor

        print(f"\n[Auto LR Scaling] Enabled")
        print(f"  Base: batch={cfg.base_batch_size}, lr={cfg.base_lr:.2e}")
        print(f"  Current: batch={cfg.batch_size}, GPUs={world_size}, grad_accum={cfg.grad_accum_steps}")
        print(f"  Effective batch: {effective_batch_size}, Scale: {scale_factor:.2f}x")
        print(f"  Scaled LR: {actual_lr:.2e}")
    else:
        actual_lr = cfg.ddpm_lr
        print(f"\n[Auto LR Scaling] Disabled - using cfg.ddpm_lr={actual_lr:.2e}")

    # Build rolling kwargs if needed
    rolling_kwargs = None
    if cfg.loss_type.lower().strip() == "rolling":
        rolling_kwargs = dict(
            emb_dim=int(cfg.rolling_emb_dim),
            roll_steps=int(cfg.rolling_roll_steps),
            beta=float(cfg.rolling_beta),
            n_cln=int(cfg.rolling_n_cln),
            min_snr=bool(cfg.min_snr),
            conditioning_noise=bool(cfg.conditioning_noise),
        )

    ddpm_module = DDPMDataSpace(
        target_field=cfg.target_field,
        steps=cfg.ddpm_steps,
        lr=actual_lr,
        weight_decay=cfg.ddpm_wd,
        ema_decay=cfg.ema_decay,
        min_snr=cfg.min_snr,
        conditioning_noise=cfg.conditioning_noise,
        loss_type=cfg.loss_type,
        rolling_cfg=rolling_kwargs,
        gradient_checkpointing=cfg.gradient_checkpointing,
        c_base=cfg.c_base,
        dropout=cfg.dropout,
        blocks_per_stage=cfg.blocks_per_stage,
        transolver_stages=cfg.transolver_stages,
        transolver_k=cfg.transolver_k,
        transolver_slice_dim=cfg.transolver_slice_dim,
    )

    trainer.fit(ddpm_module, datamodule=dm, ckpt_path=cfg.restart_ckpt)

    print(f"\nTraining complete: {ddpm_ckpt.best_model_path}")
    print("=" * 80)


if __name__ == "__main__":
    main(cfg)

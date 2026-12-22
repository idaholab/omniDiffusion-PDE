# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

# %%

# %%
# Joint-field FNO baseline: trains a 2D Fourier Neural Operator directly on
# coupled (U, V) trajectories.  This serves as the "coupled-data deterministic
# surrogate" baseline for comparing against LatentWeave-PDE.
#
# Key difference from LatentWeave: the FNO trains on BOTH fields jointly
# (sees the coupled system), whereas LatentWeave trains separate single-field
# models and composes at inference.
#
# Pipeline:
#   Input:  [u0, v0, t_grid, x_grid]  →  [B, 4, T, X]  (ICs broadcast + coords)
#   Output: [U(t), V(t)]              →  [B, 2, T, X]   (joint trajectories)
#   Loss:   MSE on normalised trajectories

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, random_split

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy

from compositionalDiff.utils.utils import EMA


# =============================================================================
# FNO2D model
# =============================================================================

class SpectralConv2d(nn.Module):
    """2D Fourier spectral convolution (truncated frequency domain)."""

    def __init__(self, in_channels: int, out_channels: int,
                 modes_t: int, modes_x: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_t = modes_t
        self.modes_x = modes_x

        scale = 1.0 / (in_channels * out_channels)
        # Two sets of complex weights: positive and negative T-frequencies.
        # Stored as real [Ci, Co, mt, mx, 2] for AMP compatibility.
        self.w1 = nn.Parameter(scale * torch.randn(
            in_channels, out_channels, modes_t, modes_x, 2))
        self.w2 = nn.Parameter(scale * torch.randn(
            in_channels, out_channels, modes_t, modes_x, 2))

    @staticmethod
    def _cmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Complex einsum multiply: a[B,Ci,mt,mx] x b[Ci,Co,mt,mx] -> [B,Co,mt,mx].
        Both a, b are complex tensors."""
        return torch.einsum("bixy,ioxy->boxy", a, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, X]  (real-valued)
        B, C, T, X = x.shape

        # FFT — cast to float32 for numerical safety under AMP
        x_ft = torch.fft.rfft2(x.float())         # [B, C, T, X//2+1] complex

        w1 = torch.view_as_complex(self.w1.contiguous().float())
        w2 = torch.view_as_complex(self.w2.contiguous().float())

        out_ft = torch.zeros(B, self.out_channels, T, X // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        # Positive T-frequencies [0 : modes_t]
        out_ft[:, :, :self.modes_t, :self.modes_x] = self._cmul(
            x_ft[:, :, :self.modes_t, :self.modes_x], w1)

        # Negative T-frequencies [-modes_t :]
        out_ft[:, :, -self.modes_t:, :self.modes_x] = self._cmul(
            x_ft[:, :, -self.modes_t:, :self.modes_x], w2)

        return torch.fft.irfft2(out_ft, s=(T, X)).to(x.dtype)


class FourierLayer(nn.Module):
    """One FNO block: spectral conv + pointwise conv + residual + GELU."""

    def __init__(self, width: int, modes_t: int, modes_x: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes_t, modes_x)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.gelu(self.spectral(x) + self.pointwise(x))


class FNO2D(nn.Module):
    """2D Fourier Neural Operator.

    Architecture:
        lift → [FourierLayer] × n_layers → project
    """

    def __init__(
        self,
        c_in: int = 4,      # u0 + v0 + t_grid + x_grid
        c_out: int = 2,     # U + V
        width: int = 128,
        modes_t: int = 16,
        modes_x: int = 16,
        n_layers: int = 4,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out

        self.lift = nn.Conv2d(c_in, width, kernel_size=1)

        self.layers = nn.ModuleList([
            FourierLayer(width, modes_t, modes_x)
            for _ in range(n_layers)
        ])

        self.project = nn.Sequential(
            nn.Conv2d(width, width * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 4, c_out, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, c_in, T, X]
        x = self.lift(x)
        for layer in self.layers:
            x = layer(x)
        return self.project(x)   # [B, c_out, T, X]


# =============================================================================
# Config
# =============================================================================
@dataclass
class TrainConfig:
    data_path: str
    out_dir: str = "./checkpoints_FNO_joint"
    batch_size: int = 32
    num_workers: int = 0
    n_train: Optional[int] = None   # if set, use only this many samples for train+val
    val_frac: float = 0.05
    seed: int = 123
    grad_accum_steps: int = 1

    # FNO architecture  (~67M params ≈ ERDM UNet's ~72.5M)
    fno_width: int = 128
    fno_modes_t: int = 16
    fno_modes_x: int = 16
    fno_n_layers: int = 4
    fno_add_grid: bool = True     # append (t, x) coordinate channels

    # Training
    max_epochs: int = 2000
    lr: float = 1e-3
    wd: float = 1e-4
    ema_decay: float = 0.999

    # Memory optimization
    gradient_checkpointing: bool = False

    # Auto LR scaling
    auto_scale_lr: bool = True
    base_batch_size: int = 64
    base_lr: float = 1e-3


cfg = TrainConfig(
    data_path="burger_dataset_uv_joint_train_10000.pt",
    out_dir="./checkpoints_FNO_joint_Burger",
    n_train=500,
)


# =============================================================================
# Dataset: loads joint (U, V) data
# =============================================================================

class TorchRDDatasetJoint(Dataset):
    """Loads both U and V trajectories for joint FNO training.

    Returns:
        inp: [2, T, X]  — u0 and v0 broadcast over time
        out: [2, T, X]  — U and V trajectories
    """

    def __init__(self, torch_path: str):
        super().__init__()
        data: Dict[str, Any] = torch.load(torch_path, map_location="cpu")

        self.U = data["U"].to(torch.float32)          # [N, T, X]
        self.V = data["V"].to(torch.float32)
        self.initU = data["initU"].to(torch.float32)   # [N, T, X] (u0 broadcast)
        self.initV = data["initV"].to(torch.float32)

        assert self.U.shape == self.V.shape == self.initU.shape == self.initV.shape

    def __len__(self) -> int:
        return self.U.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Input: ICs broadcast over time [2, T, X]
        inp = torch.stack([self.initU[idx], self.initV[idx]], dim=0)
        # Target: full trajectories [2, T, X]
        out = torch.stack([self.U[idx], self.V[idx]], dim=0)
        return inp, out


def compute_channel_stats(x: torch.Tensor, eps: float = 1e-6):
    """Per-channel mean and std over [N, C, T, X]."""
    mu = x.mean(dim=(0, 2, 3), keepdim=True)
    var = x.var(dim=(0, 2, 3), unbiased=False, keepdim=True)
    sd = (var + eps).sqrt()
    return mu, sd


def normalize(x, mu, sd):
    return (x - mu) / sd


class JointFieldDataModule(pl.LightningDataModule):
    def __init__(self, *, data_path, batch_size, num_workers=0,
                 val_frac=0.05, seed=123, pin_memory=True, n_train=None):
        super().__init__()
        self.data_path = data_path
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory)
        self.n_train = n_train

        self.train_set = None
        self.val_set = None
        self.mu_inp = None; self.sd_inp = None
        self.mu_out = None; self.sd_out = None

    def setup(self, stage=None):
        full = TorchRDDatasetJoint(self.data_path)
        n = len(full)

        # Optionally subset to n_train total samples before train/val split
        if self.n_train is not None and self.n_train < n:
            full = Subset(full, list(range(self.n_train)))
            n = self.n_train

        n_val = max(1, int(self.val_frac * n))
        n_train = n - n_val

        self.train_set, self.val_set = random_split(
            full, lengths=[n_train, n_val],
            generator=torch.Generator().manual_seed(self.seed),
        )

        inp_list, out_list = [], []
        for i in range(len(self.train_set)):
            inp, out = self.train_set[i]
            inp_list.append(inp)
            out_list.append(out)

        inp_all = torch.stack(inp_list, dim=0)   # [N, 2, T, X]
        out_all = torch.stack(out_list, dim=0)

        self.mu_inp, self.sd_inp = compute_channel_stats(inp_all)
        self.mu_out, self.sd_out = compute_channel_stats(out_all)

        print(f"[JointDataModule] Train: {n_train}, Val: {n_val}")
        print(f"  Input (ICs) channels: 2, Output (U,V) channels: 2")

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True,
                         num_workers=self.num_workers, pin_memory=self.pin_memory,
                         persistent_workers=(self.num_workers > 0))

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False,
                         num_workers=self.num_workers, pin_memory=self.pin_memory,
                         persistent_workers=(self.num_workers > 0))


# =============================================================================
# Coordinate grids
# =============================================================================

def make_coord_grids(T: int, X: int, device: torch.device) -> torch.Tensor:
    """Create normalised coordinate grids [2, T, X] (t_grid, x_grid)."""
    t = torch.linspace(0, 1, T, device=device).view(T, 1).expand(T, X)
    x = torch.linspace(0, 1, X, device=device).view(1, X).expand(T, X)
    return torch.stack([t, x], dim=0)   # [2, T, X]


# =============================================================================
# Gradient checkpointing for FNO
# =============================================================================

def enable_gradient_checkpointing_fno(model: FNO2D):
    """Wrap each FourierLayer's forward with gradient checkpointing."""
    from torch.utils.checkpoint import checkpoint as ckpt

    for i, layer in enumerate(model.layers):
        orig = layer.forward

        def _make_ckpt_fwd(fn):
            def _fwd(x):
                return ckpt(fn, x, use_reentrant=False)
            return _fwd

        layer.forward = _make_ckpt_fwd(orig)


# =============================================================================
# Lightning Module: FNOJoint
# =============================================================================

class FNOJoint(pl.LightningModule):
    """FNO trained on joint (U, V) coupled data — deterministic surrogate baseline.

    Trained with MSE loss on normalised trajectories.
    """

    def __init__(
        self,
        *,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        ema_decay: float = 0.999,
        add_grid: bool = True,
        gradient_checkpointing: bool = False,
        # FNO architecture
        fno_width: int = 128,
        fno_modes_t: int = 16,
        fno_modes_x: int = 16,
        fno_n_layers: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.add_grid = bool(add_grid)

        c_in = 4 if add_grid else 2    # ICs + optional coords
        c_out = 2                       # U + V

        self.model = FNO2D(
            c_in=c_in,
            c_out=c_out,
            width=fno_width,
            modes_t=fno_modes_t,
            modes_x=fno_modes_x,
            n_layers=fno_n_layers,
        )

        if gradient_checkpointing:
            enable_gradient_checkpointing_fno(self.model)

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n[FNOJoint] Architecture Summary:")
        print(f"  FNO2D: width={fno_width}, modes=({fno_modes_t},{fno_modes_x}), "
              f"layers={fno_n_layers}")
        print(f"  Input channels: {c_in} ({'ICs + coords' if add_grid else 'ICs only'})")
        print(f"  Output channels: {c_out} (U, V)")
        print(f"  Trainable params: {trainable:,}")

        # Normalization stats (set in on_fit_start)
        self.mu_inp = None; self.sd_inp = None
        self.mu_out = None; self.sd_out = None

        self._coord_cache = None   # cached coordinate grids

        # EMA
        self.ema = None

    def on_fit_start(self):
        dm = self.trainer.datamodule
        self.mu_inp = dm.mu_inp.to(self.device)
        self.sd_inp = dm.sd_inp.to(self.device)
        self.mu_out = dm.mu_out.to(self.device)
        self.sd_out = dm.sd_out.to(self.device)

        self.ema = EMA(self.model, decay=self.hparams.ema_decay)

    def _get_grids(self, T: int, X: int, B: int) -> torch.Tensor:
        """Get cached coordinate grids [B, 2, T, X]."""
        if (self._coord_cache is None
                or self._coord_cache.shape != (1, 2, T, X)
                or self._coord_cache.device != self.device):
            self._coord_cache = make_coord_grids(T, X, self.device).unsqueeze(0)
        return self._coord_cache.expand(B, -1, -1, -1)

    def _forward_step(self, batch):
        inp, target = batch   # [B, 2, T, X] each

        # Normalise
        inp_norm = normalize(inp, self.mu_inp, self.sd_inp)
        target_norm = normalize(target, self.mu_out, self.sd_out)

        B, _, T, X = inp_norm.shape

        # Optionally append coordinate grids
        if self.add_grid:
            grids = self._get_grids(T, X, B)                      # [B, 2, T, X]
            fno_in = torch.cat([inp_norm, grids], dim=1)           # [B, 4, T, X]
        else:
            fno_in = inp_norm                                      # [B, 2, T, X]

        # Forward
        pred = self.model(fno_in)                                  # [B, 2, T, X]

        # Loss: MSE on normalised trajectories
        loss = F.mse_loss(pred, target_norm)

        return loss

    def training_step(self, batch, batch_idx):
        loss = self._forward_step(batch)

        self.log("fno/train_loss", loss, on_step=True, on_epoch=True,
                 prog_bar=True, sync_dist=True)

        if (batch_idx % 10 == 0) and self.trainer.is_global_zero:
            print(f"[FNO] epoch={self.current_epoch} "
                  f"batch_idx={batch_idx} loss={loss.detach().item():.6g}", flush=True)

        self.ema.update(self.model)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._forward_step(batch)
        self.log("fno/val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # Warmup + Cosine annealing (same schedule as ERDM)
        from torch.optim.lr_scheduler import LambdaLR

        warmup_epochs = 200
        total_epochs = self.trainer.max_epochs
        min_lr_ratio = 0.01

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return epoch / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                cosine_decay = 0.5 * (1 + math.cos(progress * math.pi))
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
            print(f"\n[FNO] Epoch {self.current_epoch} | LR: {current_lr:.2e}\n")

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint['ema_state_dict'] = self.ema.shadow
            print("[Checkpoint] Saved EMA weights")

        if self.mu_inp is not None:
            checkpoint['mu_inp'] = self.mu_inp.cpu()
            checkpoint['sd_inp'] = self.sd_inp.cpu()
            checkpoint['mu_out'] = self.mu_out.cpu()
            checkpoint['sd_out'] = self.sd_out.cpu()
            print("[Checkpoint] Saved normalization stats")

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)

        if 'ema_state_dict' in checkpoint and self.ema is not None:
            self.ema.shadow = checkpoint['ema_state_dict']
            print("[Checkpoint] Loaded EMA weights")

        if 'mu_inp' in checkpoint:
            self.mu_inp = checkpoint['mu_inp'].to(self.device)
            self.sd_inp = checkpoint['sd_inp'].to(self.device)
            self.mu_out = checkpoint['mu_out'].to(self.device)
            self.sd_out = checkpoint['sd_out'].to(self.device)
            print("[Checkpoint] Loaded normalization stats")


# =============================================================================
# Main
# =============================================================================
def main(cfg: TrainConfig):
    pl.seed_everything(cfg.seed, workers=True)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("JOINT-FIELD FNO BASELINE TRAINING")
    print(f"FNO: width={cfg.fno_width}, modes=({cfg.fno_modes_t},{cfg.fno_modes_x}), "
          f"layers={cfg.fno_n_layers}")
    print(f"Grid coords: {cfg.fno_add_grid}")
    print(f"Output: {out_dir}")
    print("=" * 80)

    dm = JointFieldDataModule(
        data_path=cfg.data_path,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        val_frac=cfg.val_frac,
        seed=cfg.seed,
        n_train=cfg.n_train,
    )

    ckpt_callback = ModelCheckpoint(
        dirpath=str(out_dir / "fno"),
        filename="fno-{epoch:04d}-{fno/val_loss:.6f}",
        monitor="fno/val_loss",
        mode="min",
        save_top_k=2,
    )

    trainer = pl.Trainer(
        default_root_dir=str(out_dir / "fno"),
        max_epochs=cfg.max_epochs,
        accelerator="auto",
        devices="auto",
        strategy=DDPStrategy(find_unused_parameters=False),
        callbacks=[ckpt_callback, LearningRateMonitor(logging_interval="step")],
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
        print(f"  Current: batch={cfg.batch_size}, GPUs={world_size}, "
              f"grad_accum={cfg.grad_accum_steps}")
        print(f"  Effective batch: {effective_batch_size}, Scale: {scale_factor:.2f}x")
        print(f"  Scaled LR: {actual_lr:.2e}")
    else:
        actual_lr = cfg.lr
        print(f"\n[Auto LR Scaling] Disabled - using cfg.lr={actual_lr:.2e}")

    module = FNOJoint(
        lr=actual_lr,
        weight_decay=cfg.wd,
        ema_decay=cfg.ema_decay,
        add_grid=cfg.fno_add_grid,
        gradient_checkpointing=cfg.gradient_checkpointing,
        fno_width=cfg.fno_width,
        fno_modes_t=cfg.fno_modes_t,
        fno_modes_x=cfg.fno_modes_x,
        fno_n_layers=cfg.fno_n_layers,
    )

    trainer.fit(module, datamodule=dm)

    print(f"\nTraining complete: {ckpt_callback.best_model_path}")
    print("=" * 80)


if __name__ == "__main__":
    main(cfg)

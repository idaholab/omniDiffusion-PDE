# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

# %%
"""Data-space ERDM training for coupled 1D-space PDE trajectories.

The two physical fields are denoised jointly over rolling space-time windows:

    target = [U, V]       with shape [2, T, X]
    cond   = [initU, initV] with shape [2, T, X]

This is the rolling counterpart of ``train_2D_EDMCoupled.py`` and preserves
the ERDM schedule, causal UNet, and training settings from
``train_2D_ERDM.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader, Dataset, random_split

from compositionalDiff.diffusion.ddpm_latent import EDMRolling
from compositionalDiff.models.edm_precond_wrapper import EDMPrecondWrapper
from compositionalDiff.models.unetAttn_gated_causal_simple import UNetDenoiser
from compositionalDiff.utils.utils import EMA

@dataclass
class TrainConfig:
    data_path: str
    out_dir: str = "./checkpoints_ERDM_dataspace_coupled"
    batch_size: int = 16
    num_workers: int = 0
    val_frac: float = 0.05
    seed: int = 123
    grad_accum_steps: int = 2

    # ERDM optimization.
    erdm_max_epochs: int = 500
    erdm_lr: float = 1e-4
    erdm_wd: float = 1e-4
    ema_decay: float = 0.999

    # Automatic learning-rate scaling.
    auto_scale_lr: bool = False
    base_batch_size: int = 32
    base_lr: float = 1e-4

    # EDM schedule and preconditioning.
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    rho: float = -10.0
    sigma_data: float = 1.0
    P_mean: float = 0.5
    P_std: float = 1.2

    # Rolling schedule.
    rolling_roll_steps: int = 16
    rolling_n_cln: int = 1
    rolling_emb_dim: int = 128

    # Causal UNet architecture.
    c_base: int = 128
    dropout: float = 0.05
    blocks_per_stage: int = 4
    transolver_stages: tuple = ()
    transolver_k: Any = 128
    transolver_slice_dim: int = 64


# Select either the FHN or Burgers joint dataset here.
cfg = TrainConfig(
    data_path=(
        "burger_dataset_uv_joint_train_10000.pt"
    ),
    out_dir="./checkpoints_ERDM_dataspace_Coupled_Burgers_50W",
    rolling_roll_steps=50,
    # transolver_stages=("enc1", "enc2", "dec1", "dec2"),
    # transolver_k=(32, 16, 32, 16),
    # transolver_slice_dim=64,
)


class TorchRDDatasetCoupled(Dataset):
    """Load joint FHN/Burgers trajectories and their initial conditions."""

    def __init__(self, torch_path: str):
        super().__init__()
        load_kwargs: Dict[str, Any] = {"map_location": "cpu"}
        try:
            data: Dict[str, Any] = torch.load(
                torch_path,
                mmap=True,
                **load_kwargs,
            )
        except TypeError:
            data = torch.load(torch_path, **load_kwargs)

        required = ("U", "V", "initU", "initV")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Joint dataset is missing required keys: {missing}")

        self.U = data["U"].to(torch.float32)
        self.V = data["V"].to(torch.float32)
        self.initU = data["initU"].to(torch.float32)
        self.initV = data["initV"].to(torch.float32)

        tensors = (self.U, self.V, self.initU, self.initV)
        if any(x.ndim != 3 for x in tensors):
            shapes = {name: tuple(data[name].shape) for name in required}
            raise ValueError(f"Expected all joint fields to be [N,T,X], got {shapes}")
        if not all(x.shape == self.U.shape for x in tensors[1:]):
            shapes = {name: tuple(data[name].shape) for name in required}
            raise ValueError(f"Joint field shape mismatch: {shapes}")

    def __len__(self) -> int:
        return int(self.U.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        target = torch.stack([self.U[idx], self.V[idx]], dim=0)
        cond = torch.stack([self.initU[idx], self.initV[idx]], dim=0)
        return cond, target


def compute_dataset_channel_stats(
    dataset: Dataset,
    *,
    batch_size: int = 16,
    eps: float = 1e-6,
):
    """Compute conditioning and target statistics without stacking the dataset."""
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=0,
    )
    cond_sum = cond_sq_sum = target_sum = target_sq_sum = None
    cond_count = target_count = 0

    for cond, target in loader:
        cond64 = cond.to(torch.float64)
        target64 = target.to(torch.float64)
        reduce_dims = (0, 2, 3)

        batch_cond_sum = cond64.sum(dim=reduce_dims)
        batch_target_sum = target64.sum(dim=reduce_dims)
        batch_cond_sq_sum = cond64.square().sum(dim=reduce_dims)
        batch_target_sq_sum = target64.square().sum(dim=reduce_dims)

        if cond_sum is None:
            cond_sum = batch_cond_sum
            cond_sq_sum = batch_cond_sq_sum
            target_sum = batch_target_sum
            target_sq_sum = batch_target_sq_sum
        else:
            cond_sum += batch_cond_sum
            cond_sq_sum += batch_cond_sq_sum
            target_sum += batch_target_sum
            target_sq_sum += batch_target_sq_sum

        cond_count += cond.shape[0] * cond.shape[2] * cond.shape[3]
        target_count += target.shape[0] * target.shape[2] * target.shape[3]

    if cond_sum is None or target_sum is None:
        raise ValueError("Cannot compute normalization statistics from an empty dataset")

    mu_c = cond_sum / cond_count
    var_c = (cond_sq_sum / cond_count - mu_c.square()).clamp_min(0.0)
    mu_x = target_sum / target_count
    var_x = (target_sq_sum / target_count - mu_x.square()).clamp_min(0.0)

    stats = (
        mu_c.view(1, -1, 1, 1),
        (var_c + eps).sqrt().view(1, -1, 1, 1),
        mu_x.view(1, -1, 1, 1),
        (var_x + eps).sqrt().view(1, -1, 1, 1),
    )
    return tuple(x.to(torch.float32) for x in stats)


def normalize(x: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return (x - mu) / sd


class CoupledDataModule(pl.LightningDataModule):
    def __init__(
        self,
        *,
        data_path: str,
        batch_size: int,
        num_workers: int = 0,
        val_frac: float = 0.05,
        seed: int = 123,
        pin_memory: bool = True,
    ):
        super().__init__()
        self.data_path = data_path
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory)

        self.train_set = None
        self.val_set = None
        self.mu_c = None
        self.sd_c = None
        self.mu_x = None
        self.sd_x = None

    def setup(self, stage=None):
        if self.train_set is not None:
            return

        full = TorchRDDatasetCoupled(self.data_path)
        n = len(full)
        if n < 2:
            raise ValueError("Coupled ERDM training requires at least two samples")
        if not (0.0 < self.val_frac < 1.0):
            raise ValueError(f"val_frac must lie in (0,1), got {self.val_frac}")

        n_val = max(1, int(self.val_frac * n))
        n_train = n - n_val
        self.train_set, self.val_set = random_split(
            full,
            lengths=[n_train, n_val],
            generator=torch.Generator().manual_seed(self.seed),
        )

        stats_batch_size = min(self.batch_size, 32)
        self.mu_c, self.sd_c, self.mu_x, self.sd_x = compute_dataset_channel_stats(
            self.train_set,
            batch_size=stats_batch_size,
        )

        print(f"[CoupledDataModule] Train: {n_train}, Val: {n_val}")
        print(f"  target channels [U,V] mu={self.mu_x.flatten().tolist()}")
        print(f"  target channels [U,V] sd={self.sd_x.flatten().tolist()}")
        print(f"  init channels [initU,initV] mu={self.mu_c.flatten().tolist()}")
        print(f"  init channels [initU,initV] sd={self.sd_c.flatten().tolist()}")

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )


def _build_sigma_time_embeddings(sigma: torch.Tensor, emb_dim: int = 128):
    """Build the global coarse diffusion embedding from mean window sigma."""
    c_noise = 0.25 * torch.log(sigma.clamp(min=1e-10))
    half_dim = emb_dim // 2
    if half_dim < 2:
        raise ValueError(f"emb_dim must be at least 4, got {emb_dim}")
    scale = torch.log(torch.tensor(10000.0, device=c_noise.device)) / (half_dim - 1)
    frequencies = torch.exp(torch.arange(half_dim, device=c_noise.device) * -scale)
    emb = c_noise[:, None].float() * frequencies[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)


def _make_per_frame_noise_channel(
    sigma_w: torch.Tensor,
    shape_like: torch.Tensor,
) -> torch.Tensor:
    """Broadcast c_noise=0.25*log(sigma) as one channel over space."""
    B, W = sigma_w.shape
    c_noise = 0.25 * torch.log(sigma_w.clamp(min=1e-10))
    tail_ones = [1] * (shape_like.dim() - 3)
    noise_ch = c_noise.view(B, 1, W, *tail_ones)
    return noise_ch.expand(B, 1, W, *shape_like.shape[3:])


def erdm_loss_dataspace_coupled(
    x0: torch.Tensor,
    initial: torch.Tensor,
    *,
    edm: EDMRolling,
    precond_wrapper: EDMPrecondWrapper,
    emb_dim: int = 128,
    roll_steps: int = 16,
    n_cln: int = 1,
) -> torch.Tensor:
    """Apply the ERDM rolling-window loss jointly to U and V."""
    if x0.ndim != 4 or initial.ndim != 4:
        raise ValueError("x0 and initial must be [B,2,T,X]")
    if x0.shape != initial.shape or x0.shape[1] != 2:
        raise ValueError(
            f"Expected matching two-channel tensors, got {tuple(x0.shape)} and "
            f"{tuple(initial.shape)}"
        )

    device = x0.device
    B, _C, T, _X = x0.shape
    W = int(min(roll_steps, T))
    if not (0 <= n_cln < W):
        raise ValueError(f"n_cln must satisfy 0 <= n_cln < W ({W}), got {n_cln}")

    t0 = torch.randint(0, T - W + 1, (1,), device=device).item() if T > W else 0
    x0_win = x0[:, :, t0 : t0 + W]
    init_win = initial[:, :, t0 : t0 + W]

    t = torch.rand(B, device=device)
    w = torch.arange(W, device=device).view(1, W).expand(B, W)
    t_wt = (1.0 - (w.float() - t.view(B, 1)) / W).clamp(0.0, 1.0)
    if n_cln > 0:
        t_wt[:, :n_cln] = 1.0

    sigma_w = edm.sigma_schedule(t_wt)
    tail_ones = [1] * (x0_win.dim() - 3)
    sigma_exp = sigma_w.view(B, 1, W, *tail_ones)
    x_bar = x0_win + sigma_exp * torch.randn_like(x0_win)

    noise_channel = _make_per_frame_noise_channel(sigma_w, x0_win)
    cond = torch.cat([init_win, noise_channel], dim=1)
    sigma_mean = sigma_w.mean(dim=1)
    diff_emb = _build_sigma_time_embeddings(sigma_mean, emb_dim)
    D_theta = precond_wrapper(x_bar, cond, sigma_w, diff_emb)

    mask = t_wt < 1.0
    mask_exp = mask.view(B, 1, W, *tail_ones)
    weight = edm.loss_weight(sigma_w)
    weight_exp = weight.view(B, 1, W, *tail_ones)

    err = (D_theta - x0_win).pow(2)
    spatial_dims = tuple(range(3, x0_win.dim()))
    reduce_dims = (1,) + spatial_dims
    err_per_frame = err.mean(dim=reduce_dims, keepdim=True)
    weighted_err = weight_exp * err_per_frame
    return (weighted_err * mask_exp).sum() / (mask_exp.sum() + 1e-8)


class ERDMDataSpaceCoupled(pl.LightningModule):
    def __init__(
        self,
        *,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        ema_decay: float = 0.999,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = -10.0,
        sigma_data: float = 1.0,
        P_mean: float = 0.5,
        P_std: float = 1.2,
        rolling_roll_steps: int = 16,
        rolling_n_cln: int = 1,
        rolling_emb_dim: int = 128,
        c_base: int = 128,
        dropout: float = 0.05,
        blocks_per_stage: int = 4,
        transolver_stages=(),
        transolver_k=128,
        transolver_slice_dim: int = 64,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Two noisy targets + two initial conditions + one framewise noise channel.
        self.unet = UNetDenoiser(
            c_in=5,
            c_out=2,
            c_base=c_base,
            dropout=dropout,
            attn_resolutions=(2, 4, 8, 16),
            heads=8,
            dim_head=64,
            blocks_per_stage=blocks_per_stage,
            transolver_stages=tuple(transolver_stages),
            transolver_k=(
                tuple(int(k) for k in transolver_k)
                if isinstance(transolver_k, (tuple, list))
                else int(transolver_k)
            ),
            transolver_slice_dim=int(transolver_slice_dim),
        )

        trainable = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        print("\n[ERDM-DataSpace-Coupled] Architecture Summary:")
        print("  UNet input: 5 channels (2 noisy + 2 initial + 1 framewise noise)")
        print("  UNet output: 2 channels [U,V]")
        print(f"  c_base={c_base}, blocks_per_stage={blocks_per_stage}, dropout={dropout}")
        print("  Causal temporal attention: enabled")
        if transolver_stages:
            print(f"  Transolver stages={tuple(transolver_stages)}")
            print(f"  Transolver K map={getattr(self.unet, 'transolver_k_map', {})}")
        else:
            print("  Transolver spatial attention: disabled")
        print(f"  Trainable: {trainable:,} params\n")

        self.edm = EDMRolling(
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            rho=rho,
            sigma_data=sigma_data,
            P_mean=P_mean,
            P_std=P_std,
        )
        self.precond_wrapper = EDMPrecondWrapper(
            denoiser=self.unet,
            sigma_data=sigma_data,
        )

        self.ema = None
        self._pending_ema_state = None
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.mu_c = None
        self.sd_c = None
        self.mu_x = None
        self.sd_x = None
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
            mu_c=self.mu_c,
            sd_c=self.sd_c,
            mu_o=self.mu_x,
            sd_o=self.sd_x,
        )
        self.ema = EMA(self.unet, decay=self.hparams.ema_decay)
        if self._pending_ema_state is not None:
            self.ema.shadow = [x.to(self.device) for x in self._pending_ema_state]
            self._pending_ema_state = None

    def _compute_loss(self, x0: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
        return erdm_loss_dataspace_coupled(
            x0,
            initial,
            edm=self.edm,
            precond_wrapper=self.precond_wrapper,
            emb_dim=self.rolling_emb_dim,
            roll_steps=self.rolling_roll_steps,
            n_cln=self.rolling_n_cln,
        )

    def _shared_step(self, batch, stage: str, batch_idx: int) -> torch.Tensor:
        cond, x0 = batch
        initial = normalize(cond, self.mu_c, self.sd_c)
        x0 = normalize(x0, self.mu_x, self.sd_x)
        loss = self._compute_loss(x0, initial)

        self.log(
            f"erdm/{stage}_loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        if stage == "train" and batch_idx % 10 == 0 and self.trainer.is_global_zero:
            print(
                f"[ERDM-Coupled] epoch={self.current_epoch} "
                f"batch_idx={batch_idx} loss={loss.detach().item():.6g}",
                flush=True,
            )
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._shared_step(batch, "train", batch_idx)
        self.ema.update(self.unet)
        return loss

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val", batch_idx)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.unet.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        from torch.optim.lr_scheduler import LambdaLR

        warmup_epochs = 50
        total_epochs = self.trainer.max_epochs
        min_lr_ratio = 0.01

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return epoch / warmup_epochs
            denominator = max(total_epochs - warmup_epochs, 1)
            progress = (epoch - warmup_epochs) / denominator
            cosine_decay = 0.5 * (
                1 + torch.cos(torch.tensor(progress * 3.14159))
            )
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": LambdaLR(optimizer, lr_lambda=lr_lambda),
                "interval": "epoch",
            },
        }

    def on_train_epoch_start(self):
        if self.trainer.is_global_zero:
            current_lr = self.trainer.optimizers[0].param_groups[0]["lr"]
            print(f"\n[ERDM-Coupled] Epoch {self.current_epoch} | LR: {current_lr:.2e}\n")

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint["ema_state_dict"] = [x.cpu() for x in self.ema.shadow]

        if self.mu_c is not None:
            checkpoint["mu_c"] = self.mu_c.cpu()
            checkpoint["sd_c"] = self.sd_c.cpu()
            checkpoint["mu_o"] = self.mu_x.cpu()
            checkpoint["sd_o"] = self.sd_x.cpu()

        checkpoint["edm_params"] = {
            "sigma_min": self.edm.sigma_min,
            "sigma_max": self.edm.sigma_max,
            "rho": self.edm.rho,
            "sigma_data": self.edm.sigma_data,
            "P_mean": self.edm.P_mean,
            "P_std": self.edm.P_std,
        }
        checkpoint["diffusion_type"] = "erdm_dataspace_coupled"
        checkpoint["model_type"] = "erdm_coupled"
        checkpoint["target_field"] = "UV"
        checkpoint["target_channel_names"] = ("U", "V")
        checkpoint["conditioning_channel_names"] = ("initU", "initV")

        transolver_k = self.hparams.transolver_k
        if isinstance(transolver_k, (tuple, list)):
            transolver_k = tuple(int(k) for k in transolver_k)
        else:
            transolver_k = int(transolver_k)
        checkpoint["unet_arch_hparams"] = {
            "c_in": 5,
            "c_out": 2,
            "c_base": int(self.hparams.c_base),
            "blocks_per_stage": int(self.hparams.blocks_per_stage),
            "dropout": float(self.hparams.dropout),
            "transolver_stages": tuple(self.hparams.transolver_stages),
            "transolver_k": transolver_k,
            "transolver_k_map": dict(getattr(self.unet, "transolver_k_map", {})),
            "transolver_slice_dim": int(self.hparams.transolver_slice_dim),
        }

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if "ema_state_dict" in checkpoint:
            self._pending_ema_state = checkpoint["ema_state_dict"]

        if "mu_c" in checkpoint:
            self.mu_c = checkpoint["mu_c"].to(self.device)
            self.sd_c = checkpoint["sd_c"].to(self.device)
            self.mu_x = checkpoint["mu_o"].to(self.device)
            self.sd_x = checkpoint["sd_o"].to(self.device)
            self.edm.set_normalization_stats(
                mu_c=self.mu_c,
                sd_c=self.sd_c,
                mu_o=self.mu_x,
                sd_o=self.sd_x,
            )


def main(config: TrainConfig):
    pl.seed_everything(config.seed, workers=True)

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DATA-SPACE ERDM TRAINING - COUPLED [U,V]")
    print(f"Data: {config.data_path}")
    print(f"Output: {out_dir}")
    print(
        f"Diffusion: EDM rolling, sigma=[{config.sigma_min},{config.sigma_max}], "
        f"rho={config.rho}"
    )
    print(
        f"Rolling: W={config.rolling_roll_steps}, "
        f"n_cln={config.rolling_n_cln}"
    )
    print("=" * 80)

    data_module = CoupledDataModule(
        data_path=config.data_path,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_frac=config.val_frac,
        seed=config.seed,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(out_dir / "erdm"),
        filename="erdm-coupled-{epoch:04d}-{erdm/train_loss:.4f}",
        monitor="erdm/train_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )

    trainer = pl.Trainer(
        default_root_dir=str(out_dir / "erdm"),
        max_epochs=config.erdm_max_epochs,
        accelerator="auto",
        devices="auto",
        strategy=DDPStrategy(find_unused_parameters=True),
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor(logging_interval="step"),
        ],
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        accumulate_grad_batches=config.grad_accum_steps,
        check_val_every_n_epoch=10,
        precision="bf16-mixed",
    )

    if config.auto_scale_lr:
        world_size = max(int(trainer.num_devices), 1)
        effective_batch_size = (
            config.batch_size * world_size * config.grad_accum_steps
        )
        scale_factor = effective_batch_size / config.base_batch_size
        actual_lr = config.base_lr * scale_factor
        print("\n[Auto LR Scaling] Enabled")
        print(f"  Effective batch: {effective_batch_size}")
        print(f"  Scale: {scale_factor:.2f}x, LR: {actual_lr:.2e}")
    else:
        actual_lr = config.erdm_lr
        print(f"\n[Auto LR Scaling] Disabled, LR: {actual_lr:.2e}")

    model = ERDMDataSpaceCoupled(
        lr=actual_lr,
        weight_decay=config.erdm_wd,
        ema_decay=config.ema_decay,
        sigma_min=config.sigma_min,
        sigma_max=config.sigma_max,
        rho=config.rho,
        sigma_data=config.sigma_data,
        P_mean=config.P_mean,
        P_std=config.P_std,
        rolling_roll_steps=config.rolling_roll_steps,
        rolling_n_cln=config.rolling_n_cln,
        rolling_emb_dim=config.rolling_emb_dim,
        c_base=config.c_base,
        dropout=config.dropout,
        blocks_per_stage=config.blocks_per_stage,
        transolver_stages=config.transolver_stages,
        transolver_k=config.transolver_k,
        transolver_slice_dim=config.transolver_slice_dim,
    )

    trainer.fit(model, datamodule=data_module)
    print(f"\nComplete: {checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main(cfg)

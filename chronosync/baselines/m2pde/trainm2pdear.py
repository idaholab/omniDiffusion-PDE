# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

# %%
"""Train block-autoregressive M2PDE conditional diffusion models.

For a block size W, this script trains one of the following transition models:

    U_next ~ p(U_next | U_prev, V_next_prescribed, U_initial)
    V_next ~ p(V_next | V_prev, U_next_prescribed, V_initial)

Only the next target block is noised. The W output frames are denoised jointly
with bidirectional temporal attention. Autoregression occurs between blocks,
not between frames inside a block.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader, Dataset

from compositionalDiff.diffusion.ddpm_latent import DDPMConditional
from compositionalDiff.models.unetAttn_gated_bidirectionalSimple import (
    ResBlockFiLM,
    UNetDenoiser,
)
from compositionalDiff.utils.utils import EMA

@dataclass
class TrainConfig:
    data_path: str
    target_field: str = "U"
    out_dir: str = "./checkpoints_M2PDE_AR_U"
    block_frames: int = 16
    block_stride: Optional[int] = None  # None means nonoverlapping stride W.

    batch_size: int = 16
    num_workers: int = 0
    val_frac: float = 0.05
    seed: int = 123
    grad_accum_steps: int = 1

    # DDPM.
    max_epochs: int = 500
    diffusion_steps: int = 1000
    lr: float = 1e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.999
    min_snr: bool = True
    conditioning_noise: bool = False
    diff_emb_dim: int = 128

    # Simple causal U-Net architecture with bidirectional block attention.
    c_base: int = 128
    dropout: float = 0.05
    blocks_per_stage: Any = 4
    stage_mult: tuple = (1, 2, 4, 8)
    patch_size: int = 4
    dropout_low: Optional[float] = 0.10
    heads: int = 8
    dim_head: int = 64
    temporal_attn_stages: tuple = ("enc3", "mid", "dec3")
    temporal_max_tokens: int = 8388608
    transolver_stages: tuple = ()
    transolver_k: Any = 128
    transolver_slice_dim: int = 64
    gradient_checkpointing: bool = True

    # Automatic LR scaling.
    auto_scale_lr: bool = False
    base_batch_size: int = 32
    base_lr: float = 1e-4

    restart_ckpt: Optional[str] = None


cfg = TrainConfig(
    data_path="burger_dataset_uv_cond_train.pt",
    target_field="V",
    out_dir="./checkpoints_M2PDE_AR_Burger_V",
    block_frames=50,
    transolver_stages=(), # ("enc1","enc2","dec1","dec2"),
    transolver_k=128, # (32,16,32,16), # or pass a simple int for uniform k
    transolver_slice_dim=64,

    # patch_size=4,
    dropout_low=0.1,

    blocks_per_stage=(2, 2, 4, 6), # (4, 4, 4, 2) previous uniform
    stage_mult=(1, 2, 4, 8),
)


def _torch_load_mmap(path: str | Path) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {"map_location": "cpu"}
    try:
        return torch.load(path, mmap=True, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)


def _canonical_target_field(target_field: str) -> str:
    field = str(target_field).strip().upper()
    if field not in {"U", "V"}:
        raise ValueError(f"target_field must be 'U' or 'V', got {target_field!r}")
    return field


class M2PDEARTrajectoryStore:
    """Memory-mapped conditional trajectories shared by block datasets."""

    def __init__(self, data_path: str | Path, target_field: str):
        data = _torch_load_mmap(data_path)
        required = ("U", "V", "condU", "condV", "initU", "initV")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Conditional dataset is missing required keys: {missing}")

        self.target_field = _canonical_target_field(target_field)
        if self.target_field == "U":
            self.target = data["U"].to(torch.float32)
            self.prescribed = data["condU"].to(torch.float32)
            self.initial = data["initU"].to(torch.float32)
            self.prescribed_field = "V"
            self.prescribed_key = "condU"
        else:
            self.target = data["V"].to(torch.float32)
            self.prescribed = data["condV"].to(torch.float32)
            self.initial = data["initV"].to(torch.float32)
            self.prescribed_field = "U"
            self.prescribed_key = "condV"

        fields = (self.target, self.prescribed, self.initial)
        if any(x.ndim != 3 for x in fields):
            raise ValueError(
                "Expected target, prescribed, and initial fields to be [N,T,X]; "
                f"got {[tuple(x.shape) for x in fields]}"
            )
        if not all(x.shape == self.target.shape for x in fields[1:]):
            raise ValueError(
                "Target, prescribed, and initial field shapes disagree: "
                f"{[tuple(x.shape) for x in fields]}"
            )

        self.N, self.T, self.X = (int(v) for v in self.target.shape)


class M2PDEARBlockDataset(Dataset):
    """Return previous/next block pairs without crossing trajectories."""

    def __init__(
        self,
        store: M2PDEARTrajectoryStore,
        sample_indices: Sequence[int],
        *,
        block_frames: int,
        block_stride: Optional[int] = None,
    ):
        super().__init__()
        self.store = store
        self.block_frames = int(block_frames)
        self.block_stride = (
            self.block_frames if block_stride is None else int(block_stride)
        )
        if self.block_frames <= 0:
            raise ValueError(f"block_frames must be positive, got {self.block_frames}")
        if self.block_stride <= 0:
            raise ValueError(f"block_stride must be positive, got {self.block_stride}")
        if store.T < 2 * self.block_frames:
            raise ValueError(
                f"Trajectory T={store.T} must contain at least two W={self.block_frames} blocks"
            )

        indices = [int(i) for i in sample_indices]
        if not indices:
            raise ValueError("sample_indices must contain at least one trajectory")
        bad = [i for i in indices if not (0 <= i < store.N)]
        if bad:
            raise IndexError(f"Trajectory indices outside [0,{store.N}): {bad[:10]}")
        self.sample_indices = tuple(indices)

        starts = tuple(
            range(0, store.T - 2 * self.block_frames + 1, self.block_stride)
        )
        if not starts:
            raise ValueError("No complete previous/future block pairs are available")
        self.block_starts = starts
        self.blocks_per_trajectory = len(starts)

    def __len__(self) -> int:
        return len(self.sample_indices) * self.blocks_per_trajectory

    def _locate(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += len(self)
        if not (0 <= idx < len(self)):
            raise IndexError(idx)
        trajectory_slot, block_slot = divmod(idx, self.blocks_per_trajectory)
        return self.sample_indices[trajectory_slot], self.block_starts[block_slot]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample_idx, previous_start = self._locate(int(idx))
        W = self.block_frames
        future_start = previous_start + W
        future_end = future_start + W

        previous_target = self.store.target[
            sample_idx, previous_start:future_start
        ].to(torch.float32)
        prescribed_future = self.store.prescribed[
            sample_idx, future_start:future_end
        ].to(torch.float32)
        target_future = self.store.target[
            sample_idx, future_start:future_end
        ].to(torch.float32)

        # U_initial/V_initial is a global trajectory condition, not a window IC.
        initial_frame = self.store.initial[sample_idx, 0].to(torch.float32)
        initial_block = initial_frame.unsqueeze(0).expand(W, -1)

        cond = torch.stack(
            [previous_target, prescribed_future, initial_block],
            dim=0,
        )
        target = target_future.unsqueeze(0)
        return cond.contiguous(), target.contiguous()


def compute_dataset_channel_stats(
    dataset: Dataset,
    *,
    batch_size: int = 16,
    eps: float = 1e-6,
):
    """Compute per-channel block statistics without materializing all blocks."""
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

        cond_batch_sum = cond64.sum(dim=reduce_dims)
        cond_batch_sq_sum = cond64.square().sum(dim=reduce_dims)
        target_batch_sum = target64.sum(dim=reduce_dims)
        target_batch_sq_sum = target64.square().sum(dim=reduce_dims)

        if cond_sum is None:
            cond_sum = cond_batch_sum
            cond_sq_sum = cond_batch_sq_sum
            target_sum = target_batch_sum
            target_sq_sum = target_batch_sq_sum
        else:
            cond_sum += cond_batch_sum
            cond_sq_sum += cond_batch_sq_sum
            target_sum += target_batch_sum
            target_sq_sum += target_batch_sq_sum

        cond_count += cond.shape[0] * cond.shape[2] * cond.shape[3]
        target_count += target.shape[0] * target.shape[2] * target.shape[3]

    if cond_sum is None or target_sum is None:
        raise ValueError("Cannot compute statistics from an empty block dataset")

    mu_c = cond_sum / cond_count
    var_c = (cond_sq_sum / cond_count - mu_c.square()).clamp_min(0.0)
    mu_x = target_sum / target_count
    var_x = (target_sq_sum / target_count - mu_x.square()).clamp_min(0.0)

    values = (
        mu_c.view(1, -1, 1, 1),
        (var_c + eps).sqrt().view(1, -1, 1, 1),
        mu_x.view(1, -1, 1, 1),
        (var_x + eps).sqrt().view(1, -1, 1, 1),
    )
    return tuple(x.to(torch.float32) for x in values)


def normalize(x: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    return (x - mu) / sd


class M2PDEARDataModule(pl.LightningDataModule):
    def __init__(
        self,
        *,
        data_path: str,
        target_field: str,
        block_frames: int,
        block_stride: Optional[int],
        batch_size: int,
        num_workers: int = 0,
        val_frac: float = 0.05,
        seed: int = 123,
        pin_memory: bool = True,
    ):
        super().__init__()
        self.data_path = data_path
        self.target_field = _canonical_target_field(target_field)
        self.block_frames = int(block_frames)
        self.block_stride = block_stride
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory)

        self.store = None
        self.train_set = None
        self.val_set = None
        self.train_sample_indices = None
        self.val_sample_indices = None
        self.mu_c = self.sd_c = self.mu_x = self.sd_x = None

    def setup(self, stage=None):
        if self.train_set is not None:
            return

        self.store = M2PDEARTrajectoryStore(self.data_path, self.target_field)
        if self.store.N < 2:
            raise ValueError("M2PDE-AR training requires at least two trajectories")
        if not (0.0 < self.val_frac < 1.0):
            raise ValueError(f"val_frac must lie in (0,1), got {self.val_frac}")

        n_val = min(max(1, int(self.val_frac * self.store.N)), self.store.N - 1)
        permutation = torch.randperm(
            self.store.N,
            generator=torch.Generator().manual_seed(self.seed),
        ).tolist()
        self.val_sample_indices = tuple(permutation[:n_val])
        self.train_sample_indices = tuple(permutation[n_val:])

        dataset_kwargs = {
            "block_frames": self.block_frames,
            "block_stride": self.block_stride,
        }
        self.train_set = M2PDEARBlockDataset(
            self.store,
            self.train_sample_indices,
            **dataset_kwargs,
        )
        self.val_set = M2PDEARBlockDataset(
            self.store,
            self.val_sample_indices,
            **dataset_kwargs,
        )

        stats_batch_size = min(self.batch_size, 32)
        self.mu_c, self.sd_c, self.mu_x, self.sd_x = compute_dataset_channel_stats(
            self.train_set,
            batch_size=stats_batch_size,
        )

        relationship = f"{self.store.target_field}|{self.store.prescribed_field}"
        print(
            f"[M2PDEARDataModule] model={relationship}, trajectories="
            f"{len(self.train_sample_indices)}/{len(self.val_sample_indices)} train/val"
        )
        print(
            f"  W={self.block_frames}, stride={self.train_set.block_stride}, "
            f"blocks/trajectory={self.train_set.blocks_per_trajectory}"
        )
        print(f"  train/val block pairs={len(self.train_set)}/{len(self.val_set)}")
        print(f"  target mu/sd={self.mu_x.flatten().tolist()}/{self.sd_x.flatten().tolist()}")
        print(f"  cond mu={self.mu_c.flatten().tolist()}")
        print(f"  cond sd={self.sd_c.flatten().tolist()}")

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


def _build_time_embedding(t_idx: torch.Tensor, emb_dim: int = 128) -> torch.Tensor:
    half_dim = emb_dim // 2
    if half_dim < 2:
        raise ValueError(f"emb_dim must be at least 4, got {emb_dim}")
    scale = torch.log(torch.tensor(10000.0, device=t_idx.device)) / (half_dim - 1)
    frequencies = torch.exp(torch.arange(half_dim, device=t_idx.device) * -scale)
    emb = t_idx[:, None].float() * frequencies[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)


def diffusion_loss_m2pde_ar(
    unet: nn.Module,
    ddpm: DDPMConditional,
    x0: torch.Tensor,
    cond: torch.Tensor,
    *,
    emb_dim: int = 128,
    min_snr: bool = True,
    conditioning_noise: bool = False,
) -> torch.Tensor:
    """Apply the standard DDPM epsilon objective to one future block."""
    if x0.ndim != 4 or x0.shape[1] != 1:
        raise ValueError(f"x0 must be [B,1,W,X], got {tuple(x0.shape)}")
    if cond.ndim != 4 or cond.shape[1] != 3:
        raise ValueError(f"cond must be [B,3,W,X], got {tuple(cond.shape)}")
    if cond.shape[0] != x0.shape[0] or cond.shape[2:] != x0.shape[2:]:
        raise ValueError(
            f"Conditioning shape {tuple(cond.shape)} is incompatible with target "
            f"shape {tuple(x0.shape)}"
        )

    B = x0.shape[0]
    device = x0.device
    steps = int(ddpm.alphas_cumprod.shape[0])
    t_idx = torch.randint(0, steps, (B,), device=device)
    alpha_bar = ddpm.alphas_cumprod[t_idx]
    alpha = alpha_bar.sqrt().view(B, 1, 1, 1)
    sigma = (1.0 - alpha_bar).sqrt().view(B, 1, 1, 1)

    noise = torch.randn_like(x0)
    x_t = alpha * x0 + sigma * noise
    if conditioning_noise:
        cond_in = alpha * cond + sigma * torch.randn_like(cond)
    else:
        cond_in = cond

    model_input = torch.cat([x_t, cond_in], dim=1)
    diff_emb = _build_time_embedding(t_idx, emb_dim=emb_dim)
    noise_pred = unet(model_input, diff_emb, None)
    if noise_pred.shape != noise.shape:
        raise RuntimeError(
            f"Noise prediction shape {tuple(noise_pred.shape)} does not match "
            f"target noise {tuple(noise.shape)}"
        )

    error = (noise_pred - noise).square()
    if min_snr:
        snr = alpha_bar / (1.0 - alpha_bar + 1e-8)
        weight = torch.clamp(snr, max=5.0) / (snr + 1e-8)
        error = error * weight.view(B, 1, 1, 1)
    return error.mean()


def enable_gradient_checkpointing(model: nn.Module):
    """Checkpoint FiLM residual blocks to reduce activation memory."""
    from torch.utils.checkpoint import checkpoint as checkpoint_fn

    for module in model.modules():
        if not isinstance(module, ResBlockFiLM):
            continue
        original_forward = module.forward

        def make_checkpointed_forward(forward_fn):
            def checkpointed_forward(x, diff_emb, pde_emb=None):
                return checkpoint_fn(
                    forward_fn,
                    x,
                    diff_emb,
                    pde_emb,
                    use_reentrant=False,
                )

            return checkpointed_forward

        module.forward = make_checkpointed_forward(original_forward)


class M2PDEARModule(pl.LightningModule):
    def __init__(
        self,
        *,
        target_field: str,
        block_frames: int,
        block_stride: int,
        diffusion_steps: int = 1000,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        ema_decay: float = 0.999,
        min_snr: bool = True,
        conditioning_noise: bool = False,
        diff_emb_dim: int = 128,
        c_base: int = 128,
        dropout: float = 0.05,
        blocks_per_stage: Any = 4,
        stage_mult=(1, 2, 4, 8),
        patch_size: int = 4,
        dropout_low: Optional[float] = None,
        heads: int = 8,
        dim_head: int = 64,
        temporal_attn_stages=("enc3", "mid", "dec3"),
        temporal_max_tokens: int = 8388608,
        transolver_stages=(),
        transolver_k=128,
        transolver_slice_dim: int = 64,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.target_field = _canonical_target_field(target_field)
        self.prescribed_field = "V" if self.target_field == "U" else "U"
        self.block_frames = int(block_frames)
        self.block_stride = int(block_stride)
        self.diff_emb_dim = int(diff_emb_dim)

        bps_arg = (
            tuple(int(value) for value in blocks_per_stage)
            if isinstance(blocks_per_stage, (tuple, list))
            else int(blocks_per_stage)
        )
        stage_mult_arg = tuple(int(value) for value in stage_mult)

        self.unet = UNetDenoiser(
            c_in=4,
            c_out=1,
            c_base=c_base,
            dropout=dropout,
            attn_resolutions=(2, 4, 8, 16),
            heads=heads,
            dim_head=dim_head,
            blocks_per_stage=bps_arg,
            stage_mult=stage_mult_arg,
            patch_size=int(patch_size),
            dropout_low=(None if dropout_low is None else float(dropout_low)),
            use_temporal_attn=True,
            temporal_attn_stages=tuple(temporal_attn_stages),
            temporal_max_tokens=int(temporal_max_tokens),
            use_channel_attn=False,
            transolver_stages=tuple(transolver_stages),
            transolver_k=(
                tuple(int(k) for k in transolver_k)
                if isinstance(transolver_k, (tuple, list))
                else int(transolver_k)
            ),
            transolver_slice_dim=int(transolver_slice_dim),
        )
        if gradient_checkpointing:
            enable_gradient_checkpointing(self.unet)

        self.ddpm = DDPMConditional(
            self.unet,
            steps=int(diffusion_steps),
            device=torch.device("cpu"),
        )
        self.ema = None
        self._pending_ema_state = None
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.min_snr = bool(min_snr)
        self.conditioning_noise = bool(conditioning_noise)
        self.mu_c = self.sd_c = self.mu_x = self.sd_x = None

        trainable = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        print("\n[M2PDE-AR] Architecture Summary:")
        print(f"  Conditional model: {self.target_field}|{self.prescribed_field}")
        print(f"  Block transition: previous W={self.block_frames} -> next W={self.block_frames}")
        print("  Input: noisy next target + previous target + next prescribed + global IC")
        print("  Temporal attention: bidirectional within each generated block")
        print(
            f"  c_base={c_base}, blocks/stage={bps_arg}, "
            f"stage_mult={stage_mult_arg}, dropout={dropout}"
        )
        print(
            f"  Simple architecture: patch_size={patch_size}, "
            f"dropout_low={dropout_low}"
        )
        if transolver_stages:
            print(f"  Transolver K map={getattr(self.unet, 'transolver_k_map', {})}")
        else:
            print("  Transolver spatial attention: disabled")
        print(f"  Gradient checkpointing: {gradient_checkpointing}")
        print(f"  Trainable parameters: {trainable:,}\n")

    def on_fit_start(self):
        data_module = self.trainer.datamodule
        self.mu_c = data_module.mu_c.to(self.device)
        self.sd_c = data_module.sd_c.to(self.device)
        self.mu_x = data_module.mu_x.to(self.device)
        self.sd_x = data_module.sd_x.to(self.device)

        self.ddpm = self.ddpm.to(self.device)
        self.ddpm.set_normalization_stats(
            mu_c=self.mu_c,
            sd_c=self.sd_c,
            mu_o=self.mu_x,
            sd_o=self.sd_x,
        )
        self.ema = EMA(self.unet, decay=self.hparams.ema_decay)
        if self._pending_ema_state is not None:
            self.ema.shadow = [value.to(self.device) for value in self._pending_ema_state]
            self._pending_ema_state = None

    def _compute_loss(self, cond: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cond_norm = normalize(cond, self.mu_c, self.sd_c)
        target_norm = normalize(target, self.mu_x, self.sd_x)
        return diffusion_loss_m2pde_ar(
            self.unet,
            self.ddpm,
            target_norm,
            cond_norm,
            emb_dim=self.diff_emb_dim,
            min_snr=self.min_snr,
            conditioning_noise=self.conditioning_noise,
        )

    def _shared_step(self, batch, stage: str, batch_idx: int) -> torch.Tensor:
        cond, target = batch
        loss = self._compute_loss(cond, target)
        self.log(
            f"ddpm/{stage}_loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        if stage == "train" and batch_idx % 10 == 0 and self.trainer.is_global_zero:
            print(
                f"[M2PDE-AR-{self.target_field}] epoch={self.current_epoch} "
                f"batch={batch_idx} loss={loss.detach().item():.6g}",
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
                1.0 + torch.cos(torch.tensor(progress * 3.14159))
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
            print(
                f"\n[M2PDE-AR-{self.target_field}] Epoch {self.current_epoch} "
                f"| LR: {current_lr:.2e}\n"
            )

    def on_save_checkpoint(self, checkpoint):
        if self.ema is not None:
            checkpoint["ema_state_dict"] = [value.cpu() for value in self.ema.shadow]
        if self.mu_c is not None:
            checkpoint["mu_c"] = self.mu_c.cpu()
            checkpoint["sd_c"] = self.sd_c.cpu()
            checkpoint["mu_o"] = self.mu_x.cpu()
            checkpoint["sd_o"] = self.sd_x.cpu()

        relationship = f"{self.target_field}|{self.prescribed_field}"
        checkpoint["model_type"] = "m2pde_block_autoregressive"
        checkpoint["diffusion_type"] = "ddpm_dataspace_block_autoregressive"
        checkpoint["target_field"] = self.target_field
        checkpoint["prescribed_field"] = self.prescribed_field
        checkpoint["conditioning_relationship"] = relationship
        checkpoint["block_frames"] = self.block_frames
        checkpoint["block_stride"] = self.block_stride
        checkpoint["target_channel_names"] = (f"{self.target_field}_next",)
        checkpoint["conditioning_channel_names"] = (
            f"{self.target_field}_previous",
            f"{self.prescribed_field}_next_prescribed",
            f"{self.target_field}_initial",
        )
        checkpoint["initial_block_policy"] = "provided_exact_joint_at_inference"
        checkpoint["previous_prescribed_block_included"] = False
        checkpoint["temporal_attention"] = "bidirectional_within_block"
        checkpoint["architecture_family"] = (
            "unetAttn_gated_causal_simple_bidirectional"
        )

        transolver_k = self.hparams.transolver_k
        if isinstance(transolver_k, (tuple, list)):
            transolver_k = tuple(int(k) for k in transolver_k)
        else:
            transolver_k = int(transolver_k)
        blocks_per_stage = self.hparams.blocks_per_stage
        if isinstance(blocks_per_stage, (tuple, list)):
            blocks_per_stage = tuple(int(value) for value in blocks_per_stage)
        else:
            blocks_per_stage = int(blocks_per_stage)
        dropout_low = self.hparams.dropout_low

        checkpoint["unet_arch_hparams"] = {
            "c_in": 4,
            "c_out": 1,
            "c_base": int(self.hparams.c_base),
            "blocks_per_stage": blocks_per_stage,
            "stage_mult": tuple(int(value) for value in self.hparams.stage_mult),
            "patch_size": int(self.hparams.patch_size),
            "dropout_low": (
                None if dropout_low is None else float(dropout_low)
            ),
            "dropout": float(self.hparams.dropout),
            "heads": int(self.hparams.heads),
            "dim_head": int(self.hparams.dim_head),
            "temporal_attn_stages": tuple(self.hparams.temporal_attn_stages),
            "temporal_max_tokens": int(self.hparams.temporal_max_tokens),
            "transolver_stages": tuple(self.hparams.transolver_stages),
            "transolver_k": transolver_k,
            "transolver_k_map": dict(getattr(self.unet, "transolver_k_map", {})),
            "transolver_slice_dim": int(self.hparams.transolver_slice_dim),
            "causal_temporal_attention": False,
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
            self.ddpm.set_normalization_stats(
                mu_c=self.mu_c,
                sd_c=self.sd_c,
                mu_o=self.mu_x,
                sd_o=self.sd_x,
            )


def main(config: TrainConfig):
    pl.seed_everything(config.seed, workers=True)
    target_field = _canonical_target_field(config.target_field)
    prescribed_field = "V" if target_field == "U" else "U"
    resolved_stride = (
        int(config.block_frames)
        if config.block_stride is None
        else int(config.block_stride)
    )

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("M2PDE-AR CONDITIONAL BLOCK TRAINING")
    print(f"Conditional model: {target_field}|{prescribed_field}")
    print(f"Data: {config.data_path}")
    print(f"Block frames: {config.block_frames}, stride: {resolved_stride}")
    print("Previous prescribed block: excluded")
    print("Temporal attention: bidirectional within output block")
    print(f"Output: {out_dir}")
    print("=" * 80)

    data_module = M2PDEARDataModule(
        data_path=config.data_path,
        target_field=target_field,
        block_frames=config.block_frames,
        block_stride=config.block_stride,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_frac=config.val_frac,
        seed=config.seed,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(out_dir / "ddpm"),
        filename="m2pde-ar-{epoch:04d}-{ddpm/train_loss:.4f}",
        monitor="ddpm/train_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        every_n_epochs=10,
    )

    trainer = pl.Trainer(
        default_root_dir=str(out_dir / "ddpm"),
        max_epochs=config.max_epochs,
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
        actual_lr = config.lr
        print(f"\n[Auto LR Scaling] Disabled, LR: {actual_lr:.2e}")

    model = M2PDEARModule(
        target_field=target_field,
        block_frames=config.block_frames,
        block_stride=resolved_stride,
        diffusion_steps=config.diffusion_steps,
        lr=actual_lr,
        weight_decay=config.weight_decay,
        ema_decay=config.ema_decay,
        min_snr=config.min_snr,
        conditioning_noise=config.conditioning_noise,
        diff_emb_dim=config.diff_emb_dim,
        c_base=config.c_base,
        dropout=config.dropout,
        blocks_per_stage=config.blocks_per_stage,
        stage_mult=config.stage_mult,
        patch_size=config.patch_size,
        dropout_low=config.dropout_low,
        heads=config.heads,
        dim_head=config.dim_head,
        temporal_attn_stages=config.temporal_attn_stages,
        temporal_max_tokens=config.temporal_max_tokens,
        transolver_stages=config.transolver_stages,
        transolver_k=config.transolver_k,
        transolver_slice_dim=config.transolver_slice_dim,
        gradient_checkpointing=config.gradient_checkpointing,
    )

    trainer.fit(model, datamodule=data_module, ckpt_path=config.restart_ckpt)
    print(f"\nTraining complete: {checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main(cfg)

# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""Train GenCP-AR conditional flow models for the FHN and Burgers cases.

This supplementary trainer intentionally contains only the two 1D-space case
studies released with the paper:

    stage='fluid'     -> U | V
    stage='structure' -> V | U

Both conditional models are trained in the same [U,V] product space.  The
future endpoint has two channels, both channels start from independent Gaussian
references, and the loss is applied only to the target conditional component.
The previous W target frames are used only as autoregressive history.

The CNO backbone and common GenCP utilities are expected from the upstream
GenCP codebase.  The local FHN/Burgers dataset adapters may either live under
``data/`` in that repository or next to this file.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import shutil
import time
from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy

import torch
import tqdm
from accelerate import Accelerator, DistributedDataParallelKwargs

# Local supplementary dataset adapters.  The first import form matches the
# upstream GenCP repository layout; the fallback lets this file sit beside the
# two supplied dataset files.
try:
    from data.fhn_dataset import FHNDataset
    from data.burgers_dataset import BurgersDataset
except ImportError:
    from fhn_dataset import FHNDataset
    from burgers_dataset import BurgersDataset

from data.data_normalizer import IdentityNormalizer
from model.cnoFHNBurg import CNO3d, cno_attention_kwargs_from_args
from utils.utils import (
    add_args_from_config,
    find_model,
    mse_loss,
    parse_transport_args,
    rel_l2_loss,
    set_seed,
    setup_logging,
)


SUPPORTED_DATASETS = {"fhn_data", "burgers_data"}
SUPPORTED_STAGES = {"fluid", "structure"}


# -----------------------------------------------------------------------------
# Two-field GenCP helpers
# -----------------------------------------------------------------------------


def two_field_component(
    x_joint: torch.Tensor,
    stage: str,
    *,
    system_name: str = "two-field",
) -> torch.Tensor:
    """Select the learned U or V component from a common [U,V] state."""
    if x_joint.shape[-1] != 2:
        raise ValueError(
            f"{system_name} GenCP state must have [U,V] channels, "
            f"got {tuple(x_joint.shape)}."
        )

    if stage == "fluid":
        return x_joint[..., 0:1]
    if stage == "structure":
        return x_joint[..., 1:2]

    raise ValueError(
        f"Unsupported {system_name} stage {stage!r}; expected 'fluid' or 'structure'."
    )


def set_two_field_prescribed_path_component(
    x: torch.Tensor,
    z0: torch.Tensor,
    endpoint: torch.Tensor,
    t: torch.Tensor,
    stage: str,
    *,
    system_name: str = "two-field",
) -> torch.Tensor:
    """Place the complementary field on its exact Gaussian-to-data path.

    During conditional validation, only the selected target field is advanced
    by the learned vector field.  The complementary coordinate follows the
    deterministic linear CFM interpolation used during training.
    """
    alpha = t.reshape(-1, *([1] * (x.dim() - 1)))

    if stage == "fluid":
        # U | V: prescribe V_tau.
        x[..., 1:2] = (
            (1.0 - alpha) * z0[..., 1:2]
            + alpha * endpoint[..., 1:2]
        )
    elif stage == "structure":
        # V | U: prescribe U_tau.
        x[..., 0:1] = (
            (1.0 - alpha) * z0[..., 0:1]
            + alpha * endpoint[..., 0:1]
        )
    else:
        raise ValueError(
            f"Unsupported {system_name} stage {stage!r}; expected 'fluid' or 'structure'."
        )

    return x


# -----------------------------------------------------------------------------
# EMA helpers
# -----------------------------------------------------------------------------


@torch.no_grad()
def update_ema(ema_model, model, decay: float = 0.9999) -> None:
    """Update EMA parameters and synchronize model buffers."""
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1.0 - decay)

    model_buffers = dict(model.named_buffers())
    for name, buffer in ema_model.named_buffers():
        if name in model_buffers:
            buffer.copy_(model_buffers[name])


def requires_grad(model, flag: bool = True) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = flag


# -----------------------------------------------------------------------------
# Trainer
# -----------------------------------------------------------------------------


class Trainer:
    def __init__(self, args):
        self.args = args
        self._validate_scope()

        self.use_accelerator = bool(getattr(args, "use_accelerator", False))
        self.gradient_accumulation_steps = int(
            getattr(args, "gradient_accumulation_steps", 1)
        )

        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_steps must be >= 1, got "
                f"{self.gradient_accumulation_steps}."
            )
        if self.gradient_accumulation_steps > 1 and not self.use_accelerator:
            raise ValueError(
                "gradient_accumulation_steps > 1 requires use_accelerator=True."
            )

        if self.use_accelerator:
            self.setup_accelerator()
        else:
            self.setup_device()

        self.setup_paths()
        self.setup_logging()
        self.setup_datasets()
        self.setup_model()
        self.setup_training_components()
        self.setup_transport()

        self.train_steps = 0
        self.log_steps = 0
        self.start_time = time.time()
        self.best_epoch = 0
        self.best_val_loss = float("inf")
        self.best_val_rel_l2_loss = float("inf")
        self.current_epoch = 0

        if self.args.ckpt is not None:
            self.load_training_state()
        else:
            latest_checkpoint_path = os.path.join(
                self.exp_path, "latest_checkpoint.pth"
            )
            if os.path.exists(latest_checkpoint_path):
                self.args.ckpt = latest_checkpoint_path
                self.load_training_state()
                self.print_info(f"Auto-resuming from {latest_checkpoint_path}")

    # ------------------------------------------------------------------
    # Validation of the released experimental scope
    # ------------------------------------------------------------------

    def _validate_scope(self) -> None:
        dataset_name = getattr(self.args, "dataset_name", None)
        stage = getattr(self.args, "stage", None)
        model_name = str(getattr(self.args, "model_name", "CNO"))

        if dataset_name not in SUPPORTED_DATASETS:
            raise ValueError(
                "This supplementary GenCP-AR trainer supports only "
                f"{sorted(SUPPORTED_DATASETS)}, got {dataset_name!r}."
            )

        if stage not in SUPPORTED_STAGES:
            raise ValueError(
                "stage must be 'fluid' for U|V or 'structure' for V|U; "
                f"got {stage!r}."
            )

        if model_name.upper() != "CNO":
            raise ValueError(
                f"This supplementary trainer uses only model_name='CNO', got {model_name!r}."
            )

        if str(getattr(self.args, "normalizer", "identity")).lower() != "identity":
            raise ValueError(
                "FHN/Burgers GenCP composition requires normalizer='identity' so "
                "the U|V and V|U models share the same [U,V] coordinate system."
            )

        if not bool(getattr(self.args, "x0_is_use_noise", True)):
            raise ValueError(
                "GenCP-AR requires x0_is_use_noise=True: the flow source is an "
                "independent Gaussian reference, not the AR history."
            )

        if float(getattr(self.args, "sigma", 0.0)) != 0.0:
            raise ValueError(
                "The reported FHN/Burgers GenCP-AR experiments use the "
                "deterministic linear CFM path; set sigma=0.0."
            )

        if int(getattr(self.args, "input_step", -1)) != int(
            getattr(self.args, "output_step", -2)
        ):
            raise ValueError(
                "GenCP-AR uses previous-W -> next-W blocks, so input_step must "
                "equal output_step."
            )

        # These are the product-state/model dimensions used by the released
        # FHN/Burgers conditional models.
        if int(getattr(self.args, "in_dim", 2)) != 2:
            raise ValueError("FHN/Burgers GenCP-AR requires in_dim=2 for [U,V].")
        if int(getattr(self.args, "out_dim", 1)) != 1:
            raise ValueError(
                "FHN/Burgers conditional GenCP-AR requires out_dim=1 for the "
                "selected target velocity component."
            )

    # ------------------------------------------------------------------
    # Device / distributed setup
    # ------------------------------------------------------------------

    def setup_accelerator(self) -> None:
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

        self.accelerator = Accelerator(
            mixed_precision=getattr(self.args, "mixed_precision", "no"),
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            log_with=None,
            kwargs_handlers=[ddp_kwargs],
        )

        self.device = self.accelerator.device
        set_seed(self.args.seed)

    def setup_device(self) -> None:
        gpu = int(getattr(self.args, "gpu", 0))
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{gpu}")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        set_seed(self.args.seed)
        self.accelerator = None

    # ------------------------------------------------------------------
    # Experiment paths / logging
    # ------------------------------------------------------------------

    def setup_paths(self) -> None:
        folder_name = f"{self.args.stage}_{self.args.model_name}"

        if self.use_accelerator and self.accelerator.is_main_process:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.exp_path = os.path.join(
                self.args.results_path,
                self.args.dataset_name,
                folder_name,
                current_time,
            )
            os.makedirs(self.exp_path, exist_ok=True)
        elif not self.use_accelerator:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.exp_path = os.path.join(
                self.args.results_path,
                self.args.dataset_name,
                folder_name,
                current_time,
            )
            os.makedirs(self.exp_path, exist_ok=True)
        else:
            self.exp_path = None

        if self.use_accelerator:
            self.accelerator.wait_for_everyone()

            # Preserve the original trainer behavior: non-main ranks attach to
            # the most recently created experiment directory.
            if not self.accelerator.is_main_process:
                base_path = os.path.join(
                    self.args.results_path,
                    self.args.dataset_name,
                    folder_name,
                )
                if not os.path.isdir(base_path):
                    raise RuntimeError(
                        f"Main process did not create experiment directory {base_path}."
                    )
                dirs = sorted(
                    d
                    for d in os.listdir(base_path)
                    if os.path.isdir(os.path.join(base_path, d))
                )
                if not dirs:
                    raise RuntimeError(
                        f"No experiment directory found under {base_path}."
                    )
                self.exp_path = os.path.join(base_path, dirs[-1])

        if (
            (self.use_accelerator and self.accelerator.is_main_process)
            or not self.use_accelerator
        ):
            try:
                if (
                    hasattr(self.args, "config")
                    and self.args.config
                    and os.path.exists(self.args.config)
                ):
                    config_save_path = os.path.join(self.exp_path, "config.yaml")
                    shutil.copy2(self.args.config, config_save_path)

                args_save_path = os.path.join(
                    self.exp_path, "training_args.json"
                )
                with open(args_save_path, "w", encoding="utf-8") as handle:
                    json.dump(
                        vars(self.args),
                        handle,
                        indent=2,
                        ensure_ascii=False,
                        default=str,
                    )
            except Exception as exc:
                self.print_info(f"Failed to save configuration files: {exc}")

    def setup_logging(self) -> None:
        if self.use_accelerator:
            if self.accelerator.is_main_process:
                self.writer, self.logger = setup_logging(
                    self.exp_path, self.args.is_use_tb, rank=0
                )
                self.logger.info(f"args: {self.args}")
                self.logger.info("Starting training...")
            else:
                self.writer, self.logger = setup_logging(
                    self.exp_path,
                    self.args.is_use_tb,
                    rank=self.accelerator.process_index,
                )
        else:
            self.writer, self.logger = setup_logging(
                self.exp_path, self.args.is_use_tb
            )
            self.logger.info(f"args: {self.args}")
            self.logger.info("Starting training...")

        def log_info(message):
            if self.use_accelerator:
                if self.accelerator.is_main_process:
                    self.logger.info(message)
                else:
                    print(f"[Rank {self.accelerator.process_index}] {message}")
            else:
                self.logger.info(message)

        self.log_info = log_info

    def print_info(self, message) -> None:
        if self.use_accelerator:
            self.accelerator.print(message)
        else:
            print(message)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def setup_datasets(self) -> None:
        if self.args.dataset_name == "fhn_data":
            dataset_cls = FHNDataset
            system_name = "FHN"
        elif self.args.dataset_name == "burgers_data":
            dataset_cls = BurgersDataset
            system_name = "Burgers"
        else:  # guarded by _validate_scope
            raise ValueError(f"Unsupported dataset {self.args.dataset_name!r}.")

        split_frac = float(getattr(self.args, "split_frac", 0.8))

        common_kwargs = dict(
            dataset_path=self.args.dataset_path,
            input_size=self.args.input_step,
            output_size=self.args.output_step,
            stride=self.args.stride,
            stage=self.args.stage,
            split_frac=split_frac,
        )

        train_dataset = dataset_cls(mode="train", **common_kwargs)
        val_dataset = dataset_cls(mode="val", **common_kwargs)

        pin_memory = torch.cuda.is_available()
        self.train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.args.train_batch_size,
            shuffle=True,
            pin_memory=pin_memory,
            num_workers=self.args.num_workers,
            drop_last=True,
        )
        self.val_dataloader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.args.test_batch_size,
            shuffle=False,
            pin_memory=pin_memory,
            num_workers=self.args.num_workers,
            drop_last=False,
        )

        if len(train_dataset) == 0:
            raise RuntimeError(
                f"{system_name} training split produced no windows. Check W, stride, "
                "and trajectory length."
            )
        if len(val_dataset) == 0:
            raise RuntimeError(
                f"{system_name} validation split produced no windows. Check split_frac."
            )

        self.print_info(
            f"Loaded {system_name} data from {self.args.dataset_path}: "
            f"{len(train_dataset)} train windows, {len(val_dataset)} val windows"
        )

    # ------------------------------------------------------------------
    # Model / optimizer / transport
    # ------------------------------------------------------------------

    def setup_model(self) -> None:
        self.data_normalizer = IdentityNormalizer(device=self.device)
        self.print_info(
            f"Using identity normalization for {self.args.dataset_name} [U,V] state"
        )

        self.model = CNO3d(
            in_dim=self.args.in_dim,
            out_dim=self.args.out_dim,
            in_size=self.args.in_size,
            N_layers=self.args.depth,
            channel_multiplier=self.args.channel_multiplier,
            dataset_name=self.args.dataset_name,
            x0_is_use_noise=self.args.x0_is_use_noise,
            stage=self.args.stage,
            use_gradient_checkpointing=getattr(
                self.args, "use_gradient_checkpointing", False
            ),
            **cno_attention_kwargs_from_args(self.args),
        )

        if not self.use_accelerator:
            self.model = self.model.to(self.device)

        num_params = sum(parameter.numel() for parameter in self.model.parameters())
        self.print_info(f"Number of parameters: {num_params:,}")

    def setup_training_components(self) -> None:
        # Preserved from the supplied experimental trainer.  If the paper lists
        # AdamW instead, reconcile the manuscript with the optimizer actually
        # used to produce the submitted checkpoints rather than silently changing
        # this reproduction code.
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.args.lr,
            betas=(0.9, 0.999),
        )

        if self.args.scheduler == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.args.step_size,
                gamma=self.args.gamma,
            )
        elif self.args.scheduler == "cosine":
            eta_min = float(getattr(self.args, "eta_min", 0.0))
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.args.T_max,
                eta_min=eta_min,
            )
            self.print_info(
                f"Using CosineAnnealingLR: T_max={self.args.T_max}, eta_min={eta_min}"
            )
        else:
            raise ValueError(f"Unsupported scheduler {self.args.scheduler!r}.")

        if self.use_accelerator:
            (
                self.model,
                self.optimizer,
                self.train_dataloader,
                self.val_dataloader,
                self.scheduler,
            ) = self.accelerator.prepare(
                self.model,
                self.optimizer,
                self.train_dataloader,
                self.val_dataloader,
                self.scheduler,
            )

        if self.use_accelerator:
            base_model = self.accelerator.unwrap_model(self.model)
            self.ema = deepcopy(base_model).to(self.accelerator.device)
        else:
            self.ema = deepcopy(self.model).to(self.device)

        requires_grad(self.ema, False)

        if self.args.ckpt is not None:
            self._load_checkpoint_weights(self.args.ckpt)

        if bool(getattr(self.args, "is_resume", False)):
            if self.use_accelerator:
                self.accelerator.unwrap_model(self.model).load_checkpoint(
                    self.args.checkpoint_path
                )
            else:
                self.model.load_checkpoint(self.args.checkpoint_path)
            self.print_info(f"Checkpoint {self.args.checkpoint_path} loaded.")

        if self.args.ckpt is None and not bool(
            getattr(self.args, "is_resume", False)
        ):
            if self.use_accelerator:
                update_ema(
                    self.ema,
                    self.accelerator.unwrap_model(self.model),
                    decay=0.0,
                )
            else:
                update_ema(self.ema, self.model, decay=0.0)

        self.model.train()
        self.ema.eval()

    def setup_transport(self) -> None:
        from torchcfm import ConditionalFlowMatcher

        if float(self.args.sigma) != 0.0:
            raise ValueError(
                "Paper-consistent FHN/Burgers GenCP-AR uses sigma=0.0."
            )

        self.cfm = ConditionalFlowMatcher(
            sigma=self.args.sigma,
            dataset_name=self.args.dataset_name,
        )
        self.log_info("Using torchcfm ConditionalFlowMatcher")

    # ------------------------------------------------------------------
    # Checkpoint loading / saving
    # ------------------------------------------------------------------

    def _load_checkpoint_weights(self, ckpt_path: str) -> dict:
        state_dict = find_model(ckpt_path)

        model_state = state_dict.get("model_state_dict", state_dict.get("model"))
        if model_state is None:
            raise KeyError(
                f"Checkpoint {ckpt_path} does not contain model_state_dict/model."
            )

        if self.use_accelerator:
            self.accelerator.unwrap_model(self.model).load_state_dict(model_state)
        else:
            self.model.load_state_dict(model_state)

        if "ema" in state_dict:
            self.ema.load_state_dict(state_dict["ema"])
        if "opt" in state_dict:
            self.optimizer.load_state_dict(state_dict["opt"])
        if "scheduler" in state_dict:
            self.scheduler.load_state_dict(state_dict["scheduler"])

        return state_dict

    def load_training_state(self) -> None:
        ckpt_path = self.args.ckpt
        state_dict = self._load_checkpoint_weights(ckpt_path)

        training_state = state_dict.get("training_state", {})
        self.train_steps = int(training_state.get("train_steps", 0))
        self.log_steps = int(training_state.get("log_steps", 0))
        self.current_epoch = int(training_state.get("current_epoch", 0))
        self.best_epoch = int(training_state.get("best_epoch", 0))
        self.best_val_loss = float(
            training_state.get("best_val_loss", float("inf"))
        )
        self.best_val_rel_l2_loss = float(
            training_state.get("best_val_rel_l2_loss", float("inf"))
        )

        checkpoint_args = state_dict.get("args")
        if checkpoint_args is not None:
            if hasattr(checkpoint_args, "__dict__"):
                checkpoint_args = vars(checkpoint_args)
            if isinstance(checkpoint_args, dict):
                for key, value in checkpoint_args.items():
                    if not hasattr(self.args, key):
                        setattr(self.args, key, value)

        self.print_info(f"Resumed training state from {ckpt_path}")
        self.print_info(f"  optimizer updates: {self.train_steps}")
        self.print_info(f"  current epoch: {self.current_epoch}")
        self.print_info(f"  best validation rel-L2: {self.best_val_rel_l2_loss:.6f}")

    def _checkpoint_payload(self, epoch: int) -> dict:
        training_state = {
            "train_steps": self.train_steps,
            "log_steps": self.log_steps,
            "current_epoch": epoch,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "best_val_rel_l2_loss": self.best_val_rel_l2_loss,
            "start_time": self.start_time,
        }

        model_state = (
            self.accelerator.unwrap_model(self.model).state_dict()
            if self.use_accelerator
            else self.model.state_dict()
        )

        return {
            "model_state_dict": model_state,
            "ema": self.ema.state_dict(),
            "opt": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "training_state": training_state,
            "args": vars(self.args).copy(),
        }

    def save_checkpoint(self, epoch: int) -> None:
        is_main = (
            self.accelerator.is_main_process if self.use_accelerator else True
        )
        if is_main:
            checkpoint = self._checkpoint_payload(epoch)
            latest_path = os.path.join(self.exp_path, "latest_checkpoint.pth")
            numbered_path = os.path.join(self.exp_path, f"model_{epoch:02d}.pth")

            if self.use_accelerator:
                self.accelerator.save(checkpoint, latest_path)
                self.accelerator.save(checkpoint, numbered_path)
            else:
                torch.save(checkpoint, latest_path)
                torch.save(checkpoint, numbered_path)

            self.log_info(f"Saved checkpoint to {numbered_path}")

        if self.use_accelerator:
            self.accelerator.wait_for_everyone()

    def save_best_model(
        self,
        epoch: int,
        val_loss: float,
        val_rel_l2_loss: float,
    ) -> None:
        is_main = (
            self.accelerator.is_main_process if self.use_accelerator else True
        )
        if not is_main:
            return

        base_payload = self._checkpoint_payload(epoch)
        base_payload.update(
            {
                "val_loss": val_loss,
                "val_rel_l2_loss": val_rel_l2_loss,
                "epoch": epoch,
            }
        )

        best_main = dict(base_payload)
        best_ema = dict(base_payload)
        best_ema["model_state_dict"] = self.ema.state_dict()

        best_ema_path = os.path.join(self.exp_path, "best_ema_model.pth")
        best_main_path = os.path.join(self.exp_path, "best_main_model.pth")

        if self.use_accelerator:
            self.accelerator.save(best_ema, best_ema_path)
            self.accelerator.save(best_main, best_main_path)
        else:
            torch.save(best_ema, best_ema_path)
            torch.save(best_main, best_main_path)

        self.log_info(f"Saved best EMA model to {best_ema_path}")
        self.log_info(f"Saved best main model to {best_main_path}")
        self.log_info(
            f"Best validation MSE={val_loss:.6f}, rel-L2={val_rel_l2_loss:.6f}, "
            f"epoch/step={epoch}"
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_step(self, input, target, attrs):
        """Process one micro-batch of FHN/Burgers conditional flow matching."""
        history, endpoint = self.data_normalizer.preprocess(input, target)

        system_name = "FHN" if self.args.dataset_name == "fhn_data" else "Burgers"
        dataset_class = (
            "FHNDataset"
            if self.args.dataset_name == "fhn_data"
            else "BurgersDataset"
        )

        if history.shape[1] != endpoint.shape[1]:
            raise ValueError(
                f"{system_name} GenCP-AR requires input_step == output_step; "
                f"got history T={history.shape[1]}, endpoint T={endpoint.shape[1]}."
            )
        if history.shape[-1] != 1:
            raise ValueError(
                f"{dataset_class} must return one-channel previous-target history; "
                f"got {tuple(history.shape)}."
            )
        if endpoint.shape[-1] != 2:
            raise ValueError(
                f"{dataset_class} must return the future [U,V] endpoint; "
                f"got {tuple(endpoint.shape)}."
            )

        # Both product-space coordinates begin from independent Gaussian noise.
        z_joint = torch.randn_like(endpoint)
        t, xt_joint, ut_joint = self.cfm.sample_location_and_conditional_flow(
            z_joint,
            endpoint,
        )

        # The CNO sees the full interpolated [U_tau,V_tau] state and the
        # previous-target AR history.  Supervision is only on the selected
        # conditional velocity component.
        vt = self.model(xt_joint, t, history, attrs)
        ut = two_field_component(
            ut_joint,
            self.args.stage,
            system_name=system_name,
        )

        if vt.shape != ut.shape:
            raise ValueError(
                f"{system_name} model/velocity shape mismatch: "
                f"prediction {tuple(vt.shape)} vs target {tuple(ut.shape)}."
            )

        loss = mse_loss(vt, ut).mean()

        if self.use_accelerator:
            self.accelerator.backward(loss)
            did_update = bool(self.accelerator.sync_gradients)

            if did_update:
                grad_norm = self.accelerator.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )
            else:
                grad_norm = 0.0

            # Accelerate defers these operations on non-sync accumulation steps.
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=1.0
            )
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            did_update = True

        if did_update:
            if self.use_accelerator:
                update_ema(
                    self.ema,
                    self.accelerator.unwrap_model(self.model),
                    decay=0.995,
                )
            else:
                update_ema(self.ema, self.model, decay=0.995)

        return loss.item(), grad_norm, did_update

    def _train_microbatch(self, input, target, attrs):
        context = (
            self.accelerator.accumulate(self.model)
            if self.use_accelerator
            else nullcontext()
        )
        with context:
            return self.train_step(input, target, attrs)

    def _log_optimizer_update(self, loss_value: float) -> None:
        if self.train_steps % self.args.log_every != 0:
            return

        current_lr = self.optimizer.param_groups[0]["lr"]
        self.log_info(
            f"Step {self.train_steps}, loss={loss_value:.6f}, lr={current_lr:.6e}"
        )

        is_main = (
            self.accelerator.is_main_process if self.use_accelerator else True
        )
        if is_main and self.args.is_use_tb and self.writer is not None:
            self.writer.add_scalar("train/loss", loss_value, self.train_steps)
            self.writer.add_scalar(
                "train/learning_rate", current_lr, self.train_steps
            )

    # ------------------------------------------------------------------
    # Conditional endpoint sampling used for validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample(self, z, endpoint, model_kwargs, model=None):
        """Euler-integrate one conditional GenCP flow from tau=0 to tau=1."""
        if model is None:
            model = self.model

        system_name = "FHN" if self.args.dataset_name == "fhn_data" else "Burgers"

        if endpoint.shape[-1] != 2 or z.shape[-1] != 2:
            raise ValueError(
                f"{system_name} conditional sampler expects z and endpoint with "
                "two [U,V] channels."
            )

        history = model_kwargs.get("x0")
        if history is None or history.shape[-1] != 1:
            raise ValueError(
                f"{system_name} conditional sampler requires one-channel "
                "previous-target history in model_kwargs['x0']."
            )

        num_steps = int(getattr(self.args, "num_sampling_steps", 10))
        if num_steps < 1:
            raise ValueError("num_sampling_steps must be >= 1.")

        dt = 1.0 / float(num_steps)
        z0 = z.to(self.device).float().clone()
        endpoint = endpoint.to(self.device).float()
        history = history.to(self.device).float()
        x = z0.clone()

        for step in range(num_steps):
            t_scalar = step * dt
            tb = torch.full(
                (x.shape[0],),
                t_scalar,
                device=x.device,
                dtype=x.dtype,
            )

            # At each flow step the complementary field is placed exactly on
            # the conditional-data interpolation path used during training.
            x = set_two_field_prescribed_path_component(
                x,
                z0,
                endpoint,
                tb,
                self.args.stage,
                system_name=system_name,
            )

            vt = model(
                x,
                tb,
                history,
                model_kwargs.get("cond"),
            )

            if self.args.stage == "fluid":
                x[..., 0:1] = x[..., 0:1] + vt.float() * dt
            else:  # structure
                x[..., 1:2] = x[..., 1:2] + vt.float() * dt

        return two_field_component(
            x,
            self.args.stage,
            system_name=system_name,
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, epoch):
        """Validate by sampling the conditional endpoint and computing rel-L2."""
        val_model = self.model
        val_model.eval()

        with torch.no_grad():
            val_loss_sum = 0.0
            val_rel_l2_sum = 0.0
            val_sample_count = 0
            val_batch_count = 0
            max_validation_batches = int(
                getattr(self.args, "max_validation_batches", 0)
            )

            for batch_index, (input, target, _grid_x, _grid_y, attrs) in enumerate(
                self.val_dataloader
            ):
                history, endpoint = self.data_normalizer.preprocess(input, target)
                z_joint = torch.randn_like(endpoint)

                model_kwargs = dict(x0=history, cond=attrs)
                sample_component = self.sample(
                    z_joint,
                    endpoint,
                    model_kwargs,
                    model=val_model,
                )

                system_name = (
                    "FHN" if self.args.dataset_name == "fhn_data" else "Burgers"
                )
                target_component = two_field_component(
                    endpoint,
                    self.args.stage,
                    system_name=system_name,
                )

                val_loss = mse_loss(sample_component, target_component)
                val_rel_l2 = rel_l2_loss(sample_component, target_component)

                batch_size = input.shape[0]
                val_loss_sum += val_loss.mean().item() * batch_size
                val_rel_l2_sum += val_rel_l2.mean().item() * batch_size
                val_sample_count += batch_size
                val_batch_count += 1

                if (
                    max_validation_batches > 0
                    and batch_index + 1 >= max_validation_batches
                ):
                    break

            if val_sample_count == 0:
                raise RuntimeError(
                    "Validation loader produced no samples. Check split_frac and "
                    "test_batch_size."
                )

            val_loss = val_loss_sum / val_sample_count
            val_rel_l2 = val_rel_l2_sum / val_sample_count

            is_best = val_rel_l2 < self.best_val_rel_l2_loss
            if is_best:
                self.best_epoch = epoch
                self.best_val_loss = val_loss
                self.best_val_rel_l2_loss = val_rel_l2
                self.save_best_model(epoch, val_loss, val_rel_l2)

            self.log_info(
                f"Epoch/step {epoch}: val MSE={val_loss:.6f}, "
                f"val rel-L2={val_rel_l2:.6f}; "
                f"{val_sample_count} samples/{val_batch_count} batches"
            )

            is_main = (
                self.accelerator.is_main_process if self.use_accelerator else True
            )
            if is_main and self.args.is_use_tb and self.writer is not None:
                self.writer.add_scalar("val_loss", val_loss, epoch)
                self.writer.add_scalar("val_rel_l2_loss", val_rel_l2, epoch)
                self.writer.add_scalar(
                    "learning_rate",
                    self.optimizer.param_groups[0]["lr"],
                    epoch,
                )

            val_model.train()
            return val_loss, val_rel_l2

    # ------------------------------------------------------------------
    # Training loops
    # ------------------------------------------------------------------

    def train_by_epochs(self) -> None:
        self.print_info(f"Start training on {self.device}")
        start_epoch = self.current_epoch + 1

        pbar = tqdm.tqdm(
            range(start_epoch, self.args.epochs + 1),
            disable=(
                self.use_accelerator
                and not self.accelerator.is_local_main_process
            ),
        )

        for epoch in pbar:
            self.current_epoch = epoch
            self.model.train()
            total_loss = 0.0
            num_microbatches = 0
            pending_loss = 0.0
            pending_microbatches = 0

            for input, target, _grid_x, _grid_y, attrs in self.train_dataloader:
                loss, grad_norm, did_update = self._train_microbatch(
                    input,
                    target,
                    attrs,
                )
                total_loss += loss
                num_microbatches += 1
                pending_loss += loss
                pending_microbatches += 1

                if did_update:
                    self.train_steps += 1
                    self.log_steps += 1
                    update_loss = pending_loss / max(1, pending_microbatches)
                    pending_loss = 0.0
                    pending_microbatches = 0
                    self._log_optimizer_update(update_loss)

                    if (
                        self.train_steps % self.args.ckpt_every == 0
                        and self.train_steps > 0
                    ):
                        self.save_checkpoint(epoch)

                grad_norm_value = (
                    grad_norm.item()
                    if torch.is_tensor(grad_norm)
                    else float(grad_norm)
                )
                pbar.set_postfix(
                    loss=f"{loss:.5f}",
                    grad_norm=f"{grad_norm_value:.3f}",
                )

            average_loss = total_loss / max(1, num_microbatches)
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]

            self.log_info(
                f"Epoch {epoch}: train loss={average_loss:.6f}, "
                f"optimizer updates={self.train_steps}, lr={current_lr:.6e}"
            )

            is_main = (
                self.accelerator.is_main_process if self.use_accelerator else True
            )
            if is_main and self.args.is_use_tb and self.writer is not None:
                self.writer.add_scalar("train_loss", average_loss, epoch)
                self.writer.add_scalar("learning_rate", current_lr, epoch)

            if epoch % self.args.test_interval == 0 and is_main:
                self.validate(epoch)

        self.finish_training()

    def train_by_iterations(self, total_iterations: int) -> None:
        """Train for exactly ``total_iterations`` optimizer updates."""
        self.print_info(
            f"Start training on {self.device} for {total_iterations} optimizer updates "
            f"(micro-batch={self.args.train_batch_size}, "
            f"grad_accum={self.gradient_accumulation_steps})"
        )

        remaining_updates = total_iterations - self.train_steps
        if remaining_updates <= 0:
            self.print_info(
                f"Current optimizer updates ({self.train_steps}) already meet target "
                f"({total_iterations})."
            )
            return

        pbar = tqdm.tqdm(
            total=remaining_updates,
            disable=(
                self.use_accelerator
                and not self.accelerator.is_local_main_process
            ),
        )

        data_iter = iter(self.train_dataloader)
        pending_loss = 0.0
        pending_microbatches = 0

        while self.train_steps < total_iterations:
            self.model.train()

            try:
                input, target, _grid_x, _grid_y, attrs = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_dataloader)
                input, target, _grid_x, _grid_y, attrs = next(data_iter)

            loss, grad_norm, did_update = self._train_microbatch(
                input,
                target,
                attrs,
            )
            pending_loss += loss
            pending_microbatches += 1

            if not did_update:
                continue

            self.train_steps += 1
            self.log_steps += 1
            update_loss = pending_loss / max(1, pending_microbatches)
            pending_loss = 0.0
            pending_microbatches = 0

            self.scheduler.step()
            self._log_optimizer_update(update_loss)

            grad_norm_value = (
                grad_norm.item()
                if torch.is_tensor(grad_norm)
                else float(grad_norm)
            )
            pbar.update(1)
            pbar.set_postfix(
                loss=f"{update_loss:.5f}",
                grad_norm=f"{grad_norm_value:.3f}",
            )

            if (
                self.train_steps % self.args.ckpt_every == 0
                and self.train_steps > 0
            ):
                self.save_checkpoint(self.train_steps)

            if (
                self.train_steps % self.args.test_interval == 0
                and self.train_steps > 0
            ):
                self.validate(self.train_steps)
                self.model.train()

        pbar.close()
        self.finish_training()

    def finish_training(self) -> None:
        elapsed = time.time() - self.start_time
        self.log_info(
            f"Training complete: best epoch/step={self.best_epoch}, "
            f"best val MSE={self.best_val_loss:.6f}, "
            f"best val rel-L2={self.best_val_rel_l2_loss:.6f}, "
            f"elapsed={elapsed:.1f}s"
        )
        self.log_info(f"Results saved at {self.exp_path}")

        is_main = (
            self.accelerator.is_main_process if self.use_accelerator else True
        )
        if is_main:
            best_ema_path = os.path.join(self.exp_path, "best_ema_model.pth")
            best_main_path = os.path.join(self.exp_path, "best_main_model.pth")

            if not os.path.exists(best_ema_path) or not os.path.exists(best_main_path):
                self.log_info("No best checkpoint exists; saving final state as best.")
                self.save_best_model(
                    self.current_epoch,
                    self.best_val_loss,
                    self.best_val_rel_l2_loss,
                )

            if self.args.is_use_tb and self.writer is not None:
                self.writer.close()

            for handler in self.logger.handlers:
                handler.flush()
                if isinstance(handler, logging.FileHandler):
                    handler.close()


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------


def main(args) -> None:
    if bool(getattr(args, "resume", False)):
        if not args.resume_path:
            raise ValueError("Must specify --resume-path when using --resume.")
        if not os.path.exists(args.resume_path):
            raise ValueError(f"Resume path does not exist: {args.resume_path}")

        latest_checkpoint = os.path.join(
            args.resume_path,
            "latest_checkpoint.pth",
        )

        if os.path.exists(latest_checkpoint):
            args.ckpt = latest_checkpoint
            args.results_path = os.path.dirname(args.resume_path)
        else:
            checkpoint_files = [
                filename
                for filename in os.listdir(args.resume_path)
                if filename.startswith("model_") and filename.endswith(".pth")
            ]
            if not checkpoint_files:
                raise ValueError(
                    f"No checkpoint files found in {args.resume_path}."
                )

            checkpoint_files.sort(
                key=lambda name: int(name.split("_")[1].split(".")[0])
            )
            args.ckpt = os.path.join(
                args.resume_path,
                checkpoint_files[-1],
            )
            args.results_path = os.path.dirname(args.resume_path)

        print(f"Resuming from {args.ckpt}")

    trainer = Trainer(args)

    if getattr(args, "train_mode", "epoch") == "iteration":
        trainer.train_by_iterations(int(getattr(args, "total_iterations", 10000)))
    else:
        trainer.train_by_epochs()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GenCP-AR training for FHN and Burgers conditional models"
    )

    parser.add_argument("--config", type=str, default="configs/fhn/u_cno.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--results-dir", type=str, default="results")

    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--sample-every", type=int, default=10000)
    parser.add_argument("--cfg-scale", type=float, default=0.0)
    parser.add_argument("--ckpt", type=str, default=None)

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from a previous experiment directory.",
    )
    parser.add_argument(
        "--resume-path",
        type=str,
        default=None,
        help="Experiment directory containing latest_checkpoint.pth.",
    )

    parser.add_argument(
        "--train-mode",
        type=str,
        default="epoch",
        choices=["epoch", "iteration"],
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["step", "cosine"],
    )
    parser.add_argument(
        "--num-sampling-steps",
        type=int,
        default=10,
        help="Euler flow steps used for validation sampling.",
    )
    parser.add_argument(
        "--max-validation-batches",
        type=int,
        default=0,
        help="Maximum validation batches; 0 evaluates the full validation split.",
    )

    parser.add_argument(
        "--use-accelerator",
        action="store_true",
        help="Use Hugging Face Accelerate for distributed/mixed-precision training.",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        default="no",
        choices=["no", "fp16", "bf16"],
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=2,
    )

    # Retain the upstream GenCP transport/config argument definitions (sigma,
    # dataset/model settings, paths, etc.).
    parse_transport_args(parser)
    args = add_args_from_config(parser)

    main(args)

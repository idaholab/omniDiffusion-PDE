# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""Notebook-friendly joint GenCP-AR inference for 1D-space FHN and Burgers.

This module composes two separately trained conditional CNO vector fields:

    U | V  (stage='fluid')
    V | U  (stage='structure')

The two models act on one shared evolving [U,V] product-space state.  For each
new physical-time block, the previous W-frame target block is AR history only;
the next W-frame product-space state starts from fresh independent Gaussian
noise.  Lie-Trotter (U -> V), Jacobi, and Strang splitting are supported.

Joint U,V trajectories are used only for the initial true W-frame seed and for
evaluation.  They are not supplied as future conditioning to either learned
vector field.

Designed for interactive Jupyter use: construct ``CoupledRolloutSession`` once,
then rerun different sample sets, flow-step counts, or splitting schemes without
reloading the checkpoints.
"""

from __future__ import annotations

from pathlib import Path
from contextlib import nullcontext
import os
from time import time
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple

import torch
import yaml

# from model.cno import CNO3d, cno_attention_kwargs_from_args
from model.cnoFHNBurg import CNO3d, cno_attention_kwargs_from_args
from utils.utils import select_checkpoint_state_dict


SUPPORTED_DATASETS = {"fhn_data", "burgers_data"}


def _resolve_device(device: Optional[str], gpu: int = 0) -> str:
    if device is not None:
        return str(device)
    if torch.cuda.is_available():
        return f"cuda:{gpu}"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _autocast_context(args: SimpleNamespace, device: str):
    if not str(device).startswith("cuda"):
        return nullcontext()
    precision = str(getattr(args, "mixed_precision", "no")).lower()
    if precision in {"bf16", "bf16-mixed", "bfloat16"}:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision in {"fp16", "16", "16-mixed", "float16"}:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _read_training_config(path: str) -> SimpleNamespace:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config does not exist: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("normalizer", "identity")
    cfg.setdefault("checkpoint_weights", "auto")
    cfg.setdefault("num_sampling_steps", 10)
    cfg.setdefault("x0_is_use_noise", True)
    cfg.setdefault("sigma", 0.0)
    return SimpleNamespace(**cfg)


def _stage_slice(stage: str) -> Tuple[slice, str]:
    if stage == "fluid":
        return slice(0, 1), "U"
    if stage == "structure":
        return slice(1, 2), "V"
    raise ValueError(f"Expected stage='fluid' or 'structure', got {stage!r}")


def _history_for_stage(history_joint: torch.Tensor, stage: str) -> torch.Tensor:
    sl, _ = _stage_slice(stage)
    return history_joint[..., sl]


def _validate_model_config(args: SimpleNamespace) -> None:
    if args.dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"This module supports only {sorted(SUPPORTED_DATASETS)}, got {args.dataset_name!r}"
        )
    if args.stage not in {"fluid", "structure"}:
        raise ValueError(f"Expected fluid/structure stage, got {args.stage!r}")
    if str(args.model_name).upper() != "CNO":
        raise ValueError(f"Expected model_name='CNO', got {args.model_name!r}")
    if str(getattr(args, "normalizer", "identity")).lower() != "identity":
        raise ValueError("Joint GenCP composition requires shared identity normalization")
    if not bool(getattr(args, "x0_is_use_noise", True)):
        raise ValueError("Repaired GenCP requires x0_is_use_noise=True")
    if float(getattr(args, "sigma", 0.0)) != 0.0:
        raise ValueError("Paper-consistent linear CFM requires sigma=0.0")
    if int(args.in_dim) != 2 or int(args.out_dim) != 1:
        raise ValueError(
            f"FHN/Burgers conditionals require in_dim=2,out_dim=1; got {args.in_dim},{args.out_dim}"
        )
    if int(args.input_step) != int(args.output_step):
        raise ValueError(
            f"Each block model requires input_step == output_step; got {args.input_step},{args.output_step}"
        )


def _validate_pair(args_a: SimpleNamespace, args_b: SimpleNamespace) -> Tuple[str, int]:
    _validate_model_config(args_a)
    _validate_model_config(args_b)
    if args_a.dataset_name != args_b.dataset_name:
        raise ValueError("The two conditional checkpoints must belong to the same dataset")
    stages = {args_a.stage, args_b.stage}
    if stages != {"fluid", "structure"}:
        raise ValueError(f"Model pair must contain fluid and structure, got {stages}")
    W_a = int(args_a.input_step)
    W_b = int(args_b.input_step)
    if W_a != W_b:
        raise ValueError(f"Both conditional models must use the same W; got {W_a} and {W_b}")
    return args_a.dataset_name, W_a


def load_gencp_cno(
    args: SimpleNamespace,
    checkpoint_path: str,
    device: str,
    *,
    checkpoint_weights: Optional[str] = None,
) -> CNO3d:
    _validate_model_config(args)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    model = CNO3d(
        in_dim=int(args.in_dim),
        out_dim=int(args.out_dim),
        in_size=int(args.in_size),
        N_layers=int(args.depth),
        channel_multiplier=int(getattr(args, "channel_multiplier", 32)),
        dataset_name=args.dataset_name,
        x0_is_use_noise=True,
        stage=args.stage,
        use_gradient_checkpointing=False,
        **cno_attention_kwargs_from_args(args),
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    requested = checkpoint_weights or getattr(args, "checkpoint_weights", "auto")
    state_dict, selected_weights = select_checkpoint_state_dict(
        checkpoint, checkpoint_path, requested
    )
    print(f"[{args.stage}] loading {selected_weights} weights from {checkpoint_path}")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def _order_pair(args_a, model_a, args_b, model_b):
    by_stage = {
        args_a.stage: (args_a, model_a),
        args_b.stage: (args_b, model_b),
    }
    return by_stage["fluid"], by_stage["structure"]


@torch.inference_mode()
def sample_joint_block_gencp(
    history_joint: torch.Tensor,
    args_u: SimpleNamespace,
    model_u: CNO3d,
    args_v: SimpleNamespace,
    model_v: CNO3d,
    *,
    num_flow_steps: int = 10,
    splitting: str = "lie",
    z_joint: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Generate one next-W [U,V] block from previous-W joint history."""
    if history_joint.ndim != 5 or history_joint.shape[-1] != 2:
        raise ValueError(f"history_joint must be [B,W,X,1,2], got {tuple(history_joint.shape)}")
    if num_flow_steps < 1:
        raise ValueError("num_flow_steps must be >= 1")

    device = str(next(model_u.parameters()).device)
    if str(next(model_v.parameters()).device) != device:
        raise ValueError("Both conditional models must be on the same device")

    history_joint = history_joint.to(device).float()
    history_u = _history_for_stage(history_joint, "fluid")
    history_v = _history_for_stage(history_joint, "structure")

    if z_joint is None:
        x = torch.randn_like(history_joint)
    else:
        x = z_joint.to(device).float().clone()
        if x.shape != history_joint.shape:
            raise ValueError(f"z_joint shape {tuple(x.shape)} != history {tuple(history_joint.shape)}")

    dt = 1.0 / float(num_flow_steps)
    splitting = str(splitting).lower().replace("-", "_")

    def velocity(model, args, state, tb, history):
        with _autocast_context(args, device):
            return model(state, tb, history, {})

    for step in range(num_flow_steps):
        tb = torch.full(
            (x.shape[0],), step * dt, device=x.device, dtype=x.dtype
        )

        if splitting in {"lie", "lie_trotter", "gauss_seidel"}:
            # Lie-Trotter order: U|V -> V|U.
            v_u = velocity(model_u, args_u, x, tb, history_u)
            x[..., 0:1] = x[..., 0:1] + v_u.float() * dt

            v_v = velocity(model_v, args_v, x, tb, history_v)
            x[..., 1:2] = x[..., 1:2] + v_v.float() * dt

        elif splitting == "jacobi":
            v_u = velocity(model_u, args_u, x, tb, history_u)
            v_v = velocity(model_v, args_v, x, tb, history_v)
            x_next = x.clone()
            x_next[..., 0:1] = x[..., 0:1] + v_u.float() * dt
            x_next[..., 1:2] = x[..., 1:2] + v_v.float() * dt
            x = x_next

        elif splitting == "strang":
            v_u = velocity(model_u, args_u, x, tb, history_u)
            x[..., 0:1] = x[..., 0:1] + 0.5 * v_u.float() * dt

            v_v = velocity(model_v, args_v, x, tb, history_v)
            x[..., 1:2] = x[..., 1:2] + v_v.float() * dt

            v_u_2 = velocity(model_u, args_u, x, tb, history_u)
            x[..., 0:1] = x[..., 0:1] + 0.5 * v_u_2.float() * dt

        else:
            raise ValueError("splitting must be lie, jacobi, or strang")

    return x


def _load_joint_pt_header(path: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    try:
        data = torch.load(path, mmap=True, map_location="cpu")
    except TypeError:
        data = torch.load(path, map_location="cpu")
    if "U" not in data or "V" not in data:
        raise KeyError(f"{path} must contain U and V")
    if data["U"].shape != data["V"].shape or data["U"].ndim != 3:
        raise ValueError(f"Expected U,V [N,T,X], got {data['U'].shape}, {data['V'].shape}")
    return data


def load_joint_samples(path: str, sample_indices: Sequence[int]) -> torch.Tensor:
    """Load selected joint trajectories as [B,T,X,1,2]."""
    data = _load_joint_pt_header(path)
    ids = torch.as_tensor(list(sample_indices), dtype=torch.long)
    if ids.numel() == 0:
        raise ValueError("sample_indices cannot be empty")
    if ids.min().item() < 0 or ids.max().item() >= data["U"].shape[0]:
        raise IndexError(
            f"sample_indices outside [0,{data['U'].shape[0]}): {ids.tolist()}"
        )
    U = data["U"][ids].float()
    V = data["V"][ids].float()
    return torch.stack([U, V], dim=-1).unsqueeze(-2).contiguous()


def _per_sample_rel_l2(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    p = pred.reshape(pred.shape[0], -1)
    y = truth.reshape(truth.shape[0], -1)
    return torch.linalg.vector_norm(p - y, dim=1) / torch.linalg.vector_norm(
        y, dim=1
    ).clamp_min(1e-12)


@torch.inference_mode()
def rollout_joint_gencp(
    truth_joint: torch.Tensor,
    args_u: SimpleNamespace,
    model_u: CNO3d,
    args_v: SimpleNamespace,
    model_v: CNO3d,
    *,
    total_frames: Optional[int] = None,
    num_flow_steps: int = 10,
    splitting: str = "lie",
    commit_stride: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Roll out from exactly W true seed frames, then predict autoregressively."""
    _, W = _validate_pair(args_u, args_v)
    if truth_joint.ndim != 5 or truth_joint.shape[-1] != 2:
        raise ValueError(f"truth_joint must be [B,T,X,1,2], got {tuple(truth_joint.shape)}")

    available = int(truth_joint.shape[1])
    total_frames = available if total_frames is None else min(int(total_frames), available)
    if total_frames <= W:
        raise ValueError(f"total_frames={total_frames} must exceed seed W={W}")

    stride = W if commit_stride is None else int(commit_stride)
    if not (1 <= stride <= W):
        raise ValueError(f"commit_stride must be in [1,{W}], got {stride}")

    device = str(next(model_u.parameters()).device)
    truth = truth_joint[:, :total_frames].to(device).float()
    history = truth[:, :W].clone()
    committed = []
    n_pred = total_frames - W
    generated = 0

    while generated < n_pred:
        next_block = sample_joint_block_gencp(
            history,
            args_u,
            model_u,
            args_v,
            model_v,
            num_flow_steps=num_flow_steps,
            splitting=splitting,
        ).detach()

        take = min(stride, n_pred - generated)
        new_frames = next_block[:, :take]
        committed.append(new_frames.cpu())
        history = torch.cat([history, new_frames], dim=1)[:, -W:].contiguous()
        generated += take

    prediction = torch.cat(committed, dim=1)[:, :n_pred]
    seed = truth[:, :W].cpu()
    target = truth[:, W:W + n_pred].cpu()
    trajectory = torch.cat([seed, prediction], dim=1)
    target_trajectory = truth[:, :W + n_pred].cpu()

    return {
        "seed": seed,
        "prediction": prediction,
        "target": target,
        "trajectory": trajectory,
        "target_trajectory": target_trajectory,
        # convenient channel-first aliases [B,2,T,X,1]
        "x_samples": trajectory.permute(0, 4, 1, 2, 3).contiguous(),
        "target_true_raw": target_trajectory.permute(0, 4, 1, 2, 3).contiguous(),
    }


def _metrics_from_prediction(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
    out = {}
    for name, sl in (("u", slice(0, 1)), ("v", slice(1, 2))):
        p = prediction[..., sl]
        y = target[..., sl]
        out[f"rel_l2_{name}"] = _per_sample_rel_l2(p, y).mean()
        out[f"mae_{name}"] = (p - y).abs().mean()
        out[f"final_rel_l2_{name}"] = _per_sample_rel_l2(
            p[:, -1:], y[:, -1:]
        ).mean()
    return out


class CoupledRolloutSession:
    """Stateful Jupyter session: load both conditional CNOs once, rerun rollouts."""

    def __init__(
        self,
        u_config_path: str,
        u_checkpoint_path: str,
        v_config_path: str,
        v_checkpoint_path: str,
        joint_dataset_path: str,
        *,
        u_checkpoint_weights: Optional[str] = None,
        v_checkpoint_weights: Optional[str] = None,
        device: Optional[str] = None,
        seed: int = 0,
    ):
        self.u_config_path = os.path.abspath(u_config_path)
        self.v_config_path = os.path.abspath(v_config_path)
        self.u_checkpoint_path = os.path.abspath(u_checkpoint_path)
        self.v_checkpoint_path = os.path.abspath(v_checkpoint_path)
        self.joint_dataset_path = os.path.abspath(joint_dataset_path)
        self.seed = int(seed)

        args_a = _read_training_config(self.u_config_path)
        args_b = _read_training_config(self.v_config_path)
        self.dataset_name, self.W = _validate_pair(args_a, args_b)

        self.device = _resolve_device(device, int(getattr(args_a, "gpu", 0)))
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        model_a = load_gencp_cno(
            args_a,
            self.u_checkpoint_path,
            self.device,
            checkpoint_weights=u_checkpoint_weights,
        )
        model_b = load_gencp_cno(
            args_b,
            self.v_checkpoint_path,
            self.device,
            checkpoint_weights=v_checkpoint_weights,
        )
        (self.args_u, self.model_u), (self.args_v, self.model_v) = _order_pair(
            args_a, model_a, args_b, model_b
        )

        header = _load_joint_pt_header(self.joint_dataset_path)
        self.n_trajectories = int(header["U"].shape[0])
        self.total_available_frames = int(header["U"].shape[1])
        self.X = int(header["U"].shape[2])
        del header

        print(
            f"Ready: dataset={self.dataset_name}, W={self.W}, joint_N={self.n_trajectories}, "
            f"T={self.total_available_frames}, X={self.X}, device={self.device}"
        )

    def truth(self, sample_indices: Sequence[int]) -> torch.Tensor:
        """Load selected coupled reference trajectories on CPU."""
        return load_joint_samples(self.joint_dataset_path, sample_indices)

    @torch.inference_mode()
    def run(
        self,
        *,
        sample_indices: Optional[Sequence[int]] = None,
        total_frames: Optional[int] = None,
        num_sampling_steps: int = 10,
        splitting: str = "lie",
        commit_stride: Optional[int] = None,
        trajectory_batch_size: Optional[int] = None,
        save_path: Optional[str] = None,
    ) -> Dict:
        """Run a coupled rollout, optionally batching trajectories for GPU memory."""
        if sample_indices is None:
            ids = list(range(self.n_trajectories))
        else:
            ids = [int(i) for i in sample_indices]
        if not ids:
            raise ValueError("No trajectories selected")

        batch_size = len(ids) if trajectory_batch_size is None else int(trajectory_batch_size)
        if batch_size < 1:
            raise ValueError("trajectory_batch_size must be >= 1")

        # Reset RNG for reproducible reruns from the same notebook session.
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        all_seed = []
        all_prediction = []
        all_target = []
        start = time()

        n_batches = (len(ids) + batch_size - 1) // batch_size
        for batch_no, start_idx in enumerate(range(0, len(ids), batch_size), start=1):
            batch_ids = ids[start_idx:start_idx + batch_size]
            truth = load_joint_samples(self.joint_dataset_path, batch_ids)
            print(f"batch {batch_no}/{n_batches}: sample_ids={batch_ids}")
            batch_result = rollout_joint_gencp(
                truth,
                self.args_u,
                self.model_u,
                self.args_v,
                self.model_v,
                total_frames=total_frames,
                num_flow_steps=int(num_sampling_steps),
                splitting=splitting,
                commit_stride=commit_stride,
            )
            all_seed.append(batch_result["seed"])
            all_prediction.append(batch_result["prediction"])
            all_target.append(batch_result["target"])

        seed_tensor = torch.cat(all_seed, dim=0)
        prediction = torch.cat(all_prediction, dim=0)
        target = torch.cat(all_target, dim=0)
        trajectory = torch.cat([seed_tensor, prediction], dim=1)
        target_trajectory = torch.cat([seed_tensor, target], dim=1)

        result = {
            "dataset_name": self.dataset_name,
            "W": self.W,
            "splitting": splitting,
            "num_sampling_steps": int(num_sampling_steps),
            "commit_stride": self.W if commit_stride is None else int(commit_stride),
            "sample_indices": torch.as_tensor(ids, dtype=torch.long),
            "seed": seed_tensor,
            "prediction": prediction,
            "target": target,
            "trajectory": trajectory,
            "target_trajectory": target_trajectory,
            "x_samples": trajectory.permute(0, 4, 1, 2, 3).contiguous(),
            "target_true_raw": target_trajectory.permute(0, 4, 1, 2, 3).contiguous(),
            "sampling_time_seconds": time() - start,
        }
        result.update(_metrics_from_prediction(prediction, target))

        print("\nGenCP compositional rollout metrics")
        print(f"trajectories:       {len(ids)}")
        print(f"W:                  {self.W}")
        print(f"splitting:          {splitting}")
        print(f"flow_steps:         {num_sampling_steps}")
        print(f"commit_stride:      {result['commit_stride']}")
        for key in ("rel_l2_u", "rel_l2_v", "mae_u", "mae_v", "final_rel_l2_u", "final_rel_l2_v"):
            print(f"{key:20s}: {result[key].item():.8f}")
        print(f"sampling_time_sec:  {result['sampling_time_seconds']:.3f}")

        if save_path:
            save_path = os.path.abspath(save_path)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(result, save_path)
            print(f"Saved: {save_path}")

        return result

# %% --------------------------------------------------------------------------
# JUPYTER EXAMPLE
# -----------------------------------------------------------------------------

######### FHN #########

sess = CoupledRolloutSession(
    u_config_path="configs/fhn/u_cno.yaml",
    u_checkpoint_path='fluid_CNO/best_main_model.pth',
    v_config_path="configs/fhn/v_cno.yaml",
    v_checkpoint_path='structure_CNO/best_main_model.pth',
    joint_dataset_path="FHN_dataset_uv_joint_test.pt",
    u_checkpoint_weights="main",
    v_checkpoint_weights="main",
    device="cuda:0",
    seed=0,
)

result = sess.run(
    sample_indices=list(range(50)),
    total_frames=101,
    num_sampling_steps=10,
    splitting="lie",
    commit_stride=16,          # None also means W=16
    trajectory_batch_size=5,  # controls GPU inference batch size
)

U_relL2=torch.norm(result['x_samples'][:,0,:,:,0]-result['target_trajectory'][:,:,:,0,0])/torch.norm(result['target_trajectory'][:,:,:,0,0])
V_relL2=torch.norm(result['x_samples'][:,1,:,:,0]-result['target_trajectory'][:,:,:,0,1])/torch.norm(result['target_trajectory'][:,:,:,0,1])

print(U_relL2)
print(V_relL2)


######### Burgers #########

sess = CoupledRolloutSession(
    u_config_path="configs/burgers/u_cno.yaml",
    u_checkpoint_path='fluid_CNO/best_main_model.pth',
    v_config_path="configs/burgers/v_cno.yaml",
    v_checkpoint_path='structure_CNO/best_main_model.pth',
    joint_dataset_path="Burgers_dataset_uv_joint_test.pt",
    u_checkpoint_weights="main",
    v_checkpoint_weights="main",
    device="cuda:0",
    seed=0,
)

result = sess.run(
    sample_indices=list(range(50)),
    total_frames=512,
    num_sampling_steps=10,
    splitting="lie",
    commit_stride=48,          # None also means W=16
    trajectory_batch_size=5,  # controls GPU inference batch size
)

U_relL2=torch.norm(result['x_samples'][:,0,:,:,0]-result['target_trajectory'][:,:,:,0,0])/torch.norm(result['target_trajectory'][:,:,:,0,0])
V_relL2=torch.norm(result['x_samples'][:,1,:,:,0]-result['target_trajectory'][:,:,:,0,1])/torch.norm(result['target_trajectory'][:,:,:,0,1])

print(U_relL2)
print(V_relL2)

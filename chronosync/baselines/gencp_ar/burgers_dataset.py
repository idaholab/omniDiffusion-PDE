# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""Burgers + advection-diffusion conditional dataset for GenCP-AR.

The physical problem is one-dimensional in space.  To reuse the repository's
CNO3d backbone, samples are represented as [T, X, 1, C], where the singleton
axis is a dummy spatial dimension.
"""

import torch
from torch.utils.data import Dataset


class BurgersDataset(Dataset):
    """
    Burgers conditional dataset for GenCP-AR.

    Expected file keys (same semantics as the FHN conditional dataset):
      U     : generated velocity trajectory,       [N, T=512, X=256]
      V     : generated concentration trajectory,  [N, T=512, X=256]
      condU : prescribed V trajectory used to generate U
      condV : prescribed U trajectory used to generate V

    Sliding-window returns
    ----------------------
    stage='fluid' (U | V):
      x : [input_size, X, 1, 1]
          previous U target block used only as autoregressive history
      y : [output_size, X, 1, 2]
          future GenCP endpoint [U, V_cond]

    stage='structure' (V | U):
      x : [input_size, X, 1, 1]
          previous V target block used only as autoregressive history
      y : [output_size, X, 1, 2]
          future GenCP endpoint [U_cond, V]

    The future endpoint always uses the common product-space ordering [U, V].
    During training both endpoint coordinates are interpolated from independent
    Gaussian references, while the loss is applied only to the selected U or V
    velocity component.
    """

    def __init__(
        self,
        dataset_path: str,
        input_size: int = 1,
        output_size: int = 1,
        stride: int = 1,
        mode: str = "train",
        stage: str = "fluid",
        split_frac: float = 0.8,
        **kwargs,
    ):
        data = torch.load(dataset_path, map_location="cpu")

        required_keys = ("U", "V", "condU", "condV")
        missing = [key for key in required_keys if key not in data]
        if missing:
            raise KeyError(
                "BurgersDataset requires explicit decoupled conditional fields "
                f"{missing}. Expected keys U, V, condU, condV in {dataset_path}. "
                "Do not silently substitute coupled trajectories for GenCP training."
            )

        U = data["U"].float()
        V = data["V"].float()
        condU = data["condU"].float()  # prescribed V used to generate U
        condV = data["condV"].float()  # prescribed U used to generate V

        if U.ndim != 3 or V.ndim != 3 or condU.ndim != 3 or condV.ndim != 3:
            raise ValueError(
                "Burgers tensors must all have shape [N,T,X]. Got "
                f"U={tuple(U.shape)}, V={tuple(V.shape)}, "
                f"condU={tuple(condU.shape)}, condV={tuple(condV.shape)}."
            )
        if not (U.shape == V.shape == condU.shape == condV.shape):
            raise ValueError(
                "U, V, condU, and condV must have identical [N,T,X] shapes. Got "
                f"U={tuple(U.shape)}, V={tuple(V.shape)}, "
                f"condU={tuple(condU.shape)}, condV={tuple(condV.shape)}."
            )

        N, T, X = U.shape
        n_train = int(N * split_frac)
        if mode == "train":
            U, V = U[:n_train], V[:n_train]
            condU, condV = condU[:n_train], condV[:n_train]
        elif mode in ("val", "test"):
            U, V = U[n_train:], V[n_train:]
            condU, condV = condU[n_train:], condV[n_train:]
        else:
            raise ValueError(f"mode must be 'train', 'val', or 'test', got {mode!r}.")

        if stage not in ("fluid", "structure", "couple"):
            raise ValueError(
                "Burgers stage must be 'fluid', 'structure', or 'couple', "
                f"got {stage!r}."
            )

        self.U = U
        self.V = V
        self.condU = condU
        self.condV = condV
        self.N_traj = U.shape[0]
        self.T = T
        self.X = X
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.stride = int(stride)
        self.stage = stage

        required = self.input_size + self.output_size
        self.windows_per_traj = max(0, (T - required) // self.stride + 1)
        self.num_samples = self.N_traj * self.windows_per_traj

        self.grid_x = torch.linspace(0.0, 1.0, X)
        self.grid_y = torch.zeros(1)
        self.files_path = [dataset_path]

    def __len__(self) -> int:
        return self.num_samples

    @staticmethod
    def _as_channelled(x: torch.Tensor) -> torch.Tensor:
        """[T,X] -> [T,X,1,1]."""
        return x.unsqueeze(-1).unsqueeze(-1)

    def __getitem__(self, index):
        traj_idx = index // self.windows_per_traj
        win_idx = index % self.windows_per_traj

        t0 = win_idx * self.stride
        t1 = t0 + self.input_size
        t2 = t1 + self.output_size

        u_prev = self.U[traj_idx, t0:t1]
        v_prev = self.V[traj_idx, t0:t1]
        u_next = self.U[traj_idx, t1:t2]
        v_next = self.V[traj_idx, t1:t2]
        v_cond_next = self.condU[traj_idx, t1:t2]
        u_cond_next = self.condV[traj_idx, t1:t2]

        if self.stage == "fluid":
            # U | V: previous U is only AR history.  The future product-space
            # endpoint is [U_next, V_cond_next].
            x = self._as_channelled(u_prev)
            y = torch.cat(
                [self._as_channelled(u_next), self._as_channelled(v_cond_next)],
                dim=-1,
            )
        elif self.stage == "structure":
            # V | U: previous V is only AR history.  Preserve common [U,V]
            # ordering in the endpoint.
            x = self._as_channelled(v_prev)
            y = torch.cat(
                [self._as_channelled(u_cond_next), self._as_channelled(v_next)],
                dim=-1,
            )
        else:  # 'couple': retained only for coupled-data utilities/evaluation
            x = torch.cat(
                [self._as_channelled(u_prev), self._as_channelled(v_prev)],
                dim=-1,
            )
            y = torch.cat(
                [self._as_channelled(u_next), self._as_channelled(v_next)],
                dim=-1,
            )

        return x, y, self.grid_x, self.grid_y, {}
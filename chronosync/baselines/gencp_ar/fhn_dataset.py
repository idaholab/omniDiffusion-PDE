# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

"""FitzHugh-Nagumo dataset for GenCP (Path 1: H=X spatial, W=1 dummy).

NOTE: CNO3d's AvgPool3d uses kernel=(1,2,2). With W=1 this produces output
size 0 and crashes. Apply the Step 1 pooling fix (change pool kernel to
(1,2,1) in model/cno.py) before training.
"""

import torch
from torch.utils.data import Dataset


class FHNDataset(Dataset):
    """
    FitzHugh-Nagumo conditional dataset for GenCP.

    Loads PathWeave .pt files: U, V each [N, T=101, X=128].
    condU is the prescribed V field used to generate U, while condV is the
    prescribed U field used to generate V.

    Returns sliding-window samples for conditional GenCP-AR.

    For stage='fluid' (U | V):
      x : [input_size, X, 1, 1]  previous U target block (AR history)
      y : [output_size, X, 1, 2] future GenCP endpoint [U, V_cond]

    For stage='structure' (V | U):
      x : [input_size, X, 1, 1]  previous V target block (AR history)
      y : [output_size, X, 1, 2] future GenCP endpoint [U_cond, V]

    The future endpoint always uses the common product-space ordering [U, V].
    During training both endpoint coordinates are linearly interpolated from
    independent Gaussian reference variables; only the selected component
    velocity is supervised.  The previous target block is used only as the
    physical-time autoregressive context.

    U = activator ("fluid"), V = inhibitor ("structure") in GenCP's coupling convention.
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
        U = data["U"].float()  # [N, T, X]
        V = data["V"].float()  # [N, T, X]
        missing = [key for key in ("condU", "condV") if key not in data]
        if missing:
            raise KeyError(
                "FHNDataset requires explicit decoupled conditional fields "
                f"{missing}. Expected keys U, V, condU, condV in {dataset_path}. "
                "Do not silently fall back to the coupled trajectories for GenCP training."
            )
        condU = data["condU"].float()  # prescribed V trajectory used to generate U
        condV = data["condV"].float()  # prescribed U trajectory used to generate V
        N, T, X = U.shape

        n_train = int(N * split_frac)
        if mode == "train":
            U, V = U[:n_train], V[:n_train]
            condU, condV = condU[:n_train], condV[:n_train]
        else:
            U, V = U[n_train:], V[n_train:]
            condU, condV = condU[n_train:], condV[n_train:]

        self.U = U
        self.V = V
        self.condU = condU
        self.condV = condV
        self.N_traj = U.shape[0]
        self.T = T
        self.X = X
        self.input_size = input_size
        self.output_size = output_size
        self.stride = stride
        self.stage = stage

        required = input_size + output_size
        self.windows_per_traj = max(0, (T - required) // stride + 1)
        self.num_samples = self.N_traj * self.windows_per_traj

        self.grid_x = torch.linspace(0.0, 1.0, X)
        self.grid_y = torch.zeros(1)
        # Attribute accessed by RangeNormalizer for cache-file path resolution
        self.files_path = [dataset_path]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index):
        traj_idx = index // self.windows_per_traj
        win_idx = index % self.windows_per_traj

        t0 = win_idx * self.stride
        t1 = t0 + self.input_size
        t2 = t1 + self.output_size

        u_in = self.U[traj_idx, t0:t1]   # [input_size, X]
        v_in = self.V[traj_idx, t0:t1]
        cond_u_out = self.condU[traj_idx, t1:t2]
        cond_v_out = self.condV[traj_idx, t1:t2]
        u_out = self.U[traj_idx, t1:t2]  # [output_size, X]
        v_out = self.V[traj_idx, t1:t2]

        if self.stage == "fluid":
            # U | V: previous U is the AR history; the next-block endpoint
            # lives in the common GenCP product-space ordering [U, V].
            x = u_in.unsqueeze(-1).unsqueeze(-1)  # [W_hist, X, 1, 1]
            y = torch.cat(
                [u_out.unsqueeze(-1).unsqueeze(-1),
                 cond_u_out.unsqueeze(-1).unsqueeze(-1)],
                dim=-1,
            )  # [W_future, X, 1, 2] = [U, V_cond]
        elif self.stage == "structure":
            # V | U: previous V is the AR history; future endpoint is [U, V].
            x = v_in.unsqueeze(-1).unsqueeze(-1)  # [W_hist, X, 1, 1]
            y = torch.cat(
                [cond_v_out.unsqueeze(-1).unsqueeze(-1),
                 v_out.unsqueeze(-1).unsqueeze(-1)],
                dim=-1,
            )  # [W_future, X, 1, 2] = [U_cond, V]
        else:  # 'couple': retained for compatibility with coupled-data utilities
            x = torch.cat(
                [u_in.unsqueeze(-1).unsqueeze(-1),
                 v_in.unsqueeze(-1).unsqueeze(-1)],
                dim=-1,
            )
            y = torch.cat(
                [u_out.unsqueeze(-1).unsqueeze(-1),
                 v_out.unsqueeze(-1).unsqueeze(-1)],
                dim=-1,                                       # [output_size, X, 1, 2]
            )

        return x, y, self.grid_x, self.grid_y, {}
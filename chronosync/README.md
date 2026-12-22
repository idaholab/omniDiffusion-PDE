# ChronoSync

**Recovering Long-Horizon Coupled Dynamics via Cross-Field Synchronization of Decoupled Diffusion Models**

*Somayajulu L.N. Dhulipala, Nicholas J. Forman, Purna Vindhya Kota, Himanshu Sharma, Deep Ray*
ICLR 2027 (main track)

---

ChronoSync predicts **coupled** multiphysics PDE dynamics over long horizons using only **decoupled** training data.
You train one conditional diffusion model per physical field, each on trajectories where the other fields are *prescribed*
rather than coupled. At inference, ChronoSync synchronizes those independently trained models so that they jointly
produce the coupled solution, which none of them saw during training.

<p align="center">
  <img src="assets/figure1.png" alt="Figure 1: ChronoSync on Rayleigh–Bénard convection" width="100%">
</p>

<sub><b>Figure 1.</b> ChronoSync's autoregressive T ↔ (u<sub>x</sub>, u<sub>y</sub>) synchronization tracks coupled
Rayleigh–Bénard convection beyond the initially aligned conditional training data. States up to t = 54 are provided;
later states are rolled out autoregressively. For temperature T and resultant velocity |u|, the rows compare the
conditional training data, the coupled reference solution, and the ChronoSync composition. The bottom histogram compares
the Nusselt number RMSE on a 16-sample stress-test subset: ChronoSync reduces the mean Nu RMSE by 76.2% relative to the
conditional training data.</sub>

## How it works

1. **Train decoupled conditional models.** For each field *k*, train an Elucidated Rolling Diffusion Model (ERDM) that
   generates a window of *W* frames of field *k* given the other fields (frozen/prescribed) and the initial condition:
   *p(y<sup>k</sup> | y<sup>¬k</sup>, s)*. For two fields this gives two models, **U | V** and **V | U**. No coupled
   trajectories are needed.
2. **Synchronize within each diffusion step (operator splitting).** Each conditional ERDM defines a probability-flow ODE
   over diffusion time. Inside every Heun step, ChronoSync evaluates the field models **sequentially** (Lie–Trotter):
   field 1 is denoised conditioned on the current estimate of field 2, and its fresh estimate is immediately handed to
   field 2, and so on. A relaxation *ỹ ← κ·y<sup>new</sup> + (1 − κ)·ỹ<sup>old</sup>* is applied once per sweep.
3. **Propagate the synchronized state across PDE time (rolling window).** After each rollout the window shifts forward
   by one frame, the first frame is committed to the coupled trajectory, and the new terminal frame enters at the
   ERDM noise level. Optional *bootstrap* passes re-solve the same window using the latest synchronized estimate before
   committing.

The paper characterizes the local composition error through Lie brackets of the two probability-flow fields and derives
a recursive bound showing that the long-horizon splitting error can stay bounded.

## What's in this release

This release contains the code for the **FitzHugh–Nagumo (FHN)** and **viscous Burgers** experiments, for ChronoSync and
for every baseline in the paper:

| Method | Trained on | Folder |
|---|---|---|
| **ChronoSync (ours)** | decoupled conditional trajectories | [`chronosync/`](chronosync) |
| M2PDE and M2PDE-AR | decoupled conditional trajectories | [`baselines/m2pde/`](baselines/m2pde) |
| GenCP-AR | decoupled conditional trajectories | [`baselines/gencp_ar/`](baselines/gencp_ar) |
| ERDM-Joint (oracle) | coupled trajectories | [`baselines/erdm_joint/`](baselines/erdm_joint) |
| FNO-AR-Joint (oracle) | coupled trajectories | [`baselines/fno_ar_joint/`](baselines/fno_ar_joint) |

## Repository layout

```
chronosync/
├── README.md
├── requirements.txt
├── assets/
│   └── figure1.png
├── compositionalDiff/                    # shared library, imported as compositionalDiff.*
│   ├── diffusion/ddpm_latent.py          # EDMRolling (ERDM noise schedule + loss), DDPMConditional
│   ├── models/edm_precond_wrapper.py     # EDM (Karras et al., 2022) preconditioning
│   ├── models/unetAttn_gated_causal_simple.py         # causal rolling U-Net backbone
│   ├── models/unetAttn_gated_bidirectionalSimple.py   # bidirectional variant (M2PDE-AR)
│   └── utils/utils.py                    # EMA, sinusoidal embeddings, helpers
├── chronosync/                           # ChronoSync (ours)
│   ├── train.py                          # train one conditional ERDM (U|V or V|U)
│   └── inference.py                      # ChronoSync coupled rolling sampler
└── baselines/
    ├── erdm_joint/                       # train.py, inference_ERDM2DJoint.py
    ├── fno_ar_joint/                     # train.py, inference_FNOARJoint.py
    ├── m2pde/                            # trainm2pde.py, trainm2pdear.py, inferencem2pde.py, inferencem2pdear.py
    └── gencp_ar/                         # train.py, infer_multi_FHNBurgers.py, dataset adapters, YAML configs
```

## Installation

```bash
conda create -n chronosync python=3.11 -y
conda activate chronosync
pip install -r requirements.txt
```

Every command below is run from this `chronosync/` directory, with it on the Python path so that `compositionalDiff`
resolves:

```bash
cd chronosync
export PYTHONPATH=$(pwd):$PYTHONPATH
```

A CUDA GPU is assumed. Training uses PyTorch Lightning with `bf16-mixed` precision.

## Data

The datasets are **not** included in this repository. Every script reads a PyTorch `.pt` file holding a dictionary of
tensors of shape `[N, T, X]` (N trajectories, T time frames, X grid points):

| File type | Keys | Used by |
|---|---|---|
| Conditional (decoupled) training data | `U`, `V`, `condU`, `condV`, `initU`, `initV` | ChronoSync, M2PDE, M2PDE-AR, GenCP-AR |
| Coupled (joint) data | `U`, `V`, `initU`, `initV` | ERDM-Joint, FNO-AR-Joint (training); every method (testing) |

* `condU` is the prescribed V trajectory used to generate the conditional U data. `condV` is the prescribed U trajectory
  used for V.
* `initU` / `initV` hold the initial condition of each field, broadcast over time.
* The resolutions in the paper are 128 X × 101 T (FHN) and 256 X × 512 T (Burgers).

The scripts expect files named, for example, `FHN_dataset_uv_cond_train.pt`, `FHN_dataset_uv_joint_test.pt`,
`burger_dataset_uv_cond_train.pt` and `burger_dataset_uv_joint_train_10000.pt`. Edit `data_path` in each script to point
at your files.

## Quick start: ChronoSync

### 1. Train the two conditional ERDMs

Scripts have no command-line interface. Each one is configured by the `cfg = TrainConfig(...)` instance near the top of
the file. Edit it, then run the script. Train **one model per field**:

```python
# chronosync/train.py: model for V | U on FHN
cfg = TrainConfig(
    data_path="FHN_dataset_uv_cond_train.pt",
    target_field="V",                 # field this model generates
    other_field="U",                  # field it is conditioned on
    mu_o_other=torch.tensor([[[[-0.0056]]]]),   # data mean / std of the OTHER field,
    sd_o_other=torch.tensor([[[[0.8455]]]]),    # used for cross-field conditioning at inference
    rolling_roll_steps=16,            # window length W (16 for FHN, 50 for Burgers)
    out_dir="./checkpoints_ChronoSync_FHN_V",
    blocks_per_stage=(2, 2, 4, 6),
    stage_mult=(1, 2, 4, 8),
    dropout_low=0.1,
)
```

```bash
python chronosync/train.py      # with target_field="V", other_field="U"
python chronosync/train.py      # again with target_field="U", other_field="V" (and the V stats)
```

Field statistics used in the paper (written as comments in `train.py`):

| Case | U mean | U std | V mean | V std |
|---|---|---|---|---|
| FHN | −0.0056 | 0.8455 | 0.0011 | 0.4833 |
| Burgers | 2.1585e−07 | 0.7425 | −5.8115e−11 | 0.7948 |

Checkpoints store the EMA weights, the architecture hyperparameters, the EDM schedule and all normalization statistics.

### 2. Run ChronoSync coupled inference

`chronosync/inference.py` is a library module. Load both conditional models and call the coupled rolling sampler:

```python
import torch
from chronosync.inference import load_erdm_dataspace, erdm_joint_rolling_sample_coupled

device = "cuda"
bundle_u = load_erdm_dataspace("checkpoints_ChronoSync_FHN_U/<best>.ckpt", device)   # U | V
bundle_v = load_erdm_dataspace("checkpoints_ChronoSync_FHN_V/<best>.ckpt", device)   # V | U

data = torch.load("FHN_dataset_uv_joint_test.pt")          # coupled test trajectories
B, W, n_cln = 5, 16, 1
U, V = data["U"][:B, None].float(), data["V"][:B, None].float()          # [B, 1, T, X]
initU, initV = data["initU"][:B, None].float(), data["initV"][:B, None].float()
T = U.shape[2]

# The first W ground-truth frames seed the rolling window (normalized with each model's target stats).
x0_u = (U[:, :, :W] - bundle_u.mu_o.cpu()) / bundle_u.sd_o.cpu()
x0_v = (V[:, :, :W] - bundle_v.mu_o.cpu()) / bundle_v.sd_o.cpu()

u_pred, v_pred = erdm_joint_rolling_sample_coupled(
    bundle_u, bundle_v,
    init_u_full=initU, init_v_full=initV,
    x0_init_u=x0_u, x0_init_v=x0_v,
    roll_steps=W,
    n_cln=n_cln,
    num_frames=T - n_cln,        # returns n_cln + num_frames = T frames
    N_steps=32,                  # Heun steps per rollout
    splitting_mode="lie",        # ChronoSync: sequential Lie–Trotter sweep
    lambda_heun=0.25,            # relaxation κ
    n_boot_roll=1,               # rolling bootstrap refinements
)                                # outputs are in physical (de-normalized) units, [B, 1, T, X]

rel_l2_u = torch.linalg.norm(u_pred.cpu() - U) / torch.linalg.norm(U)
rel_l2_v = torch.linalg.norm(v_pred.cpu() - V) / torch.linalg.norm(V)
```

Main sampler options:

| Argument | Meaning | Paper value |
|---|---|---|
| `roll_steps` | rolling window length *W* (must match training) | 16 (FHN), 50 (Burgers) |
| `N_steps` | Heun steps per rollout | 32 |
| `splitting_mode` | `"lie"` (sequential, ChronoSync), `"jacobi"` (parallel), `"strang"` (U-half / V / U-half) | `"lie"` |
| `lambda_heun` | relaxation κ applied once per Heun sweep (κ = 1 is plain Lie–Trotter) | 0.25 |
| `n_boot_roll` | bootstrap re-solves of each window before committing a frame | 1 |
| `n_boot` | bootstrap passes on the initial window | 0 |

## Baselines

Every baseline follows the same convention: edit the `cfg` block, then run the script from this directory.

**ERDM-Joint** (coupled-data oracle). A single ERDM denoises `[U, V]` jointly over rolling windows.
* Train: `python baselines/erdm_joint/train.py` (coupled training data).
* Infer: `load_erdm_dataspace_joint` and `erdm_rolling_sample_joint` in `baselines/erdm_joint/inference_ERDM2DJoint.py`.

**FNO-AR-Joint** (coupled-data oracle). A Fourier Neural Operator with temporal bundling and pushforward training
(Brandstetter et al., 2022).
* Train: `python baselines/fno_ar_joint/train.py`.
* Infer: `load_fno_ar_joint` and `fno_ar_joint_rolling_sample` in `baselines/fno_ar_joint/inference_FNOARJoint.py`.

**M2PDE** (Zhang et al., 2025). Conditional DDPMs, U | V and V | U, composed by iterative joint sampling over the full
trajectory.
* Train: `python baselines/m2pde/trainm2pde.py`, once per `target_field`.
* Infer: `load_ddpm_dataspace` and `joint_sample_m2pde` (or the Jacobi / Gauss–Seidel variants) in
  `baselines/m2pde/inferencem2pde.py`.

**M2PDE-AR**. A block-autoregressive extension of M2PDE: each model generates the next *W*-frame block from the previous
block, the prescribed other field and the initial condition.
* Train: `python baselines/m2pde/trainm2pdear.py`, once per `target_field`.
* Infer: `load_m2pde_ar_dataspace` and `m2pde_ar_joint_sample_m2pde` (or the `_jacobi` / `_gaussSeidel` variants) in
  `baselines/m2pde/inferencem2pdear.py`.

**GenCP-AR** (an autoregressive extension of GenCP; Gao et al., 2026). Conditional flow-matching CNO models composed with
operator splitting. These files are **add-ons to the upstream [GenCP](https://github.com/AI4Science-WestlakeU/GenCP)
repository** and need its `utils/`, `data/` and `torchcfm` modules, plus a 1D-space CNO backbone,
`model/cnoFHNBurg.py`, imported by both scripts:
1. Clone GenCP and copy the contents of `baselines/gencp_ar/` into it. The dataset adapters can go in `data/` or sit
   next to `train.py`, and the YAML files go wherever you point `--config`. Note that `fhn_dataset.py` describes a
   change to the CNO pooling kernel needed for the singleton spatial axis.
2. Train each conditional model: `python train.py --config ucno_FHN.yaml` (U | V, `stage: fluid`) and
   `python train.py --config vcno_FHN.yaml` (V | U, `stage: structure`). Use the `*_Burgers.yaml` files for Burgers.
3. Run the composed rollout with `CoupledRolloutSession` in `infer_multi_FHNBurgers.py`. The bottom of that file has
   worked FHN and Burgers examples.

## Citation

```bibtex
@inproceedings{dhulipala2027chronosync,
  title     = {ChronoSync: Recovering Long-Horizon Coupled Dynamics via Cross-Field Synchronization of Decoupled Diffusion Models},
  author    = {Dhulipala, Somayajulu L. N. and Forman, Nicholas J. and Kota, Purna Vindhya and Sharma, Himanshu and Ray, Deep},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License and contact

Released under the MIT License (see [`LICENSE`](../LICENSE) and [`NOTICE.txt`](../NOTICE.txt)).
© 2026 Battelle Energy Alliance, LLC. Prepared under Contract No. DE-AC07-05ID14517 with the U.S. Department of Energy.

Questions: Somayajulu L.N. Dhulipala (som.dhulipala@inl.gov).

# © 2026 Battelle Energy Alliance, LLC
# ALL RIGHTS RESERVED
#
# Prepared by Battelle Energy Alliance, LLC
# Under Contract No. DE-AC07-05ID14517
# With the U. S. Department of Energy

# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
import subprocess
import re
import torch
from typing import Tuple
import math
import torch.nn as nn

def get_device() -> torch.device:
    """Select the best available accelerator (CUDA or ROCm) or fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _query_gpu_utilisation() -> Tuple[str, str]:
    """Return vendor-specific GPU utilisation and memory usage strings."""
    if not torch.cuda.is_available():
        return "N/A", "N/A"

    if torch.version.hip is not None:
        util, mem = "N/A", "N/A"
        try:
            out = subprocess.check_output(["rocm-smi", "--showuse"], encoding="utf-8")
            util_match = re.search(r"GPU\[\d+\].*?GPU use%:\s*(\d+)", out)
            if util_match:
                util = f"{int(util_match.group(1))}%"
            mem_match = re.search(r"GPU\[\d+\].*?(?:VRAM use%|Used VRAM):\s*([0-9.]+)\s*(\w+)", out)
            if mem_match:
                value, unit = mem_match.groups()
                mem = f"{value}{unit}"
        except Exception:
            pass
        if mem == "N/A":
            try:
                out = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], encoding="utf-8")
                mem_match = re.search(r"Used:\s*([0-9.]+)\s*(\w+)", out)
                if mem_match:
                    mem = f"{mem_match.group(1)}{mem_match.group(2)}"
            except Exception:
                pass
        return util, mem
    
    try:
        out = subprocess.check_output(
        [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            encoding="utf-8",
        )
        numbers = re.findall(r"\d+", out.splitlines()[0])
        if len(numbers) >= 2:
            util, mem_used = map(int, numbers[:2])
            return f"{util}%", f"{mem_used}MiB"
    except Exception:
        pass
    return "N/A", "N/A"

def log_gpu(step: int, prefix: str = "") -> None:
    """Print a one-line summary of GPU utilisation & PyTorch memory."""
    if not torch.cuda.is_available():
        print(
            f"{prefix}[Step {step:06d}] GPU util N/A | Mem used N/A | "
            "torch.alloc 0.00GB torch.peak 0.00GB torch.resv 0.00GB"
        )
        return

    allocated = torch.cuda.memory_allocated() / 1e9
    peak = torch.cuda.max_memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    util_str, mem_str = _query_gpu_utilisation()

    print(
        f"{prefix}[Step {step:06d}] GPU util {util_str} | "
        f"Mem used {mem_str} | torch.alloc {allocated:5.2f}GB "
        f"torch.peak {peak:5.2f}GB torch.resv {reserved:5.2f}GB"
    )

# --- timestep embedding for diffusion steps (1..S) ---
def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    # t: [B] float, values in [1..S]
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=t.dtype) * (-math.log(10000.0) / (half - 1))
    )
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0,1))
    return emb  # [B, dim]

# --- EMA for evaluation stability ---
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    @torch.no_grad()
    def update(self, model: nn.Module):
        i = 0
        for p in model.parameters():
            if not p.requires_grad: continue
            self.shadow[i].mul_(self.decay).add_(p, alpha=1.0 - self.decay)
            i += 1
    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        i = 0
        for p in model.parameters():
            if not p.requires_grad: continue
            p.data.copy_(self.shadow[i]); i += 1
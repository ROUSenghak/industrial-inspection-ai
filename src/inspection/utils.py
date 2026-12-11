"""Small cross-cutting helpers: reproducibility and device selection."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs).

    With ``deterministic=True`` cuDNN autotuning is disabled and deterministic
    kernels are requested. This makes runs bit-reproducible at some speed cost;
    ops without a deterministic implementation will then raise an error.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # Required by cuBLAS for deterministic matmuls on CUDA >= 10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def get_device(prefer: str = "auto") -> torch.device:
    """Return the compute device.

    ``prefer`` is ``"auto"`` (CUDA if available, else CPU), ``"cuda"`` or ``"cpu"``.
    Asking for ``"cuda"`` when none is available raises instead of silently
    falling back, so a broken GPU setup is noticed immediately.
    """
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown device preference: {prefer!r}")

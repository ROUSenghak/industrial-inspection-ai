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


def run_outputs(repo, base_cfg: dict, run: str, method: str, category: str, overwrite: bool = False) -> dict:
    """Output paths of one run: results JSON, model artifact and test anomaly maps.

    ``results/<run>/<method>_<category>.json`` and ``artifacts/<run>/{<method>,maps_<method>}_<category>.pt``.
    Refuses to replace an existing results file unless ``overwrite`` is set, so a re-run never
    silently replaces a reported result.
    """
    from pathlib import Path

    repo = Path(repo)
    res_dir, art_dir = repo / base_cfg["paths"]["results"] / run, repo / base_cfg["paths"]["artifacts"] / run
    paths = {"results": res_dir / f"{method}_{category}.json",
             "model": art_dir / f"{method}_{category}.pt",
             "maps": art_dir / f"maps_{method}_{category}.pt"}
    if paths["results"].exists() and not overwrite:
        raise FileExistsError(f"{paths['results']} exists; pass --overwrite to replace it (or use another --run)")
    res_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)
    return paths

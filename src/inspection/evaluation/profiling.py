"""Cost measurements shared by every detector: latency, peak GPU memory, sizes.

Timings depend on the GPU type, so results files record ``torch.cuda.get_device_name()``
next to them; don't compare timings across GPU types.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_mib(device: torch.device) -> float | None:
    """Peak GPU memory allocated by tensors since the last ``reset_peak`` (MiB); ``None`` on CPU."""
    return round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else None


def single_image_latency(
    predict: Callable[[torch.Tensor], torch.Tensor],
    images: torch.Tensor,
    device: torch.device,
    n: int = 100,
    warmup: int = 10,
) -> dict:
    """Latency of ``predict`` on one image at a time: p50 / p95 in milliseconds.

    Each call takes a preprocessed ``(1, 3, H, W)`` CPU tensor (cycling through ``images``) and must
    return its anomaly map on the CPU, so host-device transfers are included; decoding and resizing
    the image file are not. The first ``warmup`` calls (cuDNN autotuning, allocator growth) are dropped.
    """
    times = []
    for k in range(warmup + n):
        x = images[k % len(images)][None]
        sync(device)
        t0 = time.perf_counter()
        predict(x)
        sync(device)
        if k >= warmup:
            times.append(1000 * (time.perf_counter() - t0))
    t = np.asarray(times)
    return {"p50_ms": round(float(np.median(t)), 2), "p95_ms": round(float(np.quantile(t, 0.95)), 2), "n": n}


def file_mib(path: str | Path) -> float:
    return round(Path(path).stat().st_size / 2**20, 2)


def n_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

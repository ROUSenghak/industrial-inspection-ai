#!/usr/bin/env python
"""PyTorch CPU/GPU smoke test.

Checks that the installed stack works end to end on every available device,
not just that it imports:
  1. CPU and GPU give the same matmul result (numerical sanity).
  2. A tiny convolutional autoencoder trains: loss decreases over a few steps
     (forward, backward, optimizer, conv + transposed conv kernels).
  3. torchvision compiled ops (NMS) run on the device (catches torch/torchvision ABI mismatch).
  4. Mixed precision (autocast) runs on GPU.
  5. Same seed -> identical initial weights and outputs (reproducibility).
It also reports a rough matmul throughput and peak GPU memory.

Usage:
    python scripts/torch_smoke_test.py [--json results/smoke_test.json] [--cpu-only]
Exit code 0 only if all checks pass.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torchvision

from inspection.utils import seed_everything


class TinyConvAE(nn.Module):
    """Minimal conv autoencoder: (B,3,64,64) -> (B,16,16,16) -> (B,3,64,64)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(8, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def check_matmul_agreement(device: torch.device) -> dict[str, Any]:
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(256, 256, generator=g), torch.randn(256, 256, generator=g)
    ref = a @ b
    # Disable TF32 so GPU matmul is full fp32 and comparable to CPU.
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out = (a.to(device) @ b.to(device)).cpu()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    err = (out - ref).abs().max().item()
    return {"ok": err < 1e-3, "max_abs_error_vs_cpu": err}


def _smooth_images(n: int, device: torch.device) -> torch.Tensor:
    """Spatially smooth random images (4x4 noise upsampled to 64x64).

    Unlike pure noise (incompressible: an AE can only predict its mean, loss ~ 1/12),
    these have structure that a 16x16 bottleneck can learn to reconstruct.
    """
    coarse = torch.rand(n, 3, 4, 4, device=device)
    return nn.functional.interpolate(coarse, size=(64, 64), mode="bilinear", align_corners=False)


def check_training(device: torch.device, steps: int = 60) -> dict[str, Any]:
    seed_everything(0)
    model = TinyConvAE().to(device)
    x = _smooth_images(8, device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), x)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    n_params = sum(p.numel() for p in model.parameters())
    return {"ok": losses[-1] < 0.5 * losses[0], "loss_first": round(losses[0], 5),
            "loss_last": round(losses[-1], 5), "params": n_params}


def check_torchvision_ops(device: torch.device) -> dict[str, Any]:
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]],
                         dtype=torch.float32, device=device)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    keep = torchvision.ops.nms(boxes, scores, iou_threshold=0.5).cpu().tolist()
    return {"ok": keep == [0, 2], "nms_keep": keep}


def check_autocast(device: torch.device) -> dict[str, Any]:
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = TinyConvAE().to(device)
    with torch.autocast(device_type="cuda", dtype=dtype):
        y = model(torch.rand(4, 3, 64, 64, device=device))
    return {"ok": bool(torch.isfinite(y).all()) and y.shape == (4, 3, 64, 64),
            "dtype": str(dtype).removeprefix("torch.")}


def _max_diff_two_runs(device: torch.device, deterministic: bool) -> float:
    outs = []
    for _ in range(2):
        seed_everything(123, deterministic=deterministic)
        model = TinyConvAE().to(device)
        x = torch.rand(2, 3, 64, 64, device=device)
        with torch.no_grad():
            outs.append(model(x).cpu())
    return (outs[0] - outs[1]).abs().max().item()


def check_determinism(device: torch.device) -> dict[str, Any]:
    """Same seed -> bitwise identical output, in deterministic mode.

    In default mode cuDNN may pick different conv algorithms between runs, giving
    ~1e-7 float differences on GPU: harmless for training, reported for information.
    """
    default_diff = _max_diff_two_runs(device, deterministic=False)
    prev_bench = torch.backends.cudnn.benchmark
    try:
        det_diff = _max_diff_two_runs(device, deterministic=True)
    finally:  # restore global state so later checks run in default mode
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = prev_bench
    return {"ok": det_diff == 0.0, "deterministic_mode_diff": det_diff,
            "default_mode_diff": default_diff}


def matmul_throughput(device: torch.device) -> dict[str, Any]:
    n = 2048 if device.type == "cuda" else 1024
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    for _ in range(3):  # warm-up
        a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"ok": True, "n": n, "fp32_tflops": round(2 * n**3 * reps / dt / 1e12, 3),
            "note": "rough; TF32 setting = default"}


def run_checks(device: torch.device) -> dict[str, dict[str, Any]]:
    checks: dict[str, Callable[[torch.device], dict[str, Any]]] = {
        "training": check_training,
        "torchvision_ops": check_torchvision_ops,
        "determinism": check_determinism,
        "throughput": matmul_throughput,
    }
    if device.type == "cuda":
        checks = {"matmul_vs_cpu": check_matmul_agreement, **checks, "autocast": check_autocast}
        torch.cuda.reset_peak_memory_stats()
    results = {}
    for name, fn in checks.items():
        try:
            results[name] = fn(device)
        except Exception as e:  # report, do not crash: we want the full picture
            results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    if device.type == "cuda":
        results["peak_memory"] = {"ok": True,
                                  "mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="PyTorch CPU/GPU smoke test")
    ap.add_argument("--json", type=Path, help="write results to this JSON file")
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()

    devices = [torch.device("cpu")]
    if torch.cuda.is_available() and not args.cpu_only:
        devices.append(torch.device("cuda"))

    print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | "
          f"CUDA build {torch.version.cuda} | cuda available {torch.cuda.is_available()} | "
          f"CPU threads {torch.get_num_threads()}")
    report: dict[str, Any] = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                              "cuda_build": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
                              "devices": {}}
    all_ok = True
    for dev in devices:
        label = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
        print(f"\n== {dev} ({label})")
        res = run_checks(dev)
        report["devices"][str(dev)] = res
        for name, r in res.items():
            all_ok &= r["ok"]
            details = ", ".join(f"{k}={v}" for k, v in r.items() if k != "ok")
            print(f"  [{'PASS' if r['ok'] else 'FAIL'}] {name}: {details}")
    if not torch.cuda.is_available():
        print("\nNOTE: no CUDA device; GPU checks skipped.")
    report["all_passed"] = all_ok
    print(f"\nRESULT: {'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

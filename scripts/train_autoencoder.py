"""Phase A: train the convolutional autoencoder on `fit`, select by `calibration` loss,
report image and pixel AUROC / AP on the official test split.

Usage:
    source scripts/env.sh
    .venv/bin/python scripts/train_autoencoder.py            # configs/autoencoder.yaml

Writes artifacts/autoencoder_<category>.pt (git-ignored) and
results/phaseA_autoencoder_<category>.json. The test set is touched only after
training and model selection are finished.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from inspection.data import load_subset, read_manifest  # noqa: E402
from inspection.evaluation.metrics import evaluate  # noqa: E402
from inspection.models.autoencoder import ConvAutoencoder, anomaly_map, image_score  # noqa: E402
from inspection.utils import get_device, seed_everything  # noqa: E402


@torch.no_grad()
def mean_mse(model, images, device, bs=32) -> float:
    model.eval()
    total = sum(
        torch.nn.functional.mse_loss(model(x := images[i : i + bs].to(device)), x, reduction="sum").item()
        for i in range(0, len(images), bs)
    )
    return total / images.numel()


@torch.no_grad()
def score(model, images, device, sigma, bs=16) -> torch.Tensor:
    model.eval()
    maps = []
    for i in range(0, len(images), bs):
        x = images[i : i + bs].to(device)
        maps.append(anomaly_map(x, model(x), sigma).cpu())
    return torch.cat(maps)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "autoencoder.yaml"))
    args = ap.parse_args()

    base = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    cfg = yaml.safe_load(Path(args.config).read_text())
    cat, size, tr = cfg["category"], cfg["image_size"], cfg["train"]
    seed_everything(base["seed"], deterministic=tr["deterministic"])
    device = get_device(base["compute"]["device"])

    root = REPO / base["paths"]["raw_data"]
    samples = read_manifest(REPO / base["paths"]["splits"] / f"{cat}.csv")
    workers = base["compute"]["num_workers"]
    fit, cal = (load_subset(root, samples, s, size, workers)["image"] for s in ("fit", "calibration"))
    print(f"fit {tuple(fit.shape)}, calibration {tuple(cal.shape)}, device {device}")

    model = ConvAutoencoder(tuple(cfg["model"]["channels"]), cfg["model"]["latent_channels"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    gen = torch.Generator().manual_seed(base["seed"])
    fit_gpu = fit.to(device)  # 167 x 3 x 256 x 256 float32 = 131 MB
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history, best = {"train_mse": [], "calibration_mse": []}, (float("inf"), -1, None)
    t0 = time.perf_counter()
    for epoch in range(tr["epochs"]):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(fit_gpu), generator=gen).split(tr["batch_size"]):
            x = fit_gpu[idx.to(device)]
            loss = torch.nn.functional.mse_loss(model(x), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history["train_mse"].append(total / len(fit_gpu))
        history["calibration_mse"].append(val := mean_mse(model, cal, device))
        if val < best[0]:  # model selection uses calibration (normal) images only
            best = (val, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
        if epoch % 25 == 0 or epoch == tr["epochs"] - 1:
            print(f"epoch {epoch:4d}  train {history['train_mse'][-1]:.6f}  calibration {val:.6f}")
    train_seconds = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    model.load_state_dict(best[2])
    print(f"best calibration MSE {best[0]:.6f} at epoch {best[1]}; training {train_seconds:.0f} s")

    ckpt = REPO / base["paths"]["artifacts"] / f"autoencoder_{cat}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best[2], "config": cfg, "epoch": best[1]}, ckpt)

    # --- Test: reporting only, nothing below feeds back into training or selection.
    test = load_subset(root, samples, "test", size, workers)
    sigma = cfg["score"]["blur_sigma"]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    maps = score(model, test["image"], device, sigma)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_image = 1000 * (time.perf_counter() - t1) / len(maps)
    cal_scores = image_score(score(model, cal, device, sigma)).numpy()

    s_img, y_img = image_score(maps).numpy(), test["label"].numpy()
    metrics = evaluate(s_img, y_img, maps.numpy(), test["mask"].numpy(), test["defect_type"])
    print(json.dumps(metrics, indent=2))

    out = REPO / base["paths"]["results"] / f"phaseA_autoencoder_{cat}.json"
    out.write_text(json.dumps({
        "category": cat,
        "config": cfg,
        "seed": base["seed"],
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "n": {"fit": len(fit), "calibration": len(cal), "test": len(y_img), "test_defective": int(y_img.sum())},
        "eval_resolution": size,
        "test_metrics": metrics,
        "best_epoch": best[1],
        "best_calibration_mse": round(best[0], 7),
        "calibration_image_score_quantiles": {
            q: round(float(np.quantile(cal_scores, float(q))), 6) for q in ("0.5", "0.9", "0.99", "1.0")
        },
        "train_seconds": round(train_seconds, 1),
        "inference_ms_per_image_batch16": round(ms_per_image, 2),
        "peak_train_vram_mib": round(peak_mib, 1) if peak_mib else None,
        "history": {k: [round(v, 7) for v in vs] for k, vs in history.items()},
        "calibration_image_scores": [round(float(v), 6) for v in cal_scores],
        "test_image_scores": {p: round(float(v), 6) for p, v in zip(test["image_path"], s_img)},
    }, indent=1) + "\n")
    print(f"wrote {out.relative_to(REPO)} and {ckpt.relative_to(REPO)}")


if __name__ == "__main__":
    main()

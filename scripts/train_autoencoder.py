"""Train the convolutional autoencoder on `fit`, report image and pixel AUROC / AP on the
official test split, with bootstrap intervals and cost measurements.

Usage:
    source scripts/env.sh
    .venv/bin/python scripts/train_autoencoder.py --category metal_nut     # configs/autoencoder.yaml

Writes results/<run>/autoencoder_<category>.json (committed) and, under artifacts/<run>/ (git-ignored),
the checkpoint and the test anomaly maps. <run> comes from the config (`run`) or --run. An existing
results file is never replaced without --overwrite.

Checkpoint rule (config `train.checkpoint`): `final` keeps the last epoch, so the calibration images play
no part in model selection (needed for conformal calibration); `best_calibration` keeps the epoch with the
lowest calibration MSE (the 2026-12-11 bottle baseline). Keys missing from an old config default to the
baseline behaviour (constant learning rate, best calibration epoch).

The test set is touched only after training and checkpoint selection are finished.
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
from inspection.evaluation.metrics import (  # noqa: E402
    bootstrap_image_metrics,
    bootstrap_indices,
    bootstrap_pixel_metrics,
    evaluate,
    metrics_from_counts,
    percentile_ci,
    pixel_histograms,
)
from inspection.evaluation.profiling import (  # noqa: E402
    file_mib,
    n_params,
    peak_mib,
    reset_peak,
    single_image_latency,
    sync,
)
from inspection.models.autoencoder import ConvAutoencoder, anomaly_map, image_score  # noqa: E402
from inspection.utils import get_device, run_outputs, seed_everything  # noqa: E402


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
    ap.add_argument("--category", help="MVTec AD category (default: the config's)")
    ap.add_argument("--run", help="output subfolder under results/ and artifacts/ (default: the config's)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    args = ap.parse_args()

    base = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    cfg = yaml.safe_load(Path(args.config).read_text())
    cat, run = args.category or cfg["category"], args.run or cfg["run"]
    cfg["category"] = cat
    size, tr = cfg["image_size"], cfg["train"]
    schedule, checkpoint = tr.get("lr_schedule", "constant"), tr.get("checkpoint", "best_calibration")
    if schedule not in ("constant", "cosine") or checkpoint not in ("final", "best_calibration"):
        raise SystemExit(f"Unknown lr_schedule {schedule!r} or checkpoint {checkpoint!r}")
    out = run_outputs(REPO, base, run, "autoencoder", cat, args.overwrite)
    seed_everything(base["seed"], deterministic=tr["deterministic"])
    device = get_device(base["compute"]["device"])

    root = REPO / base["paths"]["raw_data"]
    samples = read_manifest(REPO / base["paths"]["splits"] / f"{cat}.csv")
    workers = base["compute"]["num_workers"]
    fit, cal = (load_subset(root, samples, s, size, workers)["image"] for s in ("fit", "calibration"))
    print(f"{cat}: fit {tuple(fit.shape)}, calibration {tuple(cal.shape)}, device {device}, "
          f"lr schedule {schedule}, checkpoint {checkpoint}")

    model = ConvAutoencoder(tuple(cfg["model"]["channels"]), cfg["model"]["latent_channels"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["epochs"]) if schedule == "cosine" else None
    gen = torch.Generator().manual_seed(base["seed"])
    fit_gpu = fit.to(device)  # about 130 MB for 170 images
    reset_peak(device)

    history = {"train_mse": [], "calibration_mse": [], "lr": []}
    best = (float("inf"), -1, None)  # lowest calibration MSE: selection only if checkpoint == best_calibration
    t0 = time.perf_counter()
    for epoch in range(tr["epochs"]):
        model.train()
        history["lr"].append(opt.param_groups[0]["lr"])
        total = 0.0
        for idx in torch.randperm(len(fit_gpu), generator=gen).split(tr["batch_size"]):
            x = fit_gpu[idx.to(device)]
            loss = torch.nn.functional.mse_loss(model(x), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if sched is not None:
            sched.step()
        history["train_mse"].append(total / len(fit_gpu))
        history["calibration_mse"].append(val := mean_mse(model, cal, device))
        if val < best[0]:
            best = (val, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()} if checkpoint == "best_calibration" else None)
        if epoch % 25 == 0 or epoch == tr["epochs"] - 1:
            print(f"epoch {epoch:4d}  lr {history['lr'][-1]:.2e}  train {history['train_mse'][-1]:.6f}  calibration {val:.6f}")
    train_seconds = time.perf_counter() - t0
    peak_train = peak_mib(device)
    if checkpoint == "best_calibration":
        model.load_state_dict(best[2])
        ckpt_epoch = best[1]
    else:
        ckpt_epoch = tr["epochs"] - 1
    print(f"checkpoint: epoch index {ckpt_epoch} ({checkpoint}); lowest calibration MSE {best[0]:.6f} at epoch index {best[1]} "
          f"(monitoring); training {train_seconds:.0f} s")
    torch.save({"state_dict": model.state_dict(), "config": cfg, "epoch": ckpt_epoch, "category": cat}, out["model"])

    # --- Test: reporting only, nothing below feeds back into training or selection.
    test = load_subset(root, samples, "test", size, workers)
    sigma = cfg["score"]["blur_sigma"]
    reset_peak(device)
    sync(device)
    t1 = time.perf_counter()
    maps = score(model, test["image"], device, sigma)
    sync(device)
    ms_per_image = 1000 * (time.perf_counter() - t1) / len(maps)
    peak_b16 = peak_mib(device)
    cal_scores = image_score(score(model, cal, device, sigma)).numpy()
    reset_peak(device)
    latency = single_image_latency(lambda x: score(model, x, device, sigma), cal, device)
    peak_b1 = peak_mib(device)

    s_img, y_img = image_score(maps).numpy(), test["label"].numpy()
    metrics = evaluate(s_img, y_img, maps.numpy(), test["mask"].numpy(), test["defect_type"])
    idx = bootstrap_indices(y_img, 2000, seed=base["seed"])
    pos, neg = pixel_histograms(maps.numpy(), test["mask"].numpy())
    boot = {**bootstrap_image_metrics(s_img, y_img, idx), **bootstrap_pixel_metrics(pos, neg, idx)}
    binned = dict(zip(("pixel_auroc", "pixel_ap"), (round(float(v), 4) for v in metrics_from_counts(pos.sum(0), neg.sum(0)))))
    print(json.dumps(metrics, indent=2))
    torch.save({"maps": maps, "image_path": test["image_path"]}, out["maps"])

    out["results"].write_text(json.dumps({
        "category": cat,
        "method": "autoencoder",
        "run": run,
        "config": cfg,
        "seed": base["seed"],
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "n": {"fit": len(fit), "calibration": len(cal), "test": len(y_img), "test_defective": int(y_img.sum())},
        "eval_resolution": size,
        "test_metrics": metrics,
        "test_metrics_ci95": {k: percentile_ci(v) for k, v in boot.items()},
        "n_bootstrap": len(idx),
        "pixel_metrics_binned": binned,  # point values of the binned computation behind the pixel CIs
        "lr_schedule": schedule,
        "checkpoint": checkpoint,
        "checkpoint_epoch": ckpt_epoch,
        "lowest_calibration_epoch": best[1],
        "lowest_calibration_mse": round(best[0], 7),
        "calibration_image_score_quantiles": {
            q: round(float(np.quantile(cal_scores, float(q))), 6) for q in ("0.5", "0.9", "0.99", "1.0")
        },
        "train_seconds": round(train_seconds, 1),
        "inference_ms_per_image_batch16": round(ms_per_image, 2),
        "latency_batch1": latency,
        "peak_train_vram_mib": peak_train,
        "peak_infer_vram_mib": {"batch16": peak_b16, "batch1": peak_b1},
        "model_size": {"parameters": n_params(model), "checkpoint_mib": file_mib(out["model"])},
        "history": {k: [float(f"{v:.7g}") for v in vs] for k, vs in history.items()},
        "calibration_image_scores": [round(float(v), 6) for v in cal_scores],
        "test_image_scores": {p: round(float(v), 6) for p, v in zip(test["image_path"], s_img)},
    }, indent=1) + "\n")
    print(f"wrote {out['results'].relative_to(REPO)}, {out['model'].relative_to(REPO)}, {out['maps'].relative_to(REPO)}")


if __name__ == "__main__":
    main()

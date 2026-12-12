"""Load a trained detector from its saved artifacts and run it on images.

One code path for the app and the robustness study: images go in as ``[0, 1]`` tensors (the AE's input
range); each detector applies its own normalization. The calibration scores come from the same run's
results file, so p-values always use scores of the same model (for PatchCore, the same memory bank).
"""

from __future__ import annotations

import functools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from inspection.data import IMAGENET_MEAN, IMAGENET_STD
from inspection.decision import Policy, conformal_pvalues, decide
from inspection.models.autoencoder import ConvAutoencoder, anomaly_map, image_score
from inspection.models.patchcore import FeatureExtractor, PatchCore
from inspection.utils import get_device

REPO = Path(__file__).resolve().parents[2]
METHODS = ("autoencoder", "patchcore")
TRAIN_SCRIPT = {"autoencoder": "train_autoencoder.py", "patchcore": "train_patchcore.py"}


def preprocess(image: Image.Image, size: int = 256) -> torch.Tensor:
    """PIL image (any mode) -> ``(3, size, size)`` float in ``[0, 1]``; same steps as ``MVTecDataset``."""
    x = TF.to_tensor(image.convert("RGB"))
    return TF.resize(x, [size, size], InterpolationMode.BILINEAR, antialias=True).clamp_(0.0, 1.0)


@functools.lru_cache(maxsize=2)
def _extractor(weights: str, device: str) -> FeatureExtractor:
    return FeatureExtractor(weights).to(device)  # shared by the three PatchCore categories


@dataclass
class Detector:
    method: str
    category: str
    run: str
    image_size: int
    calibration_scores: list[float]
    device: torch.device
    _predict: object  # callable: (N, 3, H, W) in [0, 1] -> (N, 1, H, W) map on the CPU

    @torch.no_grad()
    def anomaly_map(self, images: torch.Tensor) -> torch.Tensor:
        """``(N, 3, S, S)`` images in ``[0, 1]`` -> ``(N, 1, S, S)`` anomaly maps on the CPU."""
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected (N, 3, {self.image_size}, {self.image_size}) images, got {tuple(images.shape)}")
        return self._predict(images)

    def score(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Anomaly maps and image scores (max of the map)."""
        maps = self.anomaly_map(images)
        return maps, image_score(maps)


def load_detector(method: str, category: str, run: str = "benchmark_v1", device: str = "auto", repo: Path = REPO) -> Detector:
    """Rebuild a detector from ``artifacts/<run>/<method>_<category>.pt`` and ``results/<run>/<method>_<category>.json``."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {METHODS}")
    art, res = repo / "artifacts" / run / f"{method}_{category}.pt", repo / "results" / run / f"{method}_{category}.json"
    for f in (art, res):
        if not f.is_file():
            raise FileNotFoundError(f"Missing {f.relative_to(repo)}. Create it with: "
                                    f".venv/bin/python scripts/{TRAIN_SCRIPT[method]} --category {category} --run {run}")
    dev = get_device(device)
    saved = torch.load(art, map_location="cpu", weights_only=True)
    cfg, sigma = saved["config"], saved["config"]["score"]["blur_sigma"]

    if method == "autoencoder":
        model = ConvAutoencoder(tuple(cfg["model"]["channels"]), cfg["model"]["latent_channels"])
        model.load_state_dict(saved["state_dict"])
        model.to(dev).eval()

        def predict(x):
            x = x.to(dev)
            return torch.cat([anomaly_map(b, model(b), sigma) for b in x.split(16)]).cpu()
    else:
        pc = PatchCore(_extractor(cfg["model"]["weights"], str(dev)), blur_sigma=sigma)
        pc.bank = saved["bank"].to(dev)

        def predict(x):
            return pc.anomaly_map(TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD))

    cal = json.loads(res.read_text())["calibration_image_scores"]
    return Detector(method, category, run, cfg["image_size"], cal, dev, predict)


def inspect(det: Detector, image: Image.Image, policy: Policy) -> dict:
    """Preprocess, score and decide one image, timing each stage (GPU work synchronized before reading the clock).

    Returns the preprocessed image ``(S, S, 3)``, its map ``(S, S)``, score, conformal p-value, decision and
    ``ms`` per stage. Decoding the file is not included (the caller opens the image).
    """
    sync = (lambda: torch.cuda.synchronize(det.device)) if det.device.type == "cuda" else (lambda: None)
    t0 = time.perf_counter()
    x = preprocess(image, det.image_size)[None]
    t1 = time.perf_counter()
    sync()
    maps, score = det.score(x)
    sync()
    t2 = time.perf_counter()
    p = float(conformal_pvalues(det.calibration_scores, score.numpy())[0])
    decision = str(decide([p], policy)[0])
    t3 = time.perf_counter()
    return {"image": x[0].permute(1, 2, 0).numpy(), "map": maps[0, 0].numpy(), "score": float(score[0]), "p": p,
            "decision": decision, "ms": {"preprocess": 1000 * (t1 - t0), "model": 1000 * (t2 - t1),
                                         "decision": 1000 * (t3 - t2), "total": 1000 * (t3 - t0)}}

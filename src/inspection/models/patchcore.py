"""PatchCore-style anomaly detection: a memory bank of normal patch features.

Idea (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022):
describe every image patch with frozen ImageNet features, store the patches of normal
images, and score a test patch by its distance to the nearest stored patch.

Kept from the paper: WideResNet-50-2 layer2 + layer3 features, 3x3 local averaging,
greedy k-center coreset on a random projection, nearest-neighbour patch distance,
bilinear upsampling and Gaussian smoothing (sigma 4) of the patch-score map.
Simplified, hence "PatchCore-style": no per-layer projection to 1024 dims (features
stay 1536-d), no neighbourhood re-weighting of the image score, and the image score
is the max of the smoothed map, the same rule as the autoencoder so that the
comparison isolates the representation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from inspection.models.autoencoder import gaussian_smooth


class FeatureExtractor(nn.Module):
    """Frozen WideResNet-50-2: locally averaged layer2 + layer3 features per patch.

    Input ``(B, 3, H, W)`` standardized with ImageNet statistics; output
    ``(B, 1536, H/8, W/8)`` (512 channels from layer2, 1024 from layer3 upsampled).
    """

    def __init__(self, weights: str | None = "IMAGENET1K_V1"):
        super().__init__()
        net = torchvision.models.wide_resnet50_2(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> FeatureExtractor:
        return super().train(False)  # always frozen: BatchNorm must keep its ImageNet statistics

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        # 3x3 average: each patch also sees its neighbours (a larger receptive field, still local)
        f2, f3 = (F.avg_pool2d(f, 3, stride=1, padding=1, count_include_pad=False) for f in (f2, f3))
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


def greedy_coreset(x: torch.Tensor, n: int, proj_dim: int | None = 128, seed: int = 0) -> torch.Tensor:
    """Indices of ``n`` rows of ``x`` chosen by greedy k-center selection.

    Each step adds the row farthest from everything already selected, so the subset
    covers the whole feature distribution, rare normal patches included. Distances are
    computed on a random Gaussian projection to ``proj_dim`` dimensions, as in the paper.
    """
    if n >= len(x):
        return torch.arange(len(x), device=x.device)
    g = torch.Generator(device=x.device).manual_seed(seed)
    z = x
    if proj_dim is not None and proj_dim < x.shape[1]:
        z = x @ torch.randn(x.shape[1], proj_dim, generator=g, device=x.device, dtype=x.dtype)
    sel = torch.empty(n, dtype=torch.long, device=x.device)
    sel[0] = torch.randint(len(x), (1,), generator=g, device=x.device)
    dist = torch.linalg.vector_norm(z - z[sel[0]], dim=1)  # distance to the selected set
    for k in range(1, n):
        sel[k] = dist.argmax()
        dist = torch.minimum(dist, torch.linalg.vector_norm(z - z[sel[k]], dim=1))
    return sel


def nn_distance(queries: torch.Tensor, bank: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Euclidean distance from each query row to its nearest row of ``bank``."""
    # Centring both sides leaves distances unchanged but shrinks the norms, and with them the
    # float32 cancellation error of cdist's matrix-product formula (about 1e-3 of the norm).
    mu = bank.mean(dim=0)
    bank = bank - mu
    return torch.cat([torch.cdist(q - mu, bank).amin(dim=1) for q in queries.split(chunk)])


def flatten_patches(feats: torch.Tensor) -> torch.Tensor:
    """``(B, C, h, w)`` -> ``(B * h * w, C)``."""
    return feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])


class PatchCore:
    """Memory bank of normal patches; anomaly map = nearest-neighbour distance per patch."""

    def __init__(
        self,
        extractor: FeatureExtractor,
        coreset_ratio: float = 0.1,
        proj_dim: int | None = 128,
        blur_sigma: float = 4.0,
        seed: int = 0,
    ):
        self.extractor = extractor
        self.coreset_ratio, self.proj_dim, self.blur_sigma, self.seed = coreset_ratio, proj_dim, blur_sigma, seed
        self.bank: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return next(self.extractor.parameters()).device

    def features(self, images: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
        """Patch features ``(N, C, h, w)`` on the extractor's device."""
        return torch.cat([self.extractor(x.to(self.device)) for x in images.split(batch_size)])

    def fit(self, images: torch.Tensor, batch_size: int = 16) -> PatchCore:
        """Build the memory bank from normal images (ImageNet-standardized ``(N, 3, H, W)``)."""
        patches = flatten_patches(self.features(images, batch_size))
        n = max(1, round(self.coreset_ratio * len(patches)))
        self.bank = patches[greedy_coreset(patches, n, self.proj_dim, self.seed)].contiguous()
        return self

    @torch.no_grad()
    def anomaly_map(self, images: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
        """``(N, 1, H, W)`` maps on the CPU, at the input resolution."""
        if self.bank is None:
            raise RuntimeError("Call fit() or set .bank before scoring")
        maps = []
        for x in images.split(batch_size):
            f = self.extractor(x.to(self.device))
            d = nn_distance(flatten_patches(f), self.bank).reshape(len(x), 1, *f.shape[-2:])
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
            maps.append(gaussian_smooth(d, self.blur_sigma).cpu())
        return torch.cat(maps)

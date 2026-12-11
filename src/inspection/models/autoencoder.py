"""Convolutional autoencoder baseline and its anomaly scores.

Trained on normal images only to reconstruct them. At test time, regions the
model cannot reconstruct (high squared error) are flagged as anomalous.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torchvision.transforms import functional as TF


class ConvAutoencoder(nn.Module):
    """Strided-conv encoder, transposed-conv decoder, sigmoid output in [0, 1].

    Each stage halves (encoder) or doubles (decoder) the resolution, so the input
    side must be divisible by 2 ** len(channels). With the defaults, 256x256x3
    is compressed to an 8x8x32 code (2,048 values, 96x fewer than the input).
    """

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 128, 128), latent_channels: int = 32):
        super().__init__()
        enc: list[nn.Module] = []
        c_in = 3
        for c in channels:
            enc += [nn.Conv2d(c_in, c, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
            c_in = c
        enc.append(nn.Conv2d(c_in, latent_channels, 1))  # bottleneck: the information limit
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = [nn.Conv2d(latent_channels, c_in, 1), nn.LeakyReLU(0.2)]
        outs = list(reversed(channels[:-1])) + [3]
        for c in outs:
            dec += [nn.ConvTranspose2d(c_in, c, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
            c_in = c
        dec[-1] = nn.Sigmoid()  # images are in [0, 1]
        self.decoder = nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def anomaly_map(x: torch.Tensor, recon: torch.Tensor, blur_sigma: float = 0.0) -> torch.Tensor:
    """Per-pixel squared error averaged over channels, optionally Gaussian-smoothed.

    ``(B, 3, H, W)`` inputs give a ``(B, 1, H, W)`` map.
    """
    return gaussian_smooth((x - recon).pow(2).mean(dim=1, keepdim=True), blur_sigma)


def gaussian_smooth(amap: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of ``(B, 1, H, W)`` maps; ``sigma <= 0`` returns the input. Shared by all models."""
    if sigma <= 0:
        return amap
    k = 2 * math.ceil(4 * sigma) + 1  # covers +-4 sigma
    return TF.gaussian_blur(amap, [k, k], [sigma, sigma])


def image_score(amap: torch.Tensor) -> torch.Tensor:
    """Image anomaly score: the maximum of the (smoothed) map, shape ``(B,)``."""
    return amap.amax(dim=(1, 2, 3))

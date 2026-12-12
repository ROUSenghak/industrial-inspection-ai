"""Acquisition perturbations for the robustness study (E2).

Each one acts on a batch of ``[0, 1]`` images ``(N, 3, H, W)`` and, for geometric changes, moves the masks
``(N, 1, H, W)`` with the same transform (nearest interpolation, so they stay binary).

Rotation and shift reflect-pad the image first and crop back afterwards, so no artificial constant-colour
border appears (a detector would rightly flag a black wedge). Reflection is itself an assumption: the true
content outside the frame is unknown. With 32 px of padding, a 5° rotation or 8 px shift of a 256 px image
never reaches past the padded margin.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from inspection.models.autoencoder import gaussian_smooth

KINDS = ("brightness", "contrast", "blur", "rotate", "shift", "noise")
PAD = 32


def _geometric(x: torch.Tensor, angle: float, shift: int, mode: InterpolationMode) -> torch.Tensor:
    h, w = x.shape[-2:]
    p = F.pad(x, (PAD, PAD, PAD, PAD), mode="reflect")
    p = TF.affine(p, angle=angle, translate=[shift, shift], scale=1.0, shear=[0.0], interpolation=mode)
    return p[..., PAD:PAD + h, PAD:PAD + w]


def perturb(images: torch.Tensor, masks: torch.Tensor, kind: str, level: float, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return perturbed ``(images, masks)``. Photometric kinds leave the masks unchanged."""
    if kind == "brightness":
        return TF.adjust_brightness(images, level), masks
    if kind == "contrast":
        return TF.adjust_contrast(images, level), masks
    if kind == "blur":
        return gaussian_smooth(images, level), masks
    if kind == "noise":
        g = torch.Generator().manual_seed(seed)
        return (images + level * torch.randn(images.shape, generator=g)).clamp(0.0, 1.0), masks
    if kind in ("rotate", "shift"):
        angle, shift = (float(level), 0) if kind == "rotate" else (0.0, int(level))
        out = _geometric(images, angle, shift, InterpolationMode.BILINEAR).clamp(0.0, 1.0)
        return out, (_geometric(masks, angle, shift, InterpolationMode.NEAREST) > 0.5).float()
    raise ValueError(f"Unknown perturbation {kind!r}; choose one of {KINDS}")

"""MVTec AD indexing, the fit/calibration split, and a PyTorch dataset.

Data protocol (see PROJECT_PLAN.md, section 3):

* ``train/good`` (normal only) is split once, with a fixed seed, into
  ``fit`` (models are fitted on it) and ``calibration`` (validation loss and
  thresholds). Both subsets contain normal images only.
* The official ``test`` split (normal and defective images plus masks) is kept
  as is and used only for final reporting.

The split is stored in a small CSV *manifest* (paths and labels only, no image
data) under ``data/processed/splits/<category>.csv``. That file is committed so
every phase and every session uses exactly the same images.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

Subset = Literal["fit", "calibration", "test"]
SUBSETS: tuple[str, ...] = ("fit", "calibration", "test")
GOOD = "good"

# Channel statistics of ImageNet, used by every torchvision pretrained backbone.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MANIFEST_COLUMNS = ("image_path", "subset", "label", "defect_type", "mask_path")


@dataclass(frozen=True)
class Sample:
    """One image of the dataset.

    Paths are relative to the dataset root (``data/raw/mvtec_ad``) so the
    manifest does not depend on where the repository is checked out.
    ``label`` is 0 for normal, 1 for defective. ``mask_path`` is ``None`` for
    normal images (their ground truth is an all-zero mask).
    """

    image_path: str
    subset: str
    label: int
    defect_type: str
    mask_path: str | None


def index_category(root: str | Path, category: str) -> tuple[list[Sample], list[Sample]]:
    """Scan one category folder and return ``(train_samples, test_samples)``.

    Train samples get the provisional subset ``"train"`` until the split is
    made. Checks the layout invariants the rest of the project relies on:
    train contains only ``good``; every defective test image has exactly one
    mask; normal test images have none.
    """
    root = Path(root)
    cat_dir = root / category
    if not cat_dir.is_dir():
        raise FileNotFoundError(f"Category folder not found: {cat_dir}")

    train_dirs = sorted(p.name for p in (cat_dir / "train").iterdir() if p.is_dir())
    if train_dirs != [GOOD]:
        raise ValueError(f"{category}: train/ should only contain 'good', found {train_dirs}")

    train = [
        Sample(_rel(p, root), "train", 0, GOOD, None)
        for p in sorted((cat_dir / "train" / GOOD).glob("*.png"))
    ]

    test: list[Sample] = []
    for defect_dir in sorted(p for p in (cat_dir / "test").iterdir() if p.is_dir()):
        defect = defect_dir.name
        for img in sorted(defect_dir.glob("*.png")):
            if defect == GOOD:
                test.append(Sample(_rel(img, root), "test", 0, GOOD, None))
                continue
            mask = cat_dir / "ground_truth" / defect / f"{img.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(f"Missing mask for {img}: expected {mask}")
            test.append(Sample(_rel(img, root), "test", 1, defect, _rel(mask, root)))

    if not train or not test:
        raise ValueError(f"{category}: empty train ({len(train)}) or test ({len(test)}) split")
    return train, test


def split_fit_calibration(
    train: list[Sample], calibration_fraction: float, seed: int
) -> list[Sample]:
    """Assign each normal training image to ``fit`` or ``calibration``.

    Uses its own ``numpy.random.Generator(seed)`` over the *sorted* paths, so
    the result depends only on (file list, fraction, seed), not on global RNG
    state or filesystem ordering.
    """
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError(f"calibration_fraction must be in (0, 1), got {calibration_fraction}")
    if any(s.label != 0 for s in train):
        raise ValueError("Only normal images may be split into fit/calibration")

    ordered = sorted(train, key=lambda s: s.image_path)
    n_cal = round(len(ordered) * calibration_fraction)
    if not 0 < n_cal < len(ordered):
        raise ValueError(f"Split of {len(ordered)} images leaves an empty subset")

    perm = np.random.default_rng(seed).permutation(len(ordered))
    cal_idx = set(perm[:n_cal].tolist())
    return [
        Sample(s.image_path, "calibration" if i in cal_idx else "fit", 0, GOOD, None)
        for i, s in enumerate(ordered)
    ]


def build_manifest(
    root: str | Path, category: str, calibration_fraction: float, seed: int
) -> list[Sample]:
    """Index a category and return all samples with their final subset."""
    train, test = index_category(root, category)
    return split_fit_calibration(train, calibration_fraction, seed) + test


def write_manifest(samples: list[Sample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for s in samples:
            writer.writerow([s.image_path, s.subset, s.label, s.defect_type, s.mask_path or ""])


def read_manifest(path: str | Path) -> list[Sample]:
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError(f"Unexpected manifest columns in {path}: {reader.fieldnames}")
        samples = [
            Sample(
                r["image_path"], r["subset"], int(r["label"]), r["defect_type"], r["mask_path"] or None
            )
            for r in reader
        ]
    check_manifest(samples)
    return samples


def check_manifest(samples: list[Sample]) -> None:
    """Raise if the manifest violates the data protocol.

    * every image appears exactly once;
    * subsets are known, and fit/calibration contain only normal images
      from ``train/`` (no test image can leak into fitting or calibration);
    * labels, defect types and masks are consistent.
    """
    paths = [s.image_path for s in samples]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate image paths in manifest")
    for s in samples:
        if s.subset not in SUBSETS:
            raise ValueError(f"Unknown subset {s.subset!r} for {s.image_path}")
        in_train_dir = "/train/" in f"/{s.image_path}"
        if s.subset in ("fit", "calibration"):
            if not in_train_dir or s.label != 0:
                raise ValueError(f"Leakage: {s.image_path} cannot be in {s.subset}")
        elif in_train_dir:
            raise ValueError(f"{s.image_path} is a training image but is marked test")
        if (s.label == 1) != (s.mask_path is not None) or (s.label == 0) != (s.defect_type == GOOD):
            raise ValueError(f"Inconsistent label/defect/mask for {s.image_path}")


class MVTecDataset(Dataset):
    """Images (and masks) of one manifest subset, resized to a square size.

    Each item is a dict:

    * ``image``: float tensor ``(3, H, W)``. Values in ``[0, 1]``, or
      standardized with the given ``mean``/``std`` (e.g. ImageNet statistics
      for pretrained backbones).
    * ``mask``: float tensor ``(1, H, W)`` with values in ``{0, 1}``. All zeros
      for normal images.
    * ``label`` (int), ``defect_type`` (str), ``image_path`` (str).

    Images are resized with bilinear interpolation and antialiasing. Masks use
    nearest-neighbour interpolation so they stay binary. No crop is applied by
    default: a centre crop could cut off defects near the border.
    """

    def __init__(
        self,
        root: str | Path,
        samples: list[Sample],
        subset: str,
        image_size: int = 256,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
    ) -> None:
        if subset not in SUBSETS:
            raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
        if (mean is None) != (std is None):
            raise ValueError("Give both mean and std, or neither")
        self.root = Path(root)
        self.samples = [s for s in samples if s.subset == subset]
        if not self.samples:
            raise ValueError(f"No samples in subset {subset!r}")
        self.subset = subset
        self.image_size = image_size
        self.mean, self.std = mean, std

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        size = [self.image_size, self.image_size]

        with Image.open(self.root / s.image_path) as im:
            image = TF.to_tensor(im.convert("RGB"))  # (3, H, W), float in [0, 1]
        image = TF.resize(image, size, InterpolationMode.BILINEAR, antialias=True).clamp_(0.0, 1.0)
        if self.mean is not None:
            image = TF.normalize(image, self.mean, self.std)

        if s.mask_path is None:
            mask = torch.zeros(1, *size)
        else:
            with Image.open(self.root / s.mask_path) as m:
                mask = TF.to_tensor(m.convert("L"))  # (1, H, W), {0, 1}
            mask = (TF.resize(mask, size, InterpolationMode.NEAREST) > 0.5).float()

        return {
            "image": image,
            "mask": mask,
            "label": s.label,
            "defect_type": s.defect_type,
            "image_path": s.image_path,
        }


def load_subset(
    root: str | Path,
    samples: list[Sample],
    subset: str,
    image_size: int = 256,
    num_workers: int = 0,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
) -> dict:
    """Decode and resize a whole subset once into tensors (PNG decoding dominates loading time).

    Returns ``image`` ``(N, 3, H, W)``, ``mask`` ``(N, 1, H, W)``, ``label`` ``(N,)``,
    ``defect_type`` and ``image_path`` lists, in manifest order.
    """
    from torch.utils.data import DataLoader

    ds = MVTecDataset(root, samples, subset, image_size, mean, std)
    batches = list(DataLoader(ds, batch_size=32, num_workers=num_workers))
    return {
        "image": torch.cat([b["image"] for b in batches]),
        "mask": torch.cat([b["mask"] for b in batches]),
        "label": torch.cat([b["label"] for b in batches]),
        "defect_type": [d for b in batches for d in b["defect_type"]],
        "image_path": [p for b in batches for p in b["image_path"]],
    }


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()

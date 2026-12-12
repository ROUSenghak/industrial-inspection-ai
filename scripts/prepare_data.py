"""Download one MVTec AD category (optional) and write its split manifest.

Usage:
    .venv/bin/python scripts/prepare_data.py --category bottle --download
    .venv/bin/python scripts/prepare_data.py --category bottle      # data already extracted

The archive is fetched from MVTec's dataset host. The official page
(https://www.mvtec.com/research-teaching/datasets/mvtec-ad) asks users to fill in a
form first. The data is licensed CC BY-NC-SA 4.0: non-commercial use only, never
redistribute raw images publicly.

The manifest (data/processed/splits/<category>.csv) is a deterministic function of
the file list, the calibration fraction and the seed in configs/default.yaml.
Re-running this script reproduces it exactly; it refuses to overwrite a manifest
that differs unless --force is given.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from inspection.data import build_manifest, read_manifest, write_manifest  # noqa: E402

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
# SHA-256 of the archives as downloaded on 2026-12-11 (recorded by this project;
# MVTec does not publish checksums). A mismatch means the file changed or is corrupt.
SHA256 = {
    "bottle": "726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3",
    # recorded on 2026-12-12
    "metal_nut": "86e3c8e163ceb19146ad3ddc408e85cc34ae02e0da430e07a73bac6bbb48532a",
    "transistor": "146b2166c35a1d0cf37ded091366ac01a50338b4ac704632f1239890eaca4449",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(category: str, raw_dir: Path) -> None:
    archive = raw_dir / "archives" / f"{category}.tar.xz"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/{category}.tar.xz"
        print(f"Downloading {url}")
        tmp = archive.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r, tmp.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(archive)
    digest = sha256(archive)
    expected = SHA256.get(category)
    if expected is None:
        print(f"WARNING: no recorded checksum for {category}; got {digest}. Add it to SHA256.")
    elif digest != expected:
        raise SystemExit(f"Checksum mismatch for {archive}: {digest} != {expected}")
    else:
        print(f"Checksum OK ({digest[:12]}...)")

    if (raw_dir / "mvtec_ad" / category).is_dir():
        print(f"Already extracted: {raw_dir / 'mvtec_ad' / category}")
        return
    print("Extracting...")
    with tarfile.open(archive, "r:xz") as tar:
        # filter="data" rejects absolute paths, '..', links outside the target, devices.
        tar.extractall(raw_dir / "mvtec_ad", filter="data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", required=True)
    parser.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    parser.add_argument("--download", action="store_true", help="download and extract if missing")
    parser.add_argument("--force", action="store_true", help="overwrite a differing manifest")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    raw_root = REPO / cfg["paths"]["raw_data"]  # data/raw/mvtec_ad
    if args.download:
        download(args.category, raw_root.parent)

    samples = build_manifest(
        raw_root, args.category, cfg["dataset"]["calibration_fraction"], cfg["seed"]
    )
    out = REPO / cfg["paths"]["splits"] / f"{args.category}.csv"
    if out.exists() and read_manifest(out) != samples and not args.force:
        raise SystemExit(
            f"{out} exists and differs from the regenerated split. "
            "Changing it invalidates earlier results; use --force only if that is intended."
        )
    write_manifest(samples, out)

    counts = Counter((s.subset, s.defect_type) for s in samples)
    print(f"Wrote {out.relative_to(REPO)} ({len(samples)} images)")
    for (subset, defect), n in sorted(counts.items()):
        print(f"  {subset:<12} {defect:<15} {n:>4}")


if __name__ == "__main__":
    main()

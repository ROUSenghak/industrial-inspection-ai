#!/usr/bin/env python
"""Environment diagnostic for the inspection project.

Standard library only (PyTorch is inspected if importable), so it also works in
a fresh container before the venv is rebuilt.

Security: environment variables that may hold credentials are reported as
"set"/"unset" only. Their values are never printed or written.

Usage:
    python scripts/env_diagnostic.py                 # human-readable report
    python scripts/env_diagnostic.py --network       # also probe remote hosts
    python scripts/env_diagnostic.py --json out.json # also save as JSON
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Variable names only; their values are never read into the report.
CREDENTIAL_VARS = [
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_S3_ENDPOINT",
    "AWS_WORKING_DIRECTORY_PATH",
    "VAULT_TOKEN",
    "GIT_PERSONAL_ACCESS_TOKEN",
    "HF_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
]
# Non-secret path settings whose values are useful to see.
PATH_VARS = ["UV_CACHE_DIR", "HF_HOME", "TORCH_HOME", "INSPECTION_VENV", "VIRTUAL_ENV"]

NETWORK_TARGETS = {
    "pypi": "https://pypi.org/simple/",
    "pytorch_wheels": "https://download.pytorch.org/whl/",
    "huggingface": "https://huggingface.co",
    "github": "https://github.com",
    "mvtec_dataset_page": "https://www.mvtec.com/research-teaching/datasets/mvtec-ad",
}


def _run(cmd: list[str], timeout: float = 15) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def system_info() -> dict[str, Any]:
    os_release = _read("/etc/os-release") or ""
    pretty = next((ln.split("=", 1)[1].strip('"') for ln in os_release.splitlines()
                   if ln.startswith("PRETTY_NAME=")), platform.platform())
    return {"os": pretty, "kernel": platform.release(), "machine": platform.machine()}


def python_info() -> dict[str, Any]:
    return {
        "version": platform.python_version(),
        "executable": sys.executable,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "prefix": sys.prefix,
    }


def resources() -> dict[str, Any]:
    """Container limits (cgroup v2) matter more than host totals on Kubernetes."""
    info: dict[str, Any] = {"host_cpu_count": os.cpu_count()}
    cpu_max = _read("/sys/fs/cgroup/cpu.max")
    if cpu_max and not cpu_max.startswith("max"):
        quota, period = cpu_max.split()
        info["container_cpu_limit"] = int(quota) / int(period)
    mem_max = _read("/sys/fs/cgroup/memory.max")
    if mem_max and mem_max != "max":
        info["container_memory_limit_gib"] = round(int(mem_max) / 2**30, 2)
    # memory.current includes reclaimable file cache; "anon" is what processes really hold.
    stat = _read("/sys/fs/cgroup/memory.stat") or ""
    for line in stat.splitlines():
        key, _, val = line.partition(" ")
        if key == "anon":
            info["container_memory_process_gib"] = round(int(val) / 2**30, 2)
        elif key == "file":
            info["container_memory_file_cache_gib"] = round(int(val) / 2**30, 2)
    disks = {}
    for label, path in {"project_volume": PROJECT_DIR, "home": Path.home()}.items():
        try:
            du = shutil.disk_usage(path)
            disks[label] = {"path": str(path), "total_gib": round(du.total / 2**30, 1),
                            "free_gib": round(du.free / 2**30, 1)}
        except OSError:
            pass
    info["disks"] = disks
    return info


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"nvidia_smi": shutil.which("nvidia-smi") is not None}
    if info["nvidia_smi"]:
        q = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                  "--format=csv,noheader,nounits"])
        if q:
            info["gpus"] = []
            for line in q.splitlines():
                name, total, used, driver = (s.strip() for s in line.split(","))
                info["gpus"].append({"name": name, "memory_total_mib": int(total),
                                     "memory_used_mib": int(used), "driver": driver})
        header = _run(["nvidia-smi"]) or ""
        for token in ("CUDA Version:", "CUDA UMD Version:"):
            if token in header:
                info["driver_max_cuda"] = header.split(token)[1].split()[0]
    return info


def torch_info() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"installed": False}
    info: dict[str, Any] = {
        "installed": True,
        "version": torch.__version__,
        "built_with_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except ImportError:
        info["torchvision"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info["device"] = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_total_gib": round(total / 2**30, 2),
            "vram_free_gib": round(free / 2**30, 2),
            "bf16_supported": torch.cuda.is_bf16_supported(),
        }
        info["arch_list"] = torch.cuda.get_arch_list()
    return info


def git_info() -> dict[str, Any]:
    info: dict[str, Any] = {"git": _run(["git", "--version"])}
    inside = _run(["git", "-C", str(PROJECT_DIR), "rev-parse", "--is-inside-work-tree"])
    info["project_is_repo"] = inside == "true"
    if info["project_is_repo"]:
        info["branch"] = _run(["git", "-C", str(PROJECT_DIR), "branch", "--show-current"])
        status = _run(["git", "-C", str(PROJECT_DIR), "status", "--porcelain"])
        info["uncommitted_changes"] = len(status.splitlines()) if status else 0
    # Whether an identity is configured (values not shown).
    info["identity_configured"] = bool(_run(["git", "-C", str(PROJECT_DIR), "config", "user.email"]))
    return info


def env_vars() -> dict[str, Any]:
    return {
        "credentials_present": {k: ("set" if os.environ.get(k) else "unset") for k in CREDENTIAL_VARS},
        "paths": {k: os.environ.get(k) for k in PATH_VARS},
    }


def network(timeout: float = 8) -> dict[str, Any]:
    results = {}
    for name, url in NETWORK_TARGETS.items():
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "env-diagnostic"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                results[name] = r.status
        except urllib.error.HTTPError as e:  # reachable, but answered with an error code
            results[name] = e.code
        except (urllib.error.URLError, OSError) as e:
            results[name] = f"unreachable ({type(e).__name__})"
    return results


def collect(with_network: bool) -> dict[str, Any]:
    report = {
        "system": system_info(),
        "python": python_info(),
        "resources": resources(),
        "gpu": gpu_info(),
        "torch": torch_info(),
        "git": git_info(),
        "env": env_vars(),
    }
    if with_network:
        report["network"] = network()
    return report


def warnings_for(r: dict[str, Any]) -> list[str]:
    w = []
    t = r["torch"]
    if not t.get("installed"):
        w.append("PyTorch not importable from this interpreter (run scripts/setup_env.sh, then use .venv).")
    elif r["gpu"].get("gpus") and not t.get("cuda_available"):
        w.append("GPU visible to nvidia-smi but torch.cuda.is_available() is False: CUDA build mismatch?")
    free = r["resources"].get("disks", {}).get("project_volume", {}).get("free_gib")
    if free is not None and free < 3:
        w.append(f"Only {free} GiB free on the persistent project volume.")
    if (r["env"]["paths"].get("UV_CACHE_DIR") or "").startswith(str(Path.home() / "work")):
        w.append("UV_CACHE_DIR is on the small persistent volume: `source scripts/env.sh` first.")
    if r["env"]["credentials_present"]["AWS_SESSION_TOKEN"] == "set" and \
            r["env"]["credentials_present"]["AWS_WORKING_DIRECTORY_PATH"] == "unset":
        w.append("S3 credentials present but no bucket path configured (AWS_WORKING_DIRECTORY_PATH empty).")
    return w


def print_report(r: dict[str, Any]) -> None:
    def section(title: str, d: dict[str, Any], indent: int = 2) -> None:
        print(f"\n[{title}]")
        for k, v in d.items():
            if isinstance(v, dict):
                print(" " * indent + f"{k}:")
                for k2, v2 in v.items():
                    print(" " * (indent + 2) + f"{k2}: {v2}")
            else:
                print(" " * indent + f"{k}: {v}")

    for key in r:
        section(key.upper(), r[key])
    w = warnings_for(r)
    print("\n[WARNINGS]")
    print("\n".join(f"  - {x}" for x in w) if w else "  none")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", action="store_true", help="probe package/model/dataset hosts")
    ap.add_argument("--json", type=Path, help="also write the report to this JSON file")
    args = ap.parse_args()
    report = collect(with_network=args.network)
    print_report(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({**report, "warnings": warnings_for(report)}, indent=2))
        print(f"\nJSON written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""End-to-end tests of the Phase 0 scripts (run as subprocesses, like a user would)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _run(script: str, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / script), *args],
                          capture_output=True, text=True, timeout=300, env=env)


def test_diagnostic_never_prints_credential_values(tmp_path: Path) -> None:
    """Inject fake secrets and check they appear neither on stdout nor in the JSON."""
    fake = {
        "AWS_SECRET_ACCESS_KEY": "FAKE-SECRET-aws-123456",
        "AWS_SESSION_TOKEN": "FAKE-SECRET-session-abcdef",
        "VAULT_TOKEN": "FAKE-SECRET-vault-xyz",
        "GIT_PERSONAL_ACCESS_TOKEN": "FAKE-SECRET-git-987",
        "HF_TOKEN": "FAKE-SECRET-hf-555",
    }
    out_json = tmp_path / "diag.json"
    proc = _run("env_diagnostic.py", "--json", str(out_json), env={**os.environ, **fake})
    assert proc.returncode == 0, proc.stderr
    written = out_json.read_text()
    for value in fake.values():
        assert value not in proc.stdout
        assert value not in proc.stderr
        assert value not in written
    report = json.loads(written)
    assert report["env"]["credentials_present"]["HF_TOKEN"] == "set"


def test_diagnostic_reports_torch() -> None:
    proc = _run("env_diagnostic.py")
    assert proc.returncode == 0, proc.stderr
    assert torch.__version__ in proc.stdout


def test_smoke_test_cpu(tmp_path: Path) -> None:
    out_json = tmp_path / "smoke.json"
    proc = _run("torch_smoke_test.py", "--cpu-only", "--json", str(out_json))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(out_json.read_text())["all_passed"] is True


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_smoke_test_gpu(tmp_path: Path) -> None:
    out_json = tmp_path / "smoke.json"
    proc = _run("torch_smoke_test.py", "--json", str(out_json))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out_json.read_text())
    assert "cuda" in report["devices"]
    assert report["all_passed"] is True

"""Tests for reproducibility and device helpers."""

import pytest
import torch

from inspection.utils import get_device, seed_everything


def test_seed_everything_makes_random_draws_identical() -> None:
    seed_everything(42)
    a = (torch.rand(5), torch.nn.Linear(4, 4).weight.detach().clone())
    seed_everything(42)
    b = (torch.rand(5), torch.nn.Linear(4, 4).weight.detach().clone())
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])


def test_different_seeds_give_different_draws() -> None:
    seed_everything(1)
    a = torch.rand(5)
    seed_everything(2)
    assert not torch.equal(a, torch.rand(5))


def test_get_device_cpu() -> None:
    assert get_device("cpu").type == "cpu"


def test_get_device_auto_matches_availability() -> None:
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert get_device("auto").type == expected


def test_get_device_rejects_unknown() -> None:
    with pytest.raises(ValueError):
        get_device("tpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="only meaningful without a GPU")
def test_get_device_cuda_raises_without_gpu() -> None:
    with pytest.raises(RuntimeError):
        get_device("cuda")


def test_run_outputs_refuses_to_overwrite(tmp_path) -> None:
    from inspection.utils import run_outputs

    base = {"paths": {"results": "results", "artifacts": "artifacts"}}
    p = run_outputs(tmp_path, base, "r1", "autoencoder", "bottle")
    assert p["results"] == tmp_path / "results" / "r1" / "autoencoder_bottle.json"
    p["results"].write_text("{}")
    with pytest.raises(FileExistsError):
        run_outputs(tmp_path, base, "r1", "autoencoder", "bottle")
    assert run_outputs(tmp_path, base, "r1", "autoencoder", "bottle", overwrite=True)["maps"].name == "maps_autoencoder_bottle.pt"

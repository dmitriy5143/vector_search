"""Numerical, implementation and saved-artifact checks for the native scans."""

import platform
import shutil

import pytest
import torch

from src.effdl import native_bench
from src.effdl.native_scan import accelerate
from src.effdl.train import load, make

cpu_available = platform.system() in ("Darwin", "Linux") and (
    shutil.which("clang++") or shutil.which("g++")
)
devices = [
    pytest.param(
        "cpu", marks=pytest.mark.skipif(not cpu_available, reason="Clang or GCC required")
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal required"),
    ),
]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("arch", ["gated_deltanet", "hybrid"])
@torch.inference_mode()
def test_native_matches_trained_model(device, arch):
    torch.manual_seed(941)
    torch.set_num_threads(2)
    original = load(arch, 43).to(device)
    fast = accelerate(original)
    for size in (1, 3, 4, 5, 63, 64, 65, 127, 128, 129, 256):
        x = torch.randn(2, size, 392).to(device)
        x[0, :2] = 0
        y = fast(x)
        assert y.isfinite().all()
        torch.testing.assert_close(y, original(x), rtol=3e-4, atol=2e-4)
        torch.testing.assert_close(y[1:], fast(x[1:]), rtol=3e-4, atol=2e-4)
        if size > 4:
            x[:, 3:] = 0
            torch.testing.assert_close(y[:, :3], fast(x)[:, :3], rtol=3e-4, atol=2e-4)


@pytest.mark.skipif(not cpu_available, reason="Clang or GCC required")
def test_snapshot_rejects_training_or_bad_weights():
    m = make("gated_deltanet").eval()
    f = accelerate(m)
    with pytest.raises(RuntimeError):
        f(torch.ones(1, 2, 392))
    with pytest.raises(ValueError):
        accelerate(make("linear_attn"))
    with pytest.raises(ValueError):
        accelerate(m.double())
    with torch.no_grad(), pytest.raises(ValueError):
        f[1].mixer.kernels = f[1].mixer.kernels[:2]
        f(torch.ones(1, 2, 392))


def test_native_timings_and_sources():
    native_bench.verify()

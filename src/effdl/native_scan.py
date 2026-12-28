"""Specialized GDN inference for CPU and Apple GPUs. Build explicitly, no JIT or downloads on import."""

import copy
import ctypes
import functools
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import linear

from .model import Mixer

SOURCE = Path(__file__).with_name("cpu_scan.cpp")
FLAGS = ("-O3", "-std=c++17", "-fno-math-errno", "-ffp-contract=fast", "-fPIC", "-shared")


@functools.lru_cache(maxsize=1)
def compile_scan():
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None or platform.system() not in ("Darwin", "Linux"):
        raise RuntimeError("CPU scan needs macOS/Linux and clang++ or g++")
    with tempfile.TemporaryDirectory(prefix="effdl-scan-") as tmp:
        target = Path(tmp) / "scan.so"
        subprocess.run([compiler, *FLAGS, str(SOURCE), "-o", str(target)], check=True)
        op = ctypes.CDLL(str(target)).effdl_scan
        op.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 2
        op.restype = None
        return op


@functools.lru_cache(maxsize=1)
def compile_metal():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("The Metal scan needs MPS with torch.mps.compile_shader")
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


class PackedMixer(nn.Module):
    """Fixed snapshot of an EffDL mixer. Compile after loading weights, for inference only."""

    def __init__(self, m):
        super().__init__()
        if (m.h, m.dh) != (4, 32) or m.arch != "gated_deltanet" or m.gdn_prep is not None:
            raise ValueError("Expected standard EffDL GDN 4 x 32")
        self.backend = m.q_proj.weight.device.type
        self.op = compile_scan() if self.backend == "cpu" else compile_metal().effdl_scan
        self.register_buffer(
            "projection",
            torch.cat(
                [
                    p.weight.detach()
                    for p in (m.q_proj, m.k_proj, m.v_proj, m.g_proj, m.b_proj, m.a_proj)
                ]
            ),
        )
        self.register_buffer(
            "kernels",
            torch.cat(
                [p.weight.detach()[:, 0] for p in (m.q_conv1d, m.k_conv1d, m.v_conv1d)]
            ).T.contiguous(),
        )
        self.register_buffer("rate", m.A_log.detach().exp())
        self.register_buffer("bias", m.dt_bias.detach().clone())
        self.register_buffer("norm", m.o_norm.weight.detach().clone())
        self.register_buffer("out", m.o_proj.weight.detach().clone())

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Use eval() and inference_mode() with the native kernel")
        if (
            x.ndim != 3
            or x.size(-1) != 128
            or x.dtype != torch.float32
            or x.device.type != self.backend
            or torch.is_autocast_enabled(self.backend)
            or x.size(0) < 1
            or x.size(1) < 1
            or x.size(0) * x.size(1) * 520 >= 2**32
        ):
            raise ValueError("Expected FP32 [batch,time,128] on kernel device without autocast")
        z = linear(x, self.projection).contiguous()
        y = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        values = (z, self.kernels, self.rate, self.bias, self.norm, y)
        sizes = ((x.size(0), x.size(1), 520), (4, 384), (4,), (4,), (32,), tuple(x.shape))
        for t, shape in zip(values, sizes, strict=True):
            if (
                tuple(t.shape) != shape
                or t.dtype != torch.float32
                or t.device.type != self.backend
                or not t.is_contiguous()
            ):
                raise ValueError("Invalid buffer for GDN kernel")
        if self.backend == "cpu":
            self.op(*(t.data_ptr() for t in values), x.size(0), x.size(1))
        else:
            self.op(*values, x.size(1), threads=(32, 4 * x.size(0)), group_size=(32, 1))
        return linear(y, self.out)


def accelerate(model):
    """Return a separate inference model with the same weights and no state API."""
    if len({w.device for w in model.parameters()}) != 1 or any(
        w.device.type not in ("cpu", "mps") or w.dtype != torch.float32 for w in model.parameters()
    ):
        raise ValueError("Expected a CPU or MPS float32 model")
    out = copy.deepcopy(model)
    replaced = 0
    for block in out.blocks:
        m = block.mixer.inner
        if isinstance(m, Mixer) and m.arch == "gated_deltanet":
            block.mixer = PackedMixer(m)
            replaced += 1
    if not replaced:
        raise ValueError("No GDN mixers in this model")
    # This restricted forward-only model has no reusable decoding cache.
    return nn.Sequential(out.embedding, *out.blocks, out.norm_f, out.head).eval()

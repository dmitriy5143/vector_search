"""Portable causal EffDL models for token features and synthetic vocabulary tasks.

Block, AdapterMixer, SynthLM, rotary embedding and MHA are adapted from
dmitriy5143/EffDL_AttentionBenchmark, revision a4d30c0. The portable FLA operators
match the linear and GatedDeltaNet settings of that benchmark. See
docs/effdl_port.md for scope, attribution and the FLA MIT license.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def linear_rule(q, k, v, chunk=64):
    """Causal ELU-kernel attention after feature mapping. Inputs [B,H,T,D]."""
    state = None
    outputs = []
    for qc, kc, vc in zip(q.split(chunk, 2), k.split(chunk, 2), v.split(chunk, 2), strict=True):
        qc = qc * (q.size(-1) ** -0.5)
        y = (qc @ kc.transpose(-1, -2)).tril() @ vc
        if state is not None:
            y = y + qc @ state
        update = kc.transpose(-1, -2) @ vc
        state = update if state is None else state + update
        outputs.append(y)
    return torch.cat(outputs, dim=2), state


def _unit_lower_solve(lower, rhs):
    """Solve (I + strictly_lower) X = rhs without in-place row updates."""
    # Use a direct solve on CPU and Metal. Naive power-series doubling can
    # catastrophically cancel when many successive keys are nearly identical.
    return torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)


def delta_rule(q, k, v, beta, g, chunk=64):
    """Chunked gated delta rule. q,k unit norm, beta sigmoid, g log-decay.

    Inputs q,k,v [B,H,T,D], beta,g [B,H,T]. Within a chunk the update
    residuals form a unit-lower triangular system. Carry only the matrix S
    across chunk boundaries, with no division by small cumulative decays.
    """
    state = None
    outputs = []
    parts = [t.split(chunk, 2) for t in (q, k, v, beta, g)]
    for qc, kc, vc, bc, gc in zip(*parts, strict=True):
        qc = qc * (q.size(-1) ** -0.5)
        log_retention = gc.cumsum(-1).unsqueeze(-1)
        # Apply the mask BEFORE exp as the upper triangle may contain huge positives.
        decay = (log_retention - log_retention.transpose(-1, -2)).tril().exp().tril()
        kt = kc.transpose(-1, -2)
        b = bc.unsqueeze(-1)
        lower = ((kc @ kt) * decay * b).tril(diagonal=-1)
        if state is not None:
            retained = log_retention.exp()
            vc = vc - (kc * retained) @ state
        residuals = _unit_lower_solve(lower, vc * b)
        y = ((qc @ kt) * decay) @ residuals
        if state is not None:
            y = y + (qc * retained) @ state
        outputs.append(y)
        update = kt @ (decay[..., -1, :, None] * residuals)
        state = update if state is None else state * retained[..., -1:, :] + update
    return torch.cat(outputs, dim=2), state


def rope(x: Tensor, offset: int = 0, theta: float = 10000.0) -> Tensor:
    """Original adjacent-coordinate rotation for [B,T,H,D]."""
    t, d = x.shape[1], x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    f = torch.outer(torch.arange(offset, offset + t, device=x.device, dtype=torch.float32), inv)
    cos, sin = f.cos()[None, :, None, :].to(x.dtype), f.sin()[None, :, None, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Mixer(nn.Module):
    """Projection parameter names follow the benchmark's layer adapters."""

    def __init__(self, arch, p):
        super().__init__()
        self.arch = arch
        self.h, self.dh = p["heads"], p["head_dim"]
        d = p["d_model"]
        if self.h * self.dh != d:
            raise ValueError("Require heads × head_dim = d_model")
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        if arch == "linear_attn":
            self.norm = nn.RMSNorm(self.dh, eps=1e-5)
        elif arch == "gated_deltanet":
            # Optional, parameter-free hook for [B,T,H,D] Q/K preparation.
            # None preserves the published PyTorch normalization exactly.
            self.gdn_prep = None
            self.a_proj = nn.Linear(d, self.h, bias=False)
            self.b_proj = nn.Linear(d, self.h, bias=False)
            self.A_log = nn.Parameter(torch.empty(self.h).uniform_(0, 16).log())
            dt = (torch.rand(self.h) * math.log(100) + math.log(0.001)).exp()
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
            self.A_log._no_weight_decay = True
            self.dt_bias._no_weight_decay = True
            self.q_conv1d = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.k_conv1d = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.v_conv1d = nn.Conv1d(d, d, 4, groups=d, bias=False)
            self.g_proj = nn.Linear(d, d, bias=False)
            self.o_norm = nn.RMSNorm(self.dh, eps=1e-5)
        elif arch != "full_attn":
            raise ValueError(f"Unknown EffDL architecture: {arch}")
        self.o_proj = nn.Linear(d, d, bias=False)

    def _convolve(self, qkv):
        # Four-tap depthwise causal convolution in channels-last layout, with
        # shared launches for Q, K, V and independent weights per channel.
        kernels = (self.q_conv1d, self.k_conv1d, self.v_conv1d)
        weights = torch.cat([m.weight[:, 0] for m in kernels])
        x = torch.cat(qkv, -1)
        y = x * weights[:, 3]
        for lag in (1, 2, 3):
            y = y + F.pad(x, (0, 0, lag, 0))[:, : x.size(1)] * weights[:, 3 - lag]
        return F.silu(y).chunk(3, dim=-1)

    def forward(self, x, state=False):
        b, t, d = x.shape
        qkv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        buffers = []
        if self.arch == "gated_deltanet":
            if state:
                buffers = [F.pad(a[:, -4:].transpose(1, 2), (max(0, 4 - t), 0)) for a in qkv]
            qkv = self._convolve(qkv)
        q, k, v = (a.reshape(b, t, self.h, self.dh) for a in qkv)
        if self.arch == "full_attn":
            q, k = rope(q), rope(k)
        elif self.arch == "gated_deltanet" and self.gdn_prep is not None:
            q, k, beta = self.gdn_prep(q, k, self.b_proj(x), beta_scale=1.0)
        q, k, v = (a.transpose(1, 2) for a in (q, k, v))
        if self.arch == "full_attn":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            buffers = [k, v]
        elif self.arch == "linear_attn":
            y, s = linear_rule(F.elu(q) + 1, F.elu(k) + 1, v)
            y = self.norm(y)
            buffers = [s]
        else:
            if self.gdn_prep is None:
                beta = self.b_proj(x).sigmoid().transpose(1, 2)
            else:
                beta = beta.transpose(1, 2)
            g = (-self.A_log.exp() * F.softplus(self.a_proj(x) + self.dt_bias)).transpose(1, 2)
            if self.gdn_prep is None:
                q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            y, s = delta_rule(q, k, v, beta, g)
            gate = self.g_proj(x).reshape(b, t, self.h, self.dh).transpose(1, 2)
            y = self.o_norm(y) * F.silu(gate)
            buffers.append(s)
        y = self.o_proj(y.transpose(1, 2).reshape(b, t, d))
        return (y, buffers) if state else y


class PortableAdapter:
    def __init__(self, arch, p, device):
        self.module = Mixer(arch, p).to(device)

    def forward(self, x):
        return self.module(x)

    def prefill(self, x):
        return self.module(x, state=True)

    @staticmethod
    def state_tensors(state):
        return state


# Localized from EffDL_AttentionBenchmark/synth/model.py (a4d30c0).
class AdapterMixer(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        self.inner = adapter.module  # registers the parameters

    def forward(self, x):
        return self.adapter.forward(x)


class Block(nn.Module):
    def __init__(self, arch, impl, p, device):
        super().__init__()
        d = p["d_model"]
        self.norm1 = nn.LayerNorm(d)
        self.mixer = AdapterMixer(PortableAdapter(p.get("layer", arch), p, device))
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, p["mlp_ratio"] * d), nn.GELU(), nn.Linear(p["mlp_ratio"] * d, d)
        )

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class SynthLM(nn.Module):
    def __init__(self, arch, impl, p, vocab, device, *, inputs=None):
        super().__init__()
        d = p["d_model"]
        if inputs is None:
            self.embedding = nn.Embedding(vocab, d)
            nn.init.normal_(self.embedding.weight, std=0.02)
        else:
            self.embedding = nn.Linear(inputs, d, bias=False)
        self.blocks = nn.ModuleList(Block(arch, impl, p, device) for _ in range(p["n_layers"]))
        self.norm_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        if p.get("init", "default") == "gpt":
            self.apply(self._init_linear)
        self.to(device)

    @staticmethod
    def _init_linear(mod):
        """GPT / fla-model style init for every Linear of every arch (normal std 0.02, zero bias); arch-specific
        parameters (A_log, dt_bias, convs, norms) keep the layer's own init. Used with model.init: gpt."""
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def forward(self, ids):
        x = self.embedding(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm_f(x))

    def non_embedding_params(self):
        skip = {id(self.embedding.weight), id(self.head.weight)}
        return sum(q.numel() for q in self.parameters() if id(q) not in skip)

    @torch.inference_mode()
    def state_bytes(self, ids):
        """Decode state per sample after a prefill of ids (sum over layers), via each adapter's prefill."""
        total = 0
        x = self.embedding(ids)
        for b in self.blocks:
            h = b.norm1(x)
            _, st = b.mixer.adapter.prefill(h)
            total += sum(t.numel() * t.element_size() for t in b.mixer.adapter.state_tensors(st))
            x = b(x)
        return total / ids.shape[0]


def _params(width, layers):
    if width < 2 or width % 2 or layers < 1:
        raise ValueError("Use a positive even width and at least one layer")
    head_dim = math.gcd(width, 32)
    return {
        "d_model": width,
        "n_layers": layers,
        "heads": width // head_dim,
        "head_dim": head_dim,
        "mlp_ratio": 2,
        "init": "gpt",
    }


def build_model(
    arch: str, inputs: int, outputs: int = 2, width: int = 128, layers: int = 2
) -> nn.Module:
    """Token-aligned causal span logits from float features [B,T,inputs]."""
    return SynthLM(arch, "torch", _params(width, layers), outputs, "cpu", inputs=inputs)


def build_lm(arch: str, vocab: int = 1024, width: int = 128, layers: int = 2) -> nn.Module:
    """Original integer-ID interface for MQAR or selective copying."""
    return SynthLM(arch, "torch", _params(width, layers), vocab, "cpu")

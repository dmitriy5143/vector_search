"""FP32 EffDL GDN 4x32, T=128. A warp scans a single sample and head."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan(Z, W, RATE, BIAS, NORM, OUT):
    pid = tl.program_id(0)
    b = pid // 4
    h = pid % 4
    lane = tl.arange(0, 32)
    c = h * 32 + lane
    rate = tl.load(RATE + h)
    bias = tl.load(BIAS + h)
    norm = tl.load(NORM + lane)
    wq0 = tl.load(W + 1152 + c)
    wq1 = tl.load(W + 768 + c)
    wq2 = tl.load(W + 384 + c)
    wq3 = tl.load(W + c)
    wk0 = tl.load(W + 1280 + c)
    wk1 = tl.load(W + 896 + c)
    wk2 = tl.load(W + 512 + c)
    wk3 = tl.load(W + 128 + c)
    wv0 = tl.load(W + 1408 + c)
    wv1 = tl.load(W + 1024 + c)
    wv2 = tl.load(W + 640 + c)
    wv3 = tl.load(W + 256 + c)
    state = tl.zeros((32, 32), tl.float32)
    for t in range(128):
        p = (b * 128 + t) * 520
        q0 = tl.load(Z + p + c)
        k0 = tl.load(Z + p + 128 + c)
        v0 = tl.load(Z + p + 256 + c)
        # Explicit causal taps avoid making the nine history vectors loop-carried values.
        q1 = tl.load(Z + p - 520 + c, mask=t >= 1, other=0.0)
        q2 = tl.load(Z + p - 1040 + c, mask=t >= 2, other=0.0)
        q3 = tl.load(Z + p - 1560 + c, mask=t >= 3, other=0.0)
        k1 = tl.load(Z + p - 520 + 128 + c, mask=t >= 1, other=0.0)
        k2 = tl.load(Z + p - 1040 + 128 + c, mask=t >= 2, other=0.0)
        k3 = tl.load(Z + p - 1560 + 128 + c, mask=t >= 3, other=0.0)
        v1 = tl.load(Z + p - 520 + 256 + c, mask=t >= 1, other=0.0)
        v2 = tl.load(Z + p - 1040 + 256 + c, mask=t >= 2, other=0.0)
        v3 = tl.load(Z + p - 1560 + 256 + c, mask=t >= 3, other=0.0)
        gate = tl.load(Z + p + 384 + c)
        beta = tl.sigmoid(tl.load(Z + p + 512 + h))
        raw = tl.load(Z + p + 516 + h) + bias
        e = tl.exp(-tl.abs(raw))
        step = tl.maximum(raw, 0.0) + tl.where(e < 1e-3, e * (1.0 - 0.5 * e), tl.log(1.0 + e))
        decay = tl.exp(-rate * step)
        q = q0 * wq0 + q1 * wq1 + q2 * wq2 + q3 * wq3
        k = k0 * wk0 + k1 * wk1 + k2 * wk2 + k3 * wk3
        v = v0 * wv0 + v1 * wv1 + v2 * wv2 + v3 * wv3
        q = q * tl.sigmoid(q)
        k = k * tl.sigmoid(k)
        v = v * tl.sigmoid(v)
        q = q / tl.sqrt(tl.maximum(tl.sum(q * q, axis=0), 1.0e-24))
        k = k / tl.sqrt(tl.maximum(tl.sum(k * k, axis=0), 1.0e-24))
        pred = tl.sum(state * k[:, None], axis=0)
        residual = beta * (v - decay * pred)
        state = decay * state + k[:, None] * residual[None, :]
        y = tl.sum(state * q[:, None], axis=0) * 0.17677669529663687
        inv = 1.0 / tl.sqrt(tl.sum(y * y, axis=0) * 0.03125 + 1.0e-5)
        y = y * inv * norm * gate * tl.sigmoid(gate)
        tl.store(OUT + (b * 128 + t) * 128 + c, y)


def scan(z, weights, rate, bias, norm):
    tensors = (z, weights, rate, bias, norm)
    if torch.is_grad_enabled() or not z.is_cuda or torch.is_autocast_enabled():
        raise RuntimeError("CUDA FP32 inference only")
    if z.ndim != 3 or z.shape[0] < 1 or z.numel() >= 2**31:
        raise ValueError("Invalid packed input")
    shapes = ((z.shape[0], 128, 520), (4, 384), (4,), (4,), (32,))
    if any(
        t.device != z.device
        or t.shape != shape
        or t.dtype != torch.float32
        or not t.is_contiguous()
        for t, shape in zip(tensors, shapes, strict=True)
    ):
        raise ValueError("Expected contiguous EffDL 4x32 GDN FP32 tensors, T=128")
    y = torch.empty((z.shape[0], 128, 128), device=z.device, dtype=torch.float32)
    with torch.cuda.device(z.device):
        _scan[(4 * z.shape[0],)](*tensors, y, num_warps=1, num_stages=1)
    return y

"""Portable numerical and archival checks, plus opt-in-by-hardware CUDA parity."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest
import torch

from experiments.gdn_prep import reference
from experiments.gdn_prep.analyze_paired import compatible, load, speedups
from experiments.gdn_prep.paired_speed import grid

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "gdn_prep"
ARCHIVE = ROOT / "results" / "gdn_prep"


def test_double_recurrence_forward_backward():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        reference._test_prepare()
        value, gradient = reference._test_forward_backward()
        reference._test_causality_and_overwrite()
        assert max(value, gradient) < 1e-10
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_preparation_from_strided_projection(dtype):
    generator = torch.Generator().manual_seed(7)
    packed = torch.randn(2, 5, 3, 4, 33, generator=generator, dtype=dtype)
    packed[:, 0, 0].zero_()
    packed[:, 1, 1].mul_(1e-4)
    packed.requires_grad_()
    q, k, _ = packed.unbind(2)
    raw = torch.randn(2, 4, 5, generator=generator, dtype=dtype).transpose(1, 2).requires_grad_()
    assert not q.is_contiguous() and not raw.is_contiguous()
    qn, kn, beta = reference.prepare_qk_beta(q, k, raw, beta_scale=2)
    assert beta.dtype == torch.float32 and qn.dtype == kn.dtype == dtype
    for original, norm in ((q, qn), (k, kn)):
        x = original.float()
        expected = x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(norm, expected.to(dtype))
    torch.testing.assert_close(beta, 2 * torch.sigmoid(raw.float()))
    gradients = torch.autograd.grad(qn.float().sum() + kn.float().sum() + beta.sum(), (packed, raw))
    assert all(x.isfinite().all() for x in gradients)
    assert torch.count_nonzero(gradients[0][:, :, 2]) == 0
    with pytest.raises(ValueError, match="scalar beta"):
        reference.prepare_qk_beta(q, k, raw.unsqueeze(-1))


def test_unmodified_upstream_files():
    info = json.loads((ARCHIVE / "upstream.json").read_text())
    assert hashlib.sha256((EXP / "kernel.py").read_bytes()).hexdigest() == info["kernel_sha256"]
    assert len(info["sha256_uncompressed"]) == 7
    for name, digest in info["sha256_uncompressed"].items():
        if name.endswith(".jsonl"):
            raw = gzip.decompress((ARCHIVE / (name + ".gz")).read_bytes())
        else:
            raw = ((EXP if name == "paired.yaml" else ARCHIVE) / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, name


def test_paired_grid_and_ranges():
    """Catch the missing 4x32 point in the prose of the upstream report."""
    runs = [load(ARCHIVE / f"paired_graph_run{i}.jsonl.gz") for i in (1, 2)]
    eager = [load(ARCHIVE / f"paired_eager_run{i}.jsonl.gz") for i in (1, 2)]
    compatible(runs, "fused_strided")
    compatible(eager, "fused_prep")
    with pytest.raises(ValueError, match="graph"):
        compatible([runs[0], eager[0]], "fused_strided")
    for meta, points in runs + eager:
        assert meta["samples"] == 200 and meta["warmup_pairs"] == 30
        assert len(points) == 52 and points.keys() == runs[0][1].keys()
    ratios = speedups(runs, "fused_strided")
    assert round(ratios[4, 32, 1, 1024, "prep"], 3) == 1.093
    for mode, expected in {
        "prep": (1.093, 2.250),
        "forward": (1.017, 1.074),
        "train": (1.006, 1.021),
        "prefill": (0.997, 1.027),
    }.items():
        values = [ratio for key, ratio in ratios.items() if key[-1] == mode]
        assert len(values) == 13
        assert (round(min(values), 3), round(max(values), 3)) == expected


def test_config_matches_archived_points():
    yaml = pytest.importorskip("yaml")
    params = grid(yaml.safe_load((EXP / "paired.yaml").read_text()))
    assert len(params) == 13
    fields = ("heads", "head_dim", "batch_size", "seq_len")
    points = load(ARCHIVE / "paired_graph_run1.jsonl.gz")[1]
    assert {tuple(row[x] for x in fields) for row in params} == {key[:-1] for key in points}
    assert all(row["heads"] * row["head_dim"] == row["d_model"] for row in params)


@pytest.mark.parametrize("task", ["mqar", "selective_copy"])
def test_historical_bf16_parity(task):
    archive = json.loads((ARCHIVE / f"quality_{task}_strided.json").read_text())
    assert archive["task"] == task and archive["impl"] == "fused_strided"
    rows = [r["fused_vs_native_bf16"] for r in archive["results"]]
    assert sum(x["n"] for x in rows) == 32768
    assert all(x["disagree"] == 0 and x["acc_a"] == x["acc_b"] for x in rows)
    assert max(x["max_abs"] for x in rows) > 0  # equal predictions need not imply equal logits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_triton_strided_fp32_masked_tail():
    pytest.importorskip("triton")
    from experiments.gdn_prep.kernel import fused_qk_beta, fused_qk_beta_strided

    generator = torch.Generator(device="cuda").manual_seed(7)
    packed = torch.randn(1, 65, 3, 3, 33, generator=generator, device="cuda")
    q, k, _ = packed.unbind(2)
    beta = torch.randn(1, 3, 65, generator=generator, device="cuda").transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous"):
        fused_qk_beta(q, k, beta)
    for got, want in zip(
        fused_qk_beta_strided(q, k, beta), reference.prepare_qk_beta(q, k, beta), strict=True
    ):
        assert got.is_contiguous()
        torch.testing.assert_close(got, want, rtol=2e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA, BF16 and fla-core")
def test_cuda_against_fla_with_gradients():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")
    pytest.importorskip("triton")
    pytest.importorskip("fla")
    from experiments.gdn_prep.verify_cuda import verify_prep

    with torch.random.fork_rng():
        torch.manual_seed(0)
        verify_prep()

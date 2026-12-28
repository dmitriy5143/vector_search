"""Offline checks for the two Colab probes. No external files or hardware required."""

import ast
import base64
import gzip
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
import torch

from experiments.colab import benchmark, qa_gpu
from scripts import colab_pack, colab_qa_pack


def unpack(cell):
    tree = ast.parse(cell)
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign))
    raw = base64.b64decode(ast.literal_eval(assignment.value))
    assert (
        hashlib.sha256(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw).hexdigest()
        in cell
    )
    return raw


def test_single_cell_sources():
    saved = colab_pack.OUT.read_text()
    files = json.loads(gzip.decompress(unpack(saved)))
    assert files == colab_pack.sources()
    assert files == json.loads(gzip.decompress(unpack(colab_pack.generate())))
    assert "MIT License" in files["NOTICE.txt"]
    for path in colab_pack.PYTHON:
        assert files[path].encode() == (colab_pack.ROOT / path).read_bytes()
    assert not any(name.endswith((".npz", ".safetensors")) for name in files)


def test_weight_cell_preserves_local_source_and_data():
    raw = unpack(colab_qa_pack.pack(b"local test payload"))
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert archive.read("experiments/colab/payload.npz") == b"local test payload"
        for path in (*colab_pack.PYTHON, colab_qa_pack.QA_SOURCE):
            assert archive.read(path) == (colab_pack.ROOT / path).read_bytes()


def test_download_has_no_judgments(monkeypatch):
    data = b'{"_id": "42", "text": "Question", "processed_text": "ignore"}'
    monkeypatch.setitem(benchmark.FILES, "queries", (hashlib.sha256(data).hexdigest(), 1))
    seen = []

    def fetch(url, timeout):
        seen.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(benchmark.urllib.request, "urlopen", fetch)
    assert benchmark.download("queries") == {"42": "Question"}
    assert seen == [
        f"https://huggingface.co/datasets/kaengreg/rus-xquad/resolve/{benchmark.REVISION}/queries.jsonl"
    ]
    with pytest.raises(KeyError):
        benchmark.download("dev")
    monkeypatch.setitem(benchmark.FILES, "queries", ("bad checksum", 1))
    with pytest.raises(ValueError, match="checksum"):
        benchmark.download("queries")


def test_select_different_retrieved_documents():
    corpus = {f"d{i}": "слово " * 128 for i in range(6)}
    corpus["short"] = "тест"
    lines = ["q0 Q0 d0 2 9 tag", "q1 Q0 short 1 10 tag", "qa Q0 d1 1 10 tag"]
    lines += [f"q{i} Q0 d{i} 1 10 tag" for i in range(1, 6)]
    assert colab_qa_pack.select(lines, corpus) == [("qa", "d1")] + [
        (f"q{i}", f"d{i}") for i in range(2, 6)
    ]
    with pytest.raises(ValueError):
        colab_qa_pack.select(lines[:3], corpus)


def test_feature_stability_and_torch_layout():
    corpus = {f"d{i}": f"Где город {i}? " * 100 for i in range(5)}
    queries = {"q": "Где город?"}
    x, meta = benchmark.features(corpus, queries)
    assert x.shape == (5, 256, 392)
    assert benchmark.features(corpus, queries)[1] == meta
    assert hashlib.sha256(x.numpy().tobytes()).hexdigest() == meta["features_sha256"]
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        models = benchmark.models("cpu", torch.float32)
        ops, stride = benchmark.operations(models, x[:1, :32].contiguous())
        assert stride[1:] == [384, 32, 1]
        assert list(ops["reader"]) == ["torch", "linear", "mha"]
        assert ops["reader"]["torch"]().shape == (1, 32, 2)
        assert benchmark.check(ops["prepare"], "prepare", False)["max_abs"] == {}


def test_numerical_failure_and_incomplete_inputs():
    def zero():
        return torch.zeros(1)

    def wrong():
        return torch.ones(1)

    with pytest.raises(AssertionError, match="errors"):
        benchmark.check({"torch": zero, "v1": wrong}, "reader", False)
    with pytest.raises(FloatingPointError):
        benchmark.check({"torch": lambda: torch.tensor([np.nan])}, "prepare", False)
    payload = io.BytesIO()
    np.savez(payload, inputs=np.zeros((1, 128, 392), dtype=np.float16), manifest="{}")
    payload.seek(0)
    with pytest.raises(ValueError, match="E5 feature"):
        qa_gpu.load_payload(payload)


def test_verify_recomputes_paired_ratios():
    from scripts.colab_verify import verify_timings

    # Synthetic timing example for the parser. Ratios are exactly constant.
    row = {
        "us": {
            k: [i * scale for i in range(1, 31)]
            for k, scale in (("torch", 3), ("v1", 2), ("v2", 1))
        },
        "median_us": {"torch": 46.5, "v1": 31.0, "v2": 15.5},
        "paired_over_v2_median_ci95": {"torch": [3.0] * 3, "v1": [2.0] * 3},
        "inner": 20,
        "max_abs": {"v1": [0.0] * 3, "v2": [0.0] * 3},
        "atol": 2e-6,
    }
    verify_timings(row, benchmark.PREP, 20, 2e-6, 3)
    row["paired_over_v2_median_ci95"]["torch"][1] = 2.98
    with pytest.raises(ValueError, match="paired ratio"):
        verify_timings(row, benchmark.PREP, 20, 2e-6, 3)


def test_scan_cell_has_only_the_two_followup_sources():
    from scripts import colab_scan

    bundle = json.loads(gzip.decompress(unpack(colab_scan.OUT.read_text())))
    assert bundle == {path: (colab_scan.ROOT / path).read_text() for path in colab_scan.FILES}
    assert bundle == json.loads(gzip.decompress(unpack(colab_scan.generate())))


def test_packed_scan_control_is_numerically_equivalent():
    from experiments.colab.gdn_scan import compare, variant
    from src.effdl.model import build_model

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = build_model("gated_deltanet", 392).eval()
            packed = variant(model, None)
            x = torch.randn(5, 128, 392)
            errors = compare({"native": lambda: model(x), "packed": lambda: packed(x)})
            assert errors["packed"][0] < 1e-4
            with pytest.raises(RuntimeError):
                packed(x[:, :64])
    finally:
        torch.set_num_threads(threads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA and Triton")
def test_triton_scan_retains_distant_convolution_taps():
    """A single impulse must affect t=2 and t=3 through the two distant taps."""
    pytest.importorskip("triton")
    from experiments.colab.scan_kernel import scan

    with torch.inference_mode():
        z = torch.zeros((2, 128, 520), dtype=torch.float32, device="cuda")
        z[:, 0, :384] = 1
        z[:, :, 384:512] = 1
        rate = torch.full((4,), 0.05, device="cuda")
        bias = torch.zeros(4, device="cuda")
        norm = torch.ones(32, device="cuda")
        for lag in (2, 3):
            filters = torch.zeros((4, 384), device="cuda")
            filters[3 - lag] = 1
            out = scan(z, filters, rate, bias, norm)
            assert torch.isfinite(out).all()
            assert (out[:, lag] > 0.5).all()
            assert torch.count_nonzero(out[:, :lag]) == 0
            assert torch.count_nonzero(out[:, lag + 1 :]) == 0


def test_saved_gpu_inputs_and_timings():
    from scripts.colab_verify import ROOT, verify

    files = ("gdn_colab_raw.json", "gdn_qa_raw.json")
    outputs = [verify(json.loads((ROOT / "results/colab" / name).read_bytes())) for name in files]
    assert [len(x["rows"]) for x in outputs] == [16, 4]
    # Every reader CI in the trained prep-only experiment includes parity.
    for row in outputs[1]["rows"]:
        assert row[-3] <= 1 <= row[-2]
        assert row[6] > 1


@pytest.mark.parametrize(
    ("filename", "sha256"),
    [
        ("gdn_colab_raw.json", "94130dadae9a342db86aab79e0206231c007ca7d36d9edb6098bbfd526fde6cc"),
        ("gdn_qa_raw.json", "ae98e6ec48a1693e90a47ae26b7ae5b989a5c12a1b91fedaa7adb4b77ae8e3d5"),
        ("gdn_scan_raw.json", "e0890e22a4fd2e6ad565a0f8634360e65bba95cc3f7e8739a9fec9cd03b81839"),
    ],
)
def test_raw_t4_checksums_and_corruption_detection(filename, sha256):
    from scripts.colab_verify import ROOT, verify, verify_scan

    raw = (ROOT / "results/colab" / filename).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha256
    data = json.loads(raw)
    validator = verify_scan if "scan_sources" in data["meta"] else verify
    assert validator(data)["gpu"] == "Tesla T4"
    times = data["rows"][0]["reader"]["us"]
    times[next(iter(times))][0] = -1
    with pytest.raises(ValueError, match="invalid .*timing"):
        validator(data)


def test_trained_t4_scan_numbers_and_parity_thresholds():
    from scripts.colab_verify import ROOT, verify_scan

    data = json.loads((ROOT / "results/colab/gdn_scan_raw.json").read_bytes())
    summary = verify_scan(data)
    assert len(summary["rows"]) == 8
    readers = [r for r in summary["rows"] if r[2] == "reader"]
    assert [r[6] for r in readers] == [5.0094, 5.4511, 1.8773, 2.2735]
    assert all(r[7] > 1 and r[10] > 1 for r in readers)
    assert max(r[-2] for r in readers) < 5e-6
    data["rows"][0]["reader"]["errors"]["scan"] = [5.141844749450684, 0.25104036927223206]
    with pytest.raises(ValueError, match="numerical parity"):
        verify_scan(data)

"""Portable GPU benchmark checks requiring neither CUDA nor a project data cache."""

import io
import itertools
import lzma
import runpy

import numpy as np
import pytest
import torch

from scripts import final_graph_bench as bench
from scripts import final_graph_pack as pack
from scripts import final_graph_verify as verify
from src.effdl import associative, chain


@pytest.fixture
def synthetic():
    generator = np.random.default_rng(128)
    payload = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(512)
            for task, (n, steps) in bench.SPLITS.items():
                c = steps + 2
                x = generator.normal(size=(n, c, 6)).astype(np.float32)
                edges = generator.normal(size=(n, c, c, 3)).astype(np.float32)
                valid = np.ones((n, c), bool)
                valid[::2, -1] = False
                args = tuple(torch.from_numpy(a) for a in (x, edges, valid))
                payload[task + ".x"] = x
                payload[task + ".edges"] = edges.transpose(3, 0, 1, 2).copy()
                payload[task + ".valid"] = valid
                for name in bench.METHODS:
                    nets = []
                    for seed in bench.SEEDS:
                        net = chain.ChainSelector(name, 6, 3).eval()
                        for k, v in net.state_dict().items():
                            payload[f"{task}.{name}.{seed}.{k}"] = v.numpy()
                        nets.append(net)
                    payload[task + ".reference." + name] = chain.select(nets, *args, steps)[
                        0
                    ].numpy()
        yield payload
    finally:
        torch.set_num_threads(threads)


def test_portable_package(tmp_path, synthetic, monkeypatch):
    buffer = io.BytesIO()
    np.savez(buffer, **synthetic)
    source = pack.build(lzma.compress(buffer.getvalue()))
    file = tmp_path / "bench.py"
    file.write_text(source)
    monkeypatch.chdir(tmp_path)
    state = runpy.run_path(str(file), run_name="__main__", init_globals={"GRAPH_DRY_RUN": True})
    report = state["results"]
    assert report["kernel"] is None
    assert report["errors"] == []
    assert len(report["selection"]["rows"]) == 16
    for row in report["selection"]["rows"]:
        assert "eager" not in row and "graph" not in row
        assert row["changed_vs_mps_archive"] == 0
        if row["arch"] != "graph_attention":
            assert row["max_abs_logit_error"] == 0
    with pytest.raises(ValueError, match="checksum"):
        bench.load_pack(state["_BLOB"], "0" * 64)


@pytest.mark.parametrize("model", bench.METHODS)
def test_injected_update_count_and_geometry(model, synthetic):
    calls = []

    def op(*args):
        calls.append(tuple(x.shape for x in args))
        return associative.delta_step(*args)

    for task, (n, steps) in bench.SPLITS.items():
        data = dict(synthetic)
        data[task + ".edges"] = data[task + ".edges"].transpose(1, 2, 3, 0)
        args = bench.inputs(data, task, 32, "cpu")
        if n == 16:
            for a in args:
                torch.testing.assert_close(a[:16], a[16:])
        with torch.inference_mode():
            output = bench.runner(chain, op, data, task, model, args)()
        expected = torch.from_numpy(data[task + ".reference." + model][np.arange(32) % n])
        torch.testing.assert_close(output[0], expected)
        assert len(calls) == (0 if model == "graph_attention" else 3 * (steps - 1))
        for state, key, value, *gates in calls:
            assert tuple(state) == (32, 2, 16, 16)
            assert tuple(key) == tuple(value) == (32, 2, 16)
            assert all(x[-1] == (1 if model == "gdn" else 16) for x in gates)
        calls.clear()


def test_alternating_order_and_paired_ratio(monkeypatch):
    order = []
    monkeypatch.setattr(bench.torch.cuda, "synchronize", lambda: None)
    values = iter([0, 5, 8, 9, 10, 14, 20, 22])
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: next(values) * 1_000_000)
    row = bench.measure(
        [lambda: order.append("torch"), lambda: order.append("triton")], [], 2, 0, False
    )
    assert order == ["torch", "triton", "triton", "torch"]
    assert row["torch"]["samples_ms"] == [5.0, 2.0]
    assert row["triton"]["samples_ms"] == [1.0, 4.0]
    assert row["paired_speedup"] == 2.75
    assert row["paired_speedup"] != row["torch"]["p50_ms"] / row["triton"]["p50_ms"]


def test_rejects_bad_timings_and_incomplete_output():
    with pytest.raises(ValueError, match="Incomplete"):
        verify.verify({"errors": ["selector output changed"]})
    for arr in ([0, 1], [1], [1, np.nan], [1, np.inf]):
        with pytest.raises(ValueError, match="timings"):
            verify.times(arr, 2)


def test_offline_json_reduction():
    shared = {"torch": "2", "cuda": "12", "triton": "3", "dtype": "float32"}
    ker = {
        **shared,
        "device": "GPU",
        "trials": 30,
        "updates_per_trial": 24,
        "warmup": 30,
        "rows": [],
    }
    sel = {
        **shared,
        "device": "cuda",
        "gpu": "GPU",
        "seeds": bench.SEEDS,
        "geometry": [2, 16, 16],
        "rounds": 20,
        "warmup": 5,
        "rows": [],
    }
    report = {"selection": sel, "kernel": ker, "errors": []}
    for b, c in itertools.product((1, 32, 128), (1, 16)):
        sample = {
            "torch_us": [2.0] * 30,
            "triton_us": [1.0] * 30,
            "torch_median_us": 2.0,
            "triton_median_us": 1.0,
            "median_paired_speedup": 2.0,
        }
        ker["rows"].append(
            {
                "batch": b,
                "gate_channels": c,
                "max_abs_error_5_steps": 1e-8,
                "eager": sample,
                "graph": sample,
            }
        )
    for task, name, b in itertools.product(bench.SPLITS, bench.METHODS, (1, 32)):
        count, steps = bench.SPLITS[task]
        block = {"p50_ms": 1.0, "p95_ms": 1.0, "samples_ms": [1.0] * 20}
        info = {"torch": block}
        if name != "graph_attention":
            info.update(triton=block, paired_speedup=1.0)
        sel["rows"].append(
            {
                "task": task,
                "arch": name,
                "steps": steps,
                "batch": b,
                "candidates": 50 if task == "multiq" else 25,
                "distinct_inputs": min(b, count),
                "changed_vs_mps_archive": 0,
                "max_abs_logit_error": 0.0,
                "eager": info,
                "graph": info,
            }
        )
    verify.verify(report)
    ker["rows"][-1]["graph"]["median_paired_speedup"] = 1.99
    with pytest.raises(AssertionError):
        verify.verify(report)

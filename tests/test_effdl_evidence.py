"""Audit the archived original logs directly. No GPU, models, or network required."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import effdl_evidence as evidence


def test_committed_tables_match_verified_inputs():
    evidence.main(["--check"])


def test_pinned_sources_reject_corruption_and_incomplete_inputs():
    files = evidence.read()
    assert len(files) == 96
    assert {name.rsplit(".", 1)[-1] for name in files} == {"jsonl", "json", "yaml"}
    name = "results/layers/rtx4090_bf16/raw/gated_deltanet__fla.jsonl"
    assert (
        evidence.sha(files[name])
        == "a8fd4542b061ae3a87a1c2b0cb719dd8265215a0d491df86604040bfc3e7de7e"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        evidence.summarize(files | {name: files[name] + b"\n"})
    del files[name]
    with pytest.raises(ValueError, match="SHA-256"):
        evidence.verify(files)


def test_summary_coverage_and_real_budgets():
    data = evidence.summarize(evidence.read())
    assert data["layers"]["statuses"] == {
        "ok": 2439,
        "error": 9,
        "unsupported": 17,
        "oom": 125,
        "skipped": 118,
    }
    assert data["layers"]["measured_iters"] == 44_586
    assert data["synth_v2"]["stages"] == {"sweep": 39, "final": 15}
    assert data["synth_v2"]["steps"] == 1_027_500
    assert data["synth_v2"]["input_positions"] == 16_834_560_000
    assert data["synth_v2"]["clock_inversions"] == 35
    assert sum(len(g["runs"]) for g in data["diagnostics"].values()) == 6
    models = data["models"]
    assert len(models) == 15
    assert {k for k, m in models.items() if not m["layer"]} == {"flashrnn_1h", "pararnn_1h"}
    assert {k for k, m in models.items() if not m["mqar"]} == {"full_attn_gqa", "full_attn_mqa"}
    assert models["full_attn_mqa"]["lr_from"] == "full_attn"


def test_layers_and_synthetic_values_trace_back_to_the_raw_files():
    files = evidence.read()
    models = evidence.summarize(files)["models"]
    for entry in models.values():
        for point in (entry["layer"] or {}).values():
            path, line = point["source"].split("#L")
            src = json.loads(files[path].splitlines()[int(line) - 1])
            assert src["status"] == "ok"
            assert all(src[k] == v for k, v in point.items() if k != "source")
        for task in ("mqar", "selective_copy"):
            result = entry[task]
            if result:
                src = json.loads(files[result["source"]])
                assert src["task"] == task
                assert src["final_acc"] == result["final_acc"]
                assert src["non_embedding_params"] == result["non_embedding_params"]

    gdn = models["gated_deltanet"]
    kda = models["kda"]
    assert gdn["layer"]["forward"]["latency_ms_median"] == pytest.approx(12.048383713)
    assert gdn["layer"]["prefill"]["state_bytes_per_sample"] == 280 * 1024
    assert (
        gdn["layer"]["train"]["peak_vram_bytes"]
        > models["full_attn"]["layer"]["train"]["peak_vram_bytes"]
    )
    assert models["linear_attn"]["layer"]["forward"]["impl"] == "fla"
    assert models["linear_attn"]["layer"]["decode_64x4096"]["impl"] == "torch"
    assert gdn["mqar"]["state_bytes_per_sample"] == 38 * 1024
    assert gdn["mqar"]["lr"] == 1e-4 and kda["mqar"]["lr"] == 1e-3
    assert (kda["mqar"]["final_acc"]["2048"] - gdn["mqar"]["final_acc"]["2048"]) * 8192 == 9
    assert (
        gdn["selective_copy"]["final_acc"]["2048"] - kda["selective_copy"]["final_acc"]["2048"]
    ) * 8192 == 2227
    assert [
        name
        for name, run in models.items()
        if run["mqar"]
        and all(run[k]["final_acc"]["2048"] > 0.99 for k in ("mqar", "selective_copy"))
    ] == ["gated_deltanet"]


def test_lr_ties_use_validation_and_lr_proximity_only():
    good = {
        "status": "ok",
        "val_loss": 0.251,
        "val_acc": 0.991,
        "lr": 1e-3,
        "final_acc": {"2048": 0.1},
    }
    rows = [
        good,
        dict(good, lr=1e-4, val_loss=0.249, val_acc=0.993, final_acc={"2048": 1.0}),
        dict(good, lr=1e-2, val_loss=0.248, val_acc=0.970),
        dict(good, lr=1e-2, val_loss=0.01, status="diverged"),
    ]
    assert evidence.select_lr(rows) == good
    assert evidence.select_lr(rows[::-1]) == good


def test_original_benchmark_code_and_plans_match_archived_runs(tmp_path):
    root = evidence.ROOT / "experiments/effdl_original"
    manifest = (root / "SHA256SUMS").read_bytes()
    assert (
        evidence.sha(manifest) == "a82ad956cd8a7e1d299d0c64dc444b8d39fe5c37dcce2ad30c7c48f1e2d8e4ec"
    )
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ")
        assert evidence.sha((root / name).read_bytes()) == digest

    def execute(*args):
        return subprocess.check_output([sys.executable, *args], text=True, cwd=root).splitlines()

    raw = evidence.read()
    combos = execute(
        "-c",
        "import bench_layers as b; "
        "cfg = b.load('configs/layers/rtx4090.yaml', []); "
        "print(*(r['layer']+'__'+r['impl'] for r in b.combos(cfg)), sep=chr(10))",
    )
    assert len(combos) == 32
    assert set(combos) == {Path(p).stem for p in raw if p.endswith(".jsonl")}
    runs = []
    for options in (["--stage", "sweep"], ["--stage", "final", "--only", "selective_copy"]):
        lines = execute(
            "train_synth.py", "--plan", "--out-dir", str(tmp_path), "--regimes", "params", *options
        )
        runs.extend(line.split()[0] for line in lines[:-1])
    assert len(runs) == 54
    assert set(runs) == {Path(p).stem for p in raw if "synth_v2/runs/" in p}

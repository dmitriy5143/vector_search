"""Cross-check the executed notebook and the six archived timing reports offline."""

import ast
import base64
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from scripts import (
    colab_pack,
    colab_qa_pack,
    colab_verify,
    final_colab,
    final_graph_verify,
    gpu_joint_pack,
    gpu_joint_verify,
)
from scripts import final_graph_bench as bench
from src.effdl import associative, chain

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/final_gpu"
SAMPLES = ("gpu_joint.json", "gpu_joint_128.json")


def test_colab_delivery(tmp_path):
    notebook = json.loads((ROOT / "output/ODS_RAG_GPU.ipynb").read_text())
    names = final_colab.extract(notebook, tmp_path)
    assert names == {path.name for path in RUNS.glob("*.json")}
    assert len(names) == 6
    for name in names:
        assert (RUNS / name).read_bytes() == (tmp_path / name).read_bytes()
    assert final_colab.prepare_delivery(notebook) == notebook
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["metadata"]["id"], "exec")


def test_question_ids_are_disjoint_and_logits_preserved():
    seen = set()
    for name, n in zip(SAMPLES, (16, 128), strict=True):
        report = json.loads((RUNS / name).read_text())
        gpu_joint_verify.verify(report)
        ids = {x["qid"] for x in report["rows"]}
        assert len(ids) == n
        assert not ids.intersection(seen)
        seen.update(ids)
        assert max(x["max_abs_logit_error"] for x in report["rows"]) < 2.13e-5
        assert np.isclose(
            report["summary"]["total"]["paired_speedup"],
            np.median([r["native"]["total"] / r["scan"]["total"] for r in report["rows"]]),
        )


def test_damaged_embedded_log_is_rejected(tmp_path):
    payload = base64.b64encode(gzip.compress(b"{}")).decode()
    digest = hashlib.sha256(b"[]").hexdigest()
    markup = f"<summary>bad.json · SHA-256 {digest}</summary><pre>{payload}</pre>"
    out = {"output_type": "display_data", "data": {"text/html": [markup]}}
    with pytest.raises(ValueError, match="bad.json"):
        final_colab.extract({"cells": [{"outputs": [out]}]}, tmp_path)
    assert not list(tmp_path.iterdir())


def embedded(cell_id, *names):
    """Read literals without executing any of the notebook code."""
    cells = json.loads((ROOT / "output/ODS_RAG_GPU.ipynb").read_text())["cells"]
    cell = next(c for c in cells if c["metadata"]["id"] == cell_id)
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse("".join(cell["source"])).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in names
    }


def test_frozen_qa_inputs_sources_and_weights():
    colab_verify.verify(json.loads((RUNS / "gdn_colab_raw.json").read_text()))
    qa = json.loads((RUNS / "gdn_qa_raw.json").read_text())
    scan = json.loads((RUNS / "gdn_scan_raw.json").read_text())
    colab_verify.verify(qa)
    colab_verify.verify_scan(scan)
    scan_sources = embedded("kernel-scan", "SCAN_SOURCES")["SCAN_SOURCES"]
    for path, code in json.loads(gzip.decompress(base64.b64decode(scan_sources))).items():
        assert code == (ROOT / path).read_text()

    raw = base64.b64decode(embedded("qa", "BUNDLE")["BUNDLE"])
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for path in (*colab_pack.PYTHON, "experiments/colab/qa_gpu.py"):
            assert archive.read(path) == (ROOT / path).read_bytes()
        payload = archive.read("experiments/colab/payload.npz")
    assert hashlib.sha256(raw).hexdigest() == gpu_joint_pack.ARCHIVED_QA
    rebuilt = colab_qa_pack.pack(payload)
    digest = gpu_joint_pack.rebuilt_digest(rebuilt)
    assert digest in gpu_joint_pack.cell(rebuilt)
    with pytest.raises(ValueError, match="checksum"):
        gpu_joint_pack.rebuilt_digest(rebuilt.replace(digest, "a" * 64))
    assert hashlib.sha256(payload).hexdigest() == qa["meta"]["payload_sha256"]
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        manifest = json.loads(str(arrays["manifest"]))
        for key, value in manifest.items():
            assert value == qa["meta"][key] == scan["meta"][key]
        assert list(arrays["inputs"].shape) == manifest["input_shape"]
        assert hashlib.sha256(arrays["inputs"].tobytes()).hexdigest() == manifest["input_sha256"]
        for key, weight in load_file(ROOT / "results/effdl/gated_deltanet_42.safetensors").items():
            np.testing.assert_array_equal(arrays["w." + key], weight.numpy())


@torch.inference_mode()
def test_frozen_selector_inputs_and_weights():
    packaged = embedded("selector-final", "_SOURCES", "_DIGEST", "_BLOB")
    report = json.loads((RUNS / "final_graph.json").read_text())
    final_graph_verify.verify(report, packaged["_DIGEST"])
    for path in ("src/effdl/associative.py", "src/effdl/chain.py", "scripts/assoc_triton.py"):
        assert packaged["_SOURCES"][Path(path).stem] == (ROOT / path).read_text()
    data = bench.load_pack(packaged["_BLOB"], packaged["_DIGEST"])
    with torch.random.fork_rng(devices=[]):
        for task, (count, _) in bench.SPLITS.items():
            weights = load_file(ROOT / f"results/chains/{task}.safetensors")
            for key, value in weights.items():
                if key.startswith("fold0.") and key.split(".")[1] in bench.METHODS:
                    np.testing.assert_array_equal(
                        data[task + "." + key.removeprefix("fold0.")], value.numpy()
                    )
            with np.load(ROOT / f"results/chains/{task}.npz") as arrays:
                idx = np.flatnonzero(arrays["fold"] == 0)[:count]
                np.testing.assert_array_equal(data[task + ".valid"], arrays["valid"][idx])
                args = bench.inputs(data, task, count, "cpu")
                for name in bench.METHODS:
                    expected = arrays[name][-1, idx]
                    np.testing.assert_array_equal(data[f"{task}.reference.{name}"], expected)
                    select = bench.runner(chain, associative.delta_step, data, task, name, args)
                    np.testing.assert_array_equal(select()[0].numpy(), expected)


def test_extended_gpu_cell_matches_current_code_and_uses_its_own_output():
    notebook = json.loads((ROOT / "output/ODS_RAG_GPU.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if c["metadata"]["id"] == "long-joint")
    code = "".join(cell["source"])
    # The pilot predates --extended. Check the actual code used for the 128 pairs.
    node = next(
        n
        for n in ast.walk(ast.parse(code))
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "extra"
    )
    encoded = ast.literal_eval(node.value.args[0].args[0])
    files = json.loads(gzip.decompress(base64.b64decode(encoded)))
    assert files["joint.py"] == (ROOT / "scripts/gpu_joint.py").read_text()
    assert files["joint_features.py"] == gpu_joint_pack.source()
    pilot = {"cells": notebook["cells"][:14]}
    with pytest.raises(ValueError, match="pilot"):
        final_colab.extended(pilot, "pass")
    generated = final_colab.extended(pilot, gpu_joint_pack.cell())
    for source in (code, "".join(generated["cells"][-1]["source"])):
        assert '"/content/gpu_joint_128.json","--extended"]' in source

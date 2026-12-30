"""Cross-check the executed notebook and the six archived timing reports offline."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import final_colab, gpu_joint_verify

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
    import base64
    import gzip

    payload = base64.b64encode(gzip.compress(b"{}")).decode()
    digest = hashlib.sha256(b"[]").hexdigest()
    markup = f"<summary>bad.json · SHA-256 {digest}</summary><pre>{payload}</pre>"
    out = {"output_type": "display_data", "data": {"text/html": [markup]}}
    with pytest.raises(ValueError, match="bad.json"):
        final_colab.extract({"cells": [{"outputs": [out]}]}, tmp_path)
    assert not list(tmp_path.iterdir())

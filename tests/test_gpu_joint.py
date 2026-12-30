"""No CUDA, network, downloaded models or text corpus required."""

import runpy

import numpy as np
import pytest

from scripts import gpu_joint as g
from scripts.gpu_joint_pack import cell, source
from scripts.gpu_joint_verify import verify
from src.effdl.train import select


def test_span_padding_mask_and_confidence():
    z = np.zeros((5, 128, 2), dtype=np.float32)
    z[1, 2, 0] = 20
    z[1, 3, 1] = 20
    z[:, 100:] = 500.0
    bounds = np.zeros((*z.shape[:2], 2), dtype=int)
    bounds[:, :10, 0] = 2 * np.arange(10)
    bounds[:, :10, 1] = 2 * np.arange(10) + 1
    assert g.shortlist(z, bounds, np.ones(5, dtype=float), select) == (1, 4, 7)
    bounds[3] = 0
    with pytest.raises(ValueError, match="Malformed"):
        g.shortlist(z, bounds, np.ones(5), select)


def test_ported_features_and_generation_prompt(tmp_path):
    module = tmp_path / "joint_features.py"
    module.write_text(source())
    functions = runpy.run_path(str(module))
    z = np.random.default_rng(42).standard_normal((5, 128, 2))
    np.testing.assert_array_equal(functions["select"](z), select(z))
    assert functions["normalize"]("ПрИвЕт, МИР!") == "привет мир"
    text = g.prompt("?", "x" * 300 + "ABC" + "y" * 300, 300, 303)
    assert "ABC" in text and "x" * 241 not in text and "y" * 241 not in text
    assert text.endswith("</think>\n\n")
    compile(cell(), "joint_cell.py", "exec")


def test_joint_report_and_pairing():
    rows = []
    for i in range(g.N):
        fields = {
            "qid": str(i),
            "match": {
                "top5": [1, 2, 3, 4, 5],
                "doc": 3,
                "span": [0, 3],
                "tokens": 41,
                "new_tokens": g.NEW_TOKENS,
                **{name + "_sha256": "aa" * 32 for name in ("output", "prompt", "answer")},
            },
            "order": g.ORDER[:: (-1 if i % 2 else 1)],
            "max_abs_logit_error": 0.00001,
        }
        for name, value in (("native", 3.0), ("scan", 1.0)):
            fields[name] = {s: 1.0 for s in g.STAGES}
            fields[name].update(reader=value, total=value + 4.0)
        rows.append(fields)
    report = {
        "rows": rows,
        "summary": g.summary(rows),
        "models": g.REVISIONS,
        "index_shape": [240, 384],
        "gdn_checkpoint": "fa1c511ed6e6f5625cd726d39ce2e239c8d95c17ae395746d61f43f074df53b1",
        "seed": g.SEED,
        "qwen_tokens": g.NEW_TOKENS,
        "warmup": 2,
    }
    assert report["summary"]["total"]["paired_speedup"] == 1.4
    assert report["summary"]["reader"]["paired_speedup"] == 3.0
    verify(report)
    rows.reverse()
    with pytest.raises(ValueError, match="order"):
        verify(report)

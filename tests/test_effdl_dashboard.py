"""Recompute the charts from the recorded benchmark, transfer and Triton data."""

import gzip
import json
from statistics import median

import pytest

from scripts import effdl_dashboard as panel


@pytest.fixture(scope="module")
def data():
    return panel.collect()


def test_layer_controls_match_the_original_audit(data):
    audit = json.loads((panel.audit.OUT / "summary.json").read_bytes())
    assert len(data["models"]) == 13
    for name, m in data["models"].items():
        source = audit["models"][name]
        assert list(m["points"]) == [str(512 * 2**n) for n in range(8)]
        assert m["copy"] == source["selective_copy"]["final_acc"]
        if m["mqar"]:
            assert m["mqar"] == source["mqar"]["final_acc"]
        else:
            assert name in {"full_attn_gqa", "full_attn_mqa"}
        for n, key in (("512", "forward_512"), ("8192", "forward_8192"), ("65536", "forward")):
            assert m["points"][n]["forward"] == source["layer"][key]["latency_ms_median"]
        assert m["points"]["65536"]["state"] == source["layer"]["prefill"]["state_bytes_per_sample"]


def test_routing_is_distinct_from_reading(data):
    report = data["xquad"]
    assert report["n"] == 1190 and report["routed"] == 93
    assert "matched" in report["reading"] and "matched" not in report["documents"]
    lin = report["documents"]["linear_attn"]
    assert lin["saved_calls"] == 41 and lin["early"]["correct"] == 1173
    assert lin["early_vs_forward"]["ci95"][0] < 0 < lin["early_vs_forward"]["ci95"][1]
    assert "weights" not in report


def test_raw_medians_for_every_triton_run(data):
    out = data["kernels"]
    assert len(out) == 13
    for mode in ("graph", "eager"):
        for run in (1, 2):
            path = panel.ROOT / "results/gdn_prep" / f"paired_{mode}_run{run}.jsonl.gz"
            with gzip.open(path) as stream:
                next(stream)
                rows = list(map(json.loads, stream))
            assert len(rows) == 52
            for row in rows:
                p = row["params"]
                shape = f"B{p['batch_size']} · {p['seq_len']} · {p['heads']}×{p['head_dim']}"
                values = out[shape][mode][row["mode"]][run - 1]
                for impl in ("fla", "fused_prep", "fused_strided"):
                    assert values[impl] == median(row["implementations"][impl]["samples_ms"])
                    if impl != "fla":
                        samples = row["implementations"]
                        assert values["paired"][impl] == median(
                            a / b
                            for a, b in zip(
                                samples["fla"]["samples_ms"],
                                samples[impl]["samples_ms"],
                                strict=True,
                            )
                        )


def test_self_contained_html(tmp_path, monkeypatch, data):
    model = data["models"]["gated_deltanet"] | {"name": "</script><img src=x>"}
    payload = data | {"models": data["models"] | {"gated_deltanet": model}}
    monkeypatch.setattr(panel, "collect", lambda: payload)
    target = tmp_path / "панель.html"
    panel.main(["--output", str(target)])
    page = target.read_text(encoding="utf-8")
    contents = page.split('<script type="application/json" id="data">')[1].split("</script>")[0]
    assert json.loads(contents) == payload
    assert "default-src 'none'" in page and "innerHTML" not in page
    assert "<img" not in page and "<script src" not in page and "fetch(" not in page


def test_all_policies_and_native_series(data):
    assert len(data["policies"]) == 10
    winner = data["policies"]["linear_attn_unanimous"]
    assert winner["calls"] == 61 and winner["metrics"]["correct"] == 1175
    assert winner["gap_only"]["correct"] == 1173
    assert winner["vs_gap"]["ci95"][0] < 0 < winner["vs_gap"]["ci95"][1]
    assert set(data["native"]) == {"cpu", "mps"}
    for device, shapes in data["native"].items():
        assert len(shapes) == 8
        expected = 2.14 if device == "cpu" else 1.66
        assert round(shapes["reader_128"]["paired"]["median_speedup"], 2) == expected

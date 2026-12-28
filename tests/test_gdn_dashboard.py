"""Offline dashboard contract tests. No models, CUDA context, web access or API calls."""

import json
import shutil

import pytest

from scripts import gdn_dashboard as panel


def pipeline_fixture():
    return {
        "retrieval": {
            "standard": {
                "seconds": 120.1,
                "ndcg10": 0.97,
                "tokens": 10000,
                "calls": 61,
                "correct": 1100,
            },
            "compressed": {
                "seconds": 100.2,
                "ndcg10": 0.96,
                "tokens": 6000,
                "calls": 61,
                "correct": 1090,
            },
        },
        "answers": {
            "standard": {"seconds": 42.1, "em": 0.5, "f1": 0.75},
            "compressed": {"seconds": 39.8, "em": 0.48, "f1": 0.74},
            "memory": {"seconds": 12.3, "em": 0.1, "f1": 0.2},
        },
    }


def test_dual_routing_studies_and_first_stage_costs():
    data = panel.collect()
    assert len(data["search"]) == 17
    assert data["search"]["blend_ppr"]["ndcg10_minus_ref"]["ci95"][0] < 0
    docs = data["docs"]
    assert docs["methods"]["gdn_challenge"]["calls"] == 63
    assert docs["comparisons"]["gdn_challenge"]["linear"]["loss_first"] == 1
    assert docs["comparisons"]["gdn_tail"]["bge_tail"]["changed_first"] == 0
    assert data["reading"]["comparisons"]["gated_deltanet_reader"]["linear"]["loss_first"] == 4
    assert "changed_gold_rank" not in json.dumps(data)


def test_validate_paired_effects():
    source = panel.read(panel.ROOT / "results/effdl/gdn_reading.json")
    source["comparisons"]["gated_deltanet_reader"]["linear"]["article"]["delta"] += 0.1
    with pytest.raises(ValueError, match="Inconsistent"):
        panel.route(source)


def test_optional_inputs_are_loaded_only_if_present(tmp_path):
    root = panel.ROOT / "results"
    (tmp_path / "effdl").mkdir()
    for f in ("representation_controls.json", "effdl/gdn_xquad.json", "effdl/gdn_reading.json"):
        shutil.copyfile(root / f, tmp_path / f)
    data = panel.collect(tmp_path)
    assert not data["cuda"] and "pipeline" not in data
    sample = pipeline_fixture()
    sample["answers"]["standard"]["quote"] = "PRIVATE"
    (tmp_path / "effdl/pipeline.json").write_text(json.dumps(sample))
    data = panel.collect(tmp_path)
    assert data["pipeline"] == pipeline_fixture()
    assert "PRIVATE" not in panel.render(data)
    sample["answers"]["compressed"]["f1"] = 74
    with pytest.raises(ValueError, match="fractions"):
        panel.pipeline_series(sample)


@pytest.mark.parametrize(
    ("filename", "trained", "expected"),
    [("gdn_colab_raw.json", False, 16), ("gdn_qa_raw.json", True, 4)],
)
def test_cuda_timings_and_ratios_from_samples(filename, trained, expected):
    raw = panel.read(panel.ROOT / "results/colab" / filename)
    out = panel.cuda_series(raw, trained)
    assert len(out["rows"]) == expected and out["failed"] == 0
    assert ("mixer" in out["rows"][0]) == trained
    assert "us" not in out["rows"][0]["reader"]
    raw["rows"][0]["prepare"]["paired_over_v2_median_ci95"]["torch"][1] += 0.01
    with pytest.raises(ValueError, match="Inconsistent"):
        panel.cuda_series(raw, trained)


def test_output_is_self_contained_and_text_safe(tmp_path, monkeypatch):
    data = panel.collect()
    data["cuda"]["qa"]["gpu"] = "</script><img src=x>"
    monkeypatch.setattr(panel, "collect", lambda **kwargs: data)
    target = tmp_path / "защита.html"
    panel.main(["--output", str(target)])
    page = target.read_text(encoding="utf-8")
    payload = page.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(payload) == data
    assert "default-src 'none'" in page and "innerHTML" not in page
    assert "<img" not in page and "<script src" not in page and "fetch(" not in page


def test_trained_scan_same_payload_and_independent_bases():
    cuda = panel.collect()["cuda"]
    assert cuda["scan"]["gpu"] == cuda["qa"]["gpu"]
    rows = cuda["scan"]["rows"]
    assert [(r["mode"], r["batch"]) for r in rows] == [
        ("eager", 1),
        ("eager", 5),
        ("graph", 1),
        ("graph", 5),
    ]
    assert all(r["length"] == 128 and r["dtype"] == "fp32" for r in rows)
    b5 = rows[1]["reader"]
    assert b5["ratios"]["native"][0] == pytest.approx(5.45106)
    assert b5["ratios"]["packed"][0] == pytest.approx(5.1594)
    assert rows[-1]["reader"]["ratios"]["native"][0] == pytest.approx(2.2735, rel=1e-4)
    prep = next(r for r in cuda["qa"]["rows"] if r["batch"] == 5 and r["dtype"] == "fp32")
    _, low, high = prep["reader"]["ratios"]["torch"]
    assert low < 1 < high


def test_scan_rejects_bad_parity_or_mismatched_times():
    raw = panel.read(panel.ROOT / "results/colab/gdn_scan_raw.json")
    raw["rows"][0]["reader"]["over_scan"]["native"][1] += 0.1
    with pytest.raises(ValueError, match="wrong scan interval"):
        panel.scan_series(raw)

"""Small offline fixtures for the standalone HTML export."""

import json
from hashlib import sha256

import pytest

from scripts.export_review import citation, diagnostic, render, standard


def test_citation_and_html_boundaries():
    docs = ["Здесь ответ."]
    assert citation(docs, {"doc": 0, "start": 6, "length": 5}) == "ответ"
    assert citation(docs, {"doc": 0, "start": -1, "length": 0}) == ""
    with pytest.raises(ValueError):
        citation(docs, {"doc": 0, "start": 11, "length": 8})
    data = {"docs": {0: "</script><p>quoted & escaped</p>"}, "sets": []}
    html = render(data)
    assert "</script><p>" not in html
    payload = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(payload)["docs"]["0"] == data["docs"][0]
    assert "default-src 'none'" in html


def test_comparison_supports_distinct_runs_and_deduplicates_same_model(tmp_path):
    docs = ["Здесь ответ."]
    rows = [{"id": 100, "question": "Где?", "answers": {"text": ["Здесь"], "answer_start": [0]}}]
    entry = {"doc": 0, "start": 0, "length": 5, "em": 1.0, "f1": 1.0}
    model_ids = ["qwen3.8-27b", "qwen3.6-27b"]
    for folder, model in zip([tmp_path, tmp_path / "qwen36"], model_ids, strict=True):
        folder.mkdir(exist_ok=True)
        summary = {"model": model, "n": 1, "methods": {"oracle": {"em": 1, "f1": 1, "hit1": 1}}}
        record = {"id": 100, "doc": 0, "methods": {"oracle": entry}}
        (folder / "qa.json").write_text(json.dumps(summary))
        (folder / "qa_spans.jsonl").write_text(json.dumps(record))
    assert list(standard(docs, rows, [0], tmp_path)["runs"]) == model_ids
    (tmp_path / "qa.json").write_text((tmp_path / "qwen36" / "qa.json").read_text())
    assert list(standard(docs, rows, [0], tmp_path)["runs"]) == [model_ids[1]]


def test_diagnostic_labels_are_bound_to_source_and_run(tmp_path):
    docs = ["Здесь ответ."]
    labels = tmp_path / "labels.jsonl"
    row = {
        "question": "Где?",
        "doc": 0,
        "start": 0,
        "length": 5,
        "sha256": sha256(docs[0].encode()).hexdigest(),
    }
    labels.write_text(json.dumps(row))
    entry = {"doc": 0, "start": -1, "length": 0, "em": 0.0, "f1": 0.0}
    experiment = {
        "labels_sha256": sha256(labels.read_bytes()).hexdigest(),
        "model": "qwen3.8-27b",
        "summary": {"n": 1, "methods": {"agent": {"em": 0, "f1": 0, "hit1": 1}}},
        "records": [{"methods": {"agent": entry}}],
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(experiment))
    assert diagnostic(docs, path, labels)["labels"][0]["answers"] == ["Здесь"]
    with pytest.raises(ValueError, match="Invalid diagnostic reference"):
        diagnostic(["Другой абзац."], path, labels)
    labels.write_text("{}")
    with pytest.raises(ValueError, match="Questions do not match"):
        diagnostic(docs, path, labels)

"""Small synthetic fixtures for the independent, label-free retrieval path."""

import hashlib
import io
import json

import numpy as np
import pytest

from scripts import xquad_blind as blind


def fixture_files(monkeypatch, reverse_ids=False):
    docs = [
        {"_id": f"external-{239 - i if reverse_ids else i}", "text": f"абзац {i:03d}", "title": ""}
        for i in reversed(range(240))
    ]
    # Deliberate duplicates in text. Keep a separate row for every ID.
    queries = [
        {"_id": f"q{1189 - i if reverse_ids else i}", "text": f"вопрос {i % 40:03d}"}
        for i in range(1190)
    ]
    files = {
        name: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        for name, rows in (("corpus.jsonl", docs), ("queries.jsonl", queries))
    }
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    monkeypatch.setattr(blind.xquad_trec, "FILES", hashes)
    return files


def test_rebuild_uses_only_two_pinned_inputs_and_text_features(monkeypatch, tmp_path):
    files = fixture_files(monkeypatch)
    calls = []

    class Response:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    def request(url, timeout):
        name = url.removeprefix(blind.xquad_trec.REPO)
        calls.append(name)
        return Response(files[name])

    class Encoder:
        def __init__(self, device):
            assert device is None

        def encode(self, texts, role):
            prefix = {"passage": "абзац ", "query": "вопрос "}[role]
            assert all(t.startswith(prefix) for t in texts)
            # Zero vectors create ties. Lexical overlap alone determines the top hit.
            return np.zeros((len(texts), 2), dtype=np.float32)

    def e5_only(groups):
        assert groups == ("e5",)

    monkeypatch.setattr(blind.xquad_trec.requests, "get", request)
    monkeypatch.setattr(blind, "Encoder", Encoder)
    monkeypatch.setattr(blind, "download", e5_only)
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("opened a ranking archive"))
    result = blind.build(tmp_path)
    assert calls == ["corpus.jsonl", "queries.jsonl"]
    assert result.docs[0] == "абзац 000" and result.doc_ids[0] == "external-0"
    assert result.questions[0] == result.questions[40] and result.qids[0] != result.qids[40]
    assert result.scores.shape == result.ids.shape == (1190, 50)
    assert np.isfinite(result.scores).all()
    np.testing.assert_array_equal(result.ids[:, 0], np.arange(1190) % 40)
    np.testing.assert_array_equal(result.ids[0, 1:], blind.trec_order(240)[:49])

    files = fixture_files(monkeypatch, reverse_ids=True)
    other = blind.build(tmp_path)
    assert other.qids != result.qids and other.doc_ids != result.doc_ids
    np.testing.assert_array_equal(result.ids, other.ids)
    np.testing.assert_array_equal(result.scores, other.scores)


def test_local_source_bytes_verified_before_use(monkeypatch, tmp_path):
    files = fixture_files(monkeypatch)
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(blind.xquad_trec, "fetch", lambda *a: pytest.fail("unexpected network"))
    assert len(blind.sources(tmp_path)[0]) == 240
    (tmp_path / "queries.jsonl").write_bytes(files["queries.jsonl"] + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        blind.sources(tmp_path)
    with pytest.raises(ValueError, match="Unexpected input"):
        blind._records("dev.tsv", tmp_path)


def test_posthoc_check_aligns_question_ids_and_compares_both_arrays():
    first = np.array([[0, 1], [1, 0]])
    scores = np.array([[0.9, 0.1], [0.8, 0.2]])
    built = blind.Candidates(["а", "б"], ["a", "b"], ["?", "?"], ["x", "y"], first, scores)

    def archive(qids=("y", "x"), ids=first[::-1], values=scores[::-1]):
        data = io.BytesIO()
        np.savez(data, qid=qids, ids=ids, scores=values)
        data.seek(0)
        return data

    report = blind.compare(built, archive())
    assert report["reordered_rows"] == 2 and report["max_score_difference"] == 0
    with pytest.raises(ValueError, match="Question IDs"):
        blind.compare(built, archive(qids=["y", "y"]))
    with pytest.raises(AssertionError):
        blind.compare(built, archive(ids=first))
    with pytest.raises(AssertionError):
        blind.compare(built, archive(values=scores))

import json

import numpy as np
import pytest

from src.experiment import strong_qa as reader
from src.experiment.data import CACHE, partition
from src.experiment.metrics import qa_metrics
from src.experiment.qa_cache import sample


def test_span_is_confined_to_context_and_length_limit():
    n = reader.MAX_ANSWER + 5
    seq = [None, 0, None] + [1] * (n - 4) + [None]
    offsets = [(0, 0), (0, 12), (0, 0)] + [(j * 2, j * 2 + 1) for j in range(n - 4)] + [(0, 0)]
    start = np.zeros(n)
    end = np.zeros(n)
    start[1] = end[-1] = 100  # Never read from the question or separator.
    start[3] = 50
    end[-2] = 40  # One token too distant from the best start.
    end[5] = 30
    assert reader.best_span(start, end, offsets, seq) == (80, 0, 5)
    with pytest.raises(ValueError):
        reader.best_span(start, end, offsets, [0] * n)


def test_prefix_preserves_original_offsets():
    passage = "  Предисловие — " + "слово\t" * 125 + "вывод."
    assert reader.prefix(passage + "\nдальше") == passage
    assert reader.prefix("  Короткий   текст.   ") == "  Короткий   текст."


def test_scorers_do_not_conflate_unicode_and_ascii_punctuation():
    assert reader.squad_v1("«Москва»", ["Москва"]) == (0.0, 0.0)
    assert qa_metrics("«Москва»", ["Москва"]) == (1.0, 1.0)
    assert reader.squad_v1("The Moon!", ["moon"]) == (1.0, 1.0)
    assert reader.squad_v1("Москва и Москва", ["Москва"]) == (0.0, 0.5)


def test_strong_reader_artifacts():
    summary = json.loads((reader.OUT / "strong_qa.json").read_text())
    spans = reader.OUT / "strong_qa.npz"
    assert summary["model"] == reader.MODEL
    assert summary["revision"] == reader.REVISION
    assert summary["sha256"] == reader.SHA256
    assert summary["spans_sha256"] == reader.digest(spans)
    assert summary["cascade_sha256"] == reader.digest(reader.CASCADE)
    assert summary["labels_sha256"] == reader.digest(reader.LABELS)
    assert summary["columns"] == ["doc", "start", "length"]
    gold = np.load(reader.OUT / "retrieval_top10.npz")["gold"]
    ids = sample(len(gold))
    selected = np.load(reader.CASCADE)["ordered"][ids, 0]
    labels = [json.loads(row) for row in reader.LABELS.read_text().splitlines()]
    q64 = np.array([label["doc"] for label in labels])
    expected = {
        "oracle": gold,
        "oracle128": gold,
        "oracle512": gold[ids],
        "cascade512": selected,
        "cascade512_128": selected,
        "questions64": q64,
        "questions64_128": q64,
    }
    with np.load(spans) as data:
        assert set(data) == set(expected) == set(summary["summary"])
        for key, sources in expected.items():
            assert data[key].shape == (len(sources), 3)
            assert data[key].dtype == np.int32
            assert (data[key][:, 1] >= 0).all() and (data[key][:, 2] > 0).all()
            np.testing.assert_array_equal(data[key][:, 0], sources)
        np.testing.assert_array_equal(data["oracle"][ids], data["oracle512"])
        hits = selected == gold[ids]
        for left, right in [("oracle", "cascade512"), ("oracle128", "cascade512_128")]:
            np.testing.assert_array_equal(data[left][ids][hits], data[right][hits])


def test_reader_scores_recomputed_offline():
    if not (CACHE / "sberquad" / "validation.parquet").exists():
        pytest.skip("Run python -m src.experiment.data for a full citation audit")
    docs, rows, gold = partition("validation")
    ids = sample(len(gold))
    summary = json.loads((reader.OUT / "strong_qa.json").read_text())["summary"]
    labels = [json.loads(row) for row in reader.LABELS.read_text().splitlines()]
    with np.load(reader.OUT / "strong_qa.npz") as data:
        for key, stats in summary.items():
            values = []
            for i, (doc, start, length) in enumerate(data[key]):
                passage = docs[doc]
                assert 0 <= start < start + length <= len(passage)
                answer = passage[start : start + length]
                if key.endswith("128"):
                    assert start + length <= len(reader.prefix(passage))
                if key.startswith("questions64"):
                    label = labels[i]
                    offset = label["start"]
                    source = label["doc"]
                    references = [docs[source][offset : offset + label["length"]]]
                else:
                    ix = ids[i] if "512" in key else i
                    references = rows[ix]["answers"]["text"]
                    source = gold[ix]
                values.append(
                    (
                        doc == source,
                        answer in references,
                        *qa_metrics(answer, references),
                        *reader.squad_v1(answer, references),
                    )
                )
            assert len(values) == stats["n"]
            names = ["hit1", "raw_accuracy", "em", "f1", "squad_v1_em", "squad_v1_f1"]
            np.testing.assert_allclose(
                np.mean(values, axis=0), [stats[k] for k in names], atol=1e-12
            )


def test_paired_reader_comparison():
    if not (CACHE / "sberquad" / "train.parquet").exists():
        pytest.skip("Run python -m src.experiment.data to compare the saved spans")
    summary = json.loads((reader.OUT / "strong_qa.json").read_text())["summary"]
    stats = reader.compare_qwen()
    assert stats == json.loads((reader.OUT / "strong_comparison.json").read_text())
    expected = {}
    for folder in (reader.OUT, reader.OUT / "qwen36"):
        known = json.loads((folder / "qa.json").read_text())
        expected["oracle512_minus_" + known["model"]] = (
            summary["oracle512"]["f1"] - known["methods"]["oracle"]["f1"]
        )
        cascade = folder / "local_cascade_qa.json"
        if cascade.is_file():
            routed = json.loads(cascade.read_text())
            expected["cascade512_minus_" + routed["model"]] = (
                summary["cascade512"]["f1"] - routed["metrics"]["f1"]
            )
    assert set(stats) == set(expected)
    for name, delta in expected.items():
        assert stats[name]["delta"] == pytest.approx(delta)
        assert stats[name]["wins"] + stats[name]["losses"] <= 512

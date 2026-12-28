import numpy as np
import pytest

from src.experiment.data import CACHE
from src.experiment.evaluate import OUT
from src.experiment.verify import verify_qa, verify_readers, verify_retrieval, verify_rus_qa


def test_released_retrieval_runs():
    verify_retrieval()


def test_reader_artifacts():
    cached = (CACHE / "sberquad" / "train.parquet").exists()
    verify_readers(cached)
    if not (OUT / "qa.json").exists():
        pytest.skip("Generate answer predictions first")
    verify_qa(cached)
    verify_rus_qa(cached and (CACHE / "rusbeir" / "corpus.jsonl").is_file())


def test_selective_rerank_preserves_bypassed_queries():
    from src.experiment.cascade import GAP, apply

    x = np.load(OUT / "cascade_inputs.npz")
    positions = np.flatnonzero(x["scores"][:, 0] - x["scores"][:, 1] < GAP)
    np.testing.assert_array_equal(x["rows"], positions)
    ids = apply(x["ids"], x["scores"], positions, x["logits"])
    assert np.all(np.sort(ids) == np.sort(x["ids"]))
    assert len(positions) * 6 == x["logits"].size
    if (CACHE / "rusbeir" / "corpus.jsonl").is_file():
        from src.experiment.benchmark import Copies
        from src.experiment.rusbeir import load

        docs, _, _ = load()
        copies = Copies(docs)
        actual = np.load(OUT / "rusbeir_top10.npz")["cascade"]
        np.testing.assert_array_equal(copies.expand(ids), actual)


def test_expansion_and_preserved_ids():
    from src.experiment.expand import depths

    primary = np.load(OUT / "cascade_inputs.npz")
    extended = np.load(OUT / "expansion.npz")
    ordered = np.load(OUT / "rusbeir_top10.npz")
    limits = depths(primary["logits"])
    routed = limits > 6
    np.testing.assert_array_equal(primary["rows"][routed], extended["rows"])
    np.testing.assert_array_equal(limits[routed], extended["limits"])
    np.testing.assert_array_equal(extended["logits"][:, :6], primary["logits"][routed])
    mask = np.ones(5036, dtype=bool)
    mask[extended["rows"]] = False
    for base, changed in [("cascade", "expanded"), ("joint", "joint_expanded")]:
        np.testing.assert_array_equal(ordered[base][mask], ordered[changed][mask])
    np.testing.assert_array_equal(ordered["expanded"][~mask], ordered["joint_expanded"][~mask])


def test_exported_trec():
    import gzip

    arrays = np.load(OUT / "rusbeir_top10.npz")
    for method in ("expanded", "joint_expanded"):
        with gzip.open(OUT / f"{method}.trec.gz", "rt") as file:
            for i, row in enumerate(arrays[method]):
                for j, entry in enumerate(row):
                    qid, _, doc, rank, score, name = next(file).split()
                    assert int(qid) == arrays["qid"][i] and int(doc) == entry
                    assert name == method and int(rank) == j + 1 and int(score) == 10 - j
            assert not file.read()


def test_fixed_diagnostic_questions():
    from src.experiment.probe import verify

    verify((CACHE / "sberquad" / "train.parquet").exists())


def test_independent_comparison():
    from pathlib import Path

    from src.experiment.choice import check_selected
    from src.experiment.reader_delta import compare
    from src.experiment.verify import read

    check_selected(read("qa.json")["model"])
    check_selected(read("questions64.json")["model"])
    with pytest.raises(ValueError):
        check_selected("incorrect-alias")
    verify_qa(False, Path("qwen36"))
    verify_rus_qa(False, Path("qwen36"))
    assert compare() == read("reader_delta.json")


def test_transferred_cascade():
    from src.experiment.verify import verify_cascade

    verify_cascade((CACHE / "sberquad" / "validation.parquet").exists())


def test_new_questions_preserve_corpus_order():
    """Catch mixing the trec_eval permutation of IDs into the sorted SberQuAD index."""
    from src.experiment.data import partition
    from src.experiment.probe import labels
    from src.experiment.verify import read
    from src.reranker.linear import LinearReranker

    inputs = np.load(OUT / "questions64_candidates.npz")
    rows = read("questions64.json")["records"]
    np.testing.assert_array_equal(inputs["ids"][:, 0], [r["methods"]["rrf"]["doc"] for r in rows])
    if not (CACHE / "sberquad" / "validation.parquet").exists():
        pytest.skip("SberQuAD needed to rebuild candidate features")
    docs, _, _ = partition("validation")
    questions = [row["question"] for row in labels()]
    # Recreate the local model on the original documents, outside AdaptiveSearch.
    top = LinearReranker(docs).rank(questions, inputs["ids"], inputs["bm25"], inputs["dense"])
    np.testing.assert_array_equal(top[:, 0], [r["methods"]["linear"]["doc"] for r in rows])


def test_deployment_decision():
    from pathlib import Path

    from src.experiment.deploy import deployment
    from src.experiment.verify import read, verify_cascade

    verify_cascade((CACHE / "sberquad" / "validation.parquet").exists(), folder=Path("qwen36"))
    assert deployment() == read("deployment.json")


def test_common_shortlist():
    from src.experiment.comparison import verify

    verify(
        (CACHE / "rusbeir" / "corpus.jsonl").exists()
        and (CACHE / "sberquad" / "validation.parquet").exists()
    )


def test_external_transfer():
    from src.experiment import xquad, xquad_budget, xquad_controls
    from src.experiment.verify import read

    xquad.verify(
        (CACHE / "xquad.ru.json").exists() and (CACHE / "sberquad" / "train.parquet").exists()
    )
    with np.load(OUT / "xquad_controls.npz") as controls:
        assert xquad_controls.summarize(controls) == read("xquad_controls.json")
    assert xquad_budget.summarize(np.load(OUT / "xquad_budget.npy")) == read("xquad_budget.json")


def test_external_readers():
    from src.effdl.transfer import verify

    verify((CACHE / "xquad.ru.json").exists())

"""Audit the released EffDL results locally. No network, model loading or fitting."""

import argparse
import json

import numpy as np
import torch

from src.experiment.evaluate import OUT
from src.experiment.probe import labels
from src.experiment.qa_cache import sample

from . import coverage, documents, evaluate, matched, synthetic
from .features import examples
from .train import ARCHS, RUN, SEEDS


def read(name):
    return json.loads((RUN / name).read_text())


def check_spans(spans, values, n, texts=None):
    """Three separate initializations followed by the ensemble of their logits."""
    shape = (len(SEEDS) + 1, n, 2)
    if spans.shape != shape or values.shape != shape or spans.dtype.kind not in "iu":
        raise ValueError(f"Expected {shape} integer intervals and EM/F1 pairs")
    start, end = spans.transpose(2, 0, 1)
    if np.any((start < 0) | (end <= start)):
        raise ValueError("Invalid citation offsets")
    em, f1 = values.transpose(2, 0, 1)
    if not (np.isin(em, (0, 1)) & (em <= f1) & (f1 <= 1)).all():
        raise ValueError("Invalid EM or F1")
    if texts is not None:
        rows, docs = texts
        for intervals, stored in zip(spans, values, strict=True):
            actual = evaluate.metrics(docs, rows, intervals)
            np.testing.assert_allclose(actual, stored, atol=1e-10, rtol=0)


def verify_spans(qid, gold, ordered, with_text=False):
    selected = sample(len(gold))
    probes = labels()
    expected = {
        "validation": (qid, gold),
        "adaptive": (qid[selected], ordered[selected, 0]),
        "new": (np.arange(1, len(probes) + 1), [item["doc"] for item in probes]),
    }
    summaries = {}
    for name, length in evaluate.SETS:
        key = f"{name}_{length}"
        questions, docs = expected[name]
        texts = None
        if with_text:
            rows, passages, ids = examples(name)
            np.testing.assert_array_equal(ids, docs)
            np.testing.assert_array_equal([row["id"] for row in rows], questions)
            texts = rows, passages
        with np.load(RUN / f"{key}.npz") as data:
            np.testing.assert_array_equal(data["qid"], questions)
            np.testing.assert_array_equal(data["doc"], docs)
            scores = {arch: data[arch + "_metrics"] for arch in ARCHS}
            for arch in ARCHS:
                check_spans(data[arch], scores[arch], len(questions), texts)
            summaries[key] = evaluate.summarize(scores, data["doc"])
        if key == "validation_128":
            with np.load(RUN / "matched.npz") as control:
                check_spans(control["spans"], control["metrics"], len(questions), texts)
                np.testing.assert_equal(matched.summarize(control), read("matched.json"))
    np.testing.assert_equal(summaries, read("span_results.json"))
    print("Verified span scores, matched MHA, question order and paired comparisons.")


def verify_coverage(n, with_masks=False):
    saved = read("coverage.json")
    np.testing.assert_equal(saved["n"], n)
    masks = coverage.unpack(saved)
    if with_masks:
        recomputed = coverage.compute_masks()
        for length in coverage.WINDOWS:
            np.testing.assert_array_equal(masks[length], recomputed[length])
    np.testing.assert_equal(coverage.summarize(masks), saved)
    print("Verified all four windows and the common cohort of", saved["common_n"], "questions.")


def verify_documents(n, candidates, depth):
    if (
        candidates.shape != (n, 6)
        or depth.shape != (n,)
        or not np.isin(depth, (0, 6, 20, 50)).all()
    ):
        raise ValueError("Invalid shortlist or routing depth")
    routed = candidates[depth > 0]
    if not len(routed) or (routed < 0).any() or (np.diff(np.sort(routed, axis=1)) == 0).any():
        raise ValueError("Expected distinct nonnegative IDs for each routed query")
    scores = {}
    for arch in ARCHS:
        values = np.load(RUN / f"routed_{arch}.npy")
        if values.shape != (len(SEEDS), len(routed), 6) or not np.isfinite(values).all():
            raise ValueError(f"Invalid document logits for {arch}")
        scores[arch] = values
    np.testing.assert_equal(documents.summarize(scores), read("document_results.json"))
    print("Verified document scores for", len(routed), "routed questions and all", n, "questions.")


def check_accuracy(row, total):
    hits = row["hits"]
    if not isinstance(hits, int) or not 0 <= hits <= total or row["targets"] != total:
        raise ValueError("Invalid count of scored tokens")
    np.testing.assert_equal(row["accuracy"], hits / total)
    if not 0 <= row["loss"] < np.inf:
        raise ValueError("Invalid synthetic loss")


def verify_synthetic(report):
    """Recreate the frequency baseline and audit all counters, not the learned predictions."""
    config = report["config"]
    lengths = synthetic.LENGTHS
    runs = report["runs"]
    tasks = ("mqar", "selective_copy")
    params = {"full_attn": 264192, "linear_attn": 264256, "gated_deltanet": 302160}
    np.testing.assert_equal(
        sorted((r["task"], r["arch"]) for r in runs),
        sorted((task, arch) for task in tasks for arch in params),
    )
    expected = {
        "width": 128,
        "layers": 2,
        "head_dim": 32,
        "batch": synthetic.BATCH,
        "steps": synthetic.STEPS,
        "lr": synthetic.LR,
        "warmup": synthetic.WARMUP,
        "decay": synthetic.DECAY,
        "test_batches": synthetic.EVAL_BATCHES,
        "training_length": lengths[0],
        "test_lengths": list(lengths),
        "training_seed": 0,
        "validation_seed": 1,
        "test_seed": 2,
        "mqar": {"vocab": 64, "pairs": 4, "queries": 4},
        "selective_copy": {"data_vocab": 16, "tokens": 4},
    }
    np.testing.assert_equal({k: config[k] for k in expected}, expected)
    for record in runs:
        np.testing.assert_equal(record["non_embedding_params"], params[record["arch"]])
        np.testing.assert_equal(
            [x["step"] for x in record["curve"]], list(range(500, synthetic.STEPS + 1, 500))
        )
        for step in record["curve"]:
            if not 0 <= step["train_batch_loss"] < np.inf:
                raise ValueError("Invalid training loss")
            check_accuracy(step["validation"], synthetic.BATCH * 8 * 4)
        np.testing.assert_equal(sorted(map(int, record["test"])), list(lengths))
        for row in record["test"].values():
            check_accuracy(row, synthetic.BATCH * synthetic.EVAL_BATCHES * 4)
    baseline = {task: synthetic.frequent_value(task) for task in tasks}
    np.testing.assert_equal(report["frequent_value"], baseline)
    print("Verified six synthetic runs, token counts, accuracy and frequency baseline.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-text", action="store_true", help="rescore offsets from local SberQuAD"
    )
    parser.add_argument(
        "--with-masks",
        action="store_true",
        help="also recompute answer availability from cached validation word boundaries",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    with (
        np.load(OUT / "retrieval_top10.npz") as reference,
        np.load(OUT / "local_cascade.npz") as data,
    ):
        gold, qid = reference["gold"], reference["qid"]
        np.testing.assert_equal(len(np.unique(qid)), len(gold))
        verify_spans(qid, gold, data["ordered"], args.with_text or args.with_masks)
        verify_coverage(len(qid), args.with_masks)
        verify_documents(len(qid), data["ids"][:, :6], data["depth"])
    verify_synthetic(json.loads((OUT / "effdl_synthetic.json").read_text()))


if __name__ == "__main__":
    main()

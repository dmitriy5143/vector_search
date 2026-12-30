"""Recalculate the released numbers without downloading weights or starting an LLM."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import partition
from .evaluate import METHODS, OUT
from .metrics import per_question, qa_metrics
from .qa_cache import sample


def read(name):
    return json.loads((OUT / name).read_text())


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def reference_coverage(docs, questions, gold):
    """Diagnose the quote filter on reference strings, independently of any LLM."""
    from .reader import extract_span

    counts = {"exact": 0, "case_only": 0, "formatting": 0, "unmatched": 0}
    for question, index in zip(questions, gold, strict=True):
        doc = docs[index]
        refs = question["answers"]["text"]
        text = refs[0]
        span = extract_span(text, doc)
        if not span:
            counts["unmatched"] += 1
            continue
        if span not in doc or qa_metrics(span, refs)[0] != 1:
            raise ValueError(f"Different meaning after normalizing reference {question['id']}")
        if text in doc:
            counts["exact"] += 1
        elif text.casefold() in doc.casefold():
            counts["case_only"] += 1
        else:
            counts["formatting"] += 1
    return counts


def verify_retrieval():
    archive = np.load(OUT / "retrieval_top10.npz")
    legacy = np.load(OUT / "legacy_top10.npz")
    results = read("retrieval.json")
    gold = archive["gold"]
    for field in ("qid", "gold", "legacy", "legacy_ce"):
        np.testing.assert_array_equal(archive[field], legacy[field])
    for name in METHODS:
        ids = archive[name]
        assert ids.shape == (len(gold), 10)
        assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        for key, values in per_question(ids, gold).items():
            check(values.mean(), results["all"][name][key])
    rus = np.load(OUT / "rusbeir_top10.npz")
    for name, metrics in read("rusbeir.json")["methods"].items():
        values = per_question(rus[name], rus["gold"])
        for field in ("hit10", "ndcg10"):
            check(values[field].mean(), metrics[field])
    print("SberQuAD and RusBEIR ranking metrics verified.")


def span(context, record):
    start, size = record["start"], record["length"]
    if start == -1:
        assert size == 0
        return ""
    assert start >= 0 and size > 0 and start + size <= len(context)
    return context[start : start + size]


def verify_qa(with_text, folder=Path(".")):
    summary = read(folder / "qa.json")
    archive = np.load(OUT / "retrieval_top10.npz")
    gold = archive["gold"]
    ids = sample(len(gold), summary["n"])
    data = [json.loads(line) for line in (OUT / folder / "qa_spans.jsonl").read_text().splitlines()]
    assert len(data) == len(ids)
    if with_text:
        docs, questions, refs = partition("validation")
        np.testing.assert_array_equal(gold, refs)
    for method, metrics in summary["methods"].items():
        entries = [item["methods"][method] for item in data]
        for i, item, entry in zip(ids, data, entries, strict=True):
            assert archive["qid"][i] == item["id"] and item["doc"] == gold[i]
            assert entry["doc"] == (gold[i] if method == "oracle" else archive[method][i, 0])
            if with_text:
                assert questions[i]["id"] == item["id"]
                prediction = span(docs[entry["doc"]], entry)
                check(
                    qa_metrics(prediction, questions[i]["answers"]["text"]),
                    [entry["em"], entry["f1"]],
                )
        for field in ("em", "f1"):
            check(np.mean([x[field] for x in entries]), metrics[field])
        check(sum(not x["length"] for x in entries), metrics["abstentions"])
        check(
            np.mean([x["doc"] == g for x, g in zip(entries, gold[ids], strict=False)]),
            metrics["hit1"],
        )
        check(
            sum(x["length"] > 0 and x["doc"] != g for x, g in zip(entries, gold[ids], strict=True)),
            metrics["nonempty_wrong_doc"],
        )
    print(summary["model"], "QA sample, sources, EM and F1 verified.")


def verify_rus_qa(with_text, folder=Path(".")):
    summary = read(folder / "rusbeir_qa.json")
    assert summary["model"] == read(folder / "qa.json")["model"]
    records = [
        json.loads(line) for line in (OUT / folder / "rusbeir_spans.jsonl").read_text().splitlines()
    ]
    archive = np.load(OUT / "rusbeir_top10.npz")
    if with_text:
        from . import rusbeir
        from .data import rows

        docs, _, gold = rusbeir.load()
        questions = rows("validation")
    for method, result in summary["methods"].items():
        selected = [x for x in records if x["method"] == method]
        assert len(selected) == summary["n"]
        for i, record in zip(sample(len(archive["gold"])), selected, strict=True):
            assert archive["qid"][i] == record["qid"]
            assert archive[method][i, 0] == record["doc"]
            if with_text:
                assert record["same_text"] == (docs[gold[i]] == docs[record["doc"]])
                answer = span(docs[record["doc"]], record)
                check(
                    qa_metrics(answer, questions[i]["answers"]["text"]),
                    [record["em"], record["f1"]],
                )
        for key in ("em", "f1", "same_text"):
            check(np.mean([x[key] for x in selected]), result[key])
        check(sum(not x["length"] for x in selected), result["abstentions"])
    print("RusBEIR answers verified.")


def verify_cascade(with_text=False, retrieval_only=False, folder=Path(".")):
    from .local_cascade import rank, summarize

    data = dict(np.load(OUT / "local_cascade.npz"))
    ordered = data.pop("ordered")
    depth = data["depth"]
    assert np.isin(depth, [0, 6, 20, 50]).all()
    np.testing.assert_array_equal(
        np.isfinite(data["logits"]), np.arange(50)[None, :] < depth[:, None]
    )
    gap = data["blend"][:, 0] - data["blend"][:, 1]
    confidence = data["logits"][:, :6].max(axis=1)
    np.testing.assert_array_equal(
        depth,
        np.where(gap >= 0.35, 0, np.where(confidence < 0, 50, np.where(confidence < 2, 20, 6))),
    )
    np.testing.assert_array_equal(ordered, rank(**data))
    assert summarize(ordered, depth) == read("local_cascade.json")
    if retrieval_only:
        return
    qa = read(folder / "local_cascade_qa.json")
    assert qa["model"] == read(folder / "qa.json")["model"]
    reference = np.load(OUT / "retrieval_top10.npz")
    ids = sample(len(ordered))
    records = qa["records"]
    assert qa["n"] == len(records) == len(ids)
    np.testing.assert_array_equal([x["id"] for x in records], reference["qid"][ids])
    np.testing.assert_array_equal([x["doc"] for x in records], ordered[ids, 0])
    check(np.mean(ordered[ids, 0] == reference["gold"][ids]), qa["metrics"]["hit1"])
    for key in ("em", "f1"):
        check(np.mean([x[key] for x in records]), qa["metrics"][key])
    check(sum(x["length"] == 0 for x in records), qa["metrics"]["abstain"])
    if with_text:
        docs, questions, _ = partition("validation")
        for i, x in zip(ids, records, strict=True):
            check(
                qa_metrics(span(docs[x["doc"]], x), questions[i]["answers"]["text"]),
                [x["em"], x["f1"]],
            )
    print("Adaptive ranking and answers verified.")


def verify_readers(with_text):
    if with_text:
        from .select_reader import calibration

        lookup = {row["id"]: row for row in calibration()}
    reference = None
    for path in sorted(OUT.glob("reader_qwen*.json")):
        result = read(path.name)
        records = result["records"]
        if reference is None:
            reference = [row["id"] for row in records]
        assert reference == [row["id"] for row in records]
        if with_text:
            assert list(lookup) == reference
            for record in records:
                x = lookup[record["id"]]
                check(
                    qa_metrics(span(x["context"], record), x["answers"]["text"]),
                    [record["em"], record["f1"]],
                )
        for field in ("em", "f1"):
            check(np.mean([r[field] for r in records]), result["metrics"][field])
        check(sum(not r["length"] for r in records), result["metrics"]["abstain"])
        print(result["model"], result["metrics"]["f1"])
    from .choice import summarize

    assert summarize() == read("selection.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-text", action="store_true", help="reconstruct citations from the SberQuAD cache"
    )
    parser.add_argument("--retrieval-only", action="store_true", help="verify the ranking run only")
    parser.add_argument(
        "--current-only", action="store_true", help="skip historical Qwen3.6 runs after retraining"
    )
    args = parser.parse_args()
    verify_retrieval()
    if args.with_text:
        counts = reference_coverage(*partition("validation"))
        if counts != read("reference_coverage.json")["counts"]:
            raise ValueError(f"SberQuAD reference coverage changed: {counts}")
        print("Reference coverage before generation", counts)
    verify_cascade(args.with_text, args.retrieval_only)
    if not args.retrieval_only:
        from .choice import check_selected
        from .probe import verify as verify_probe

        verify_readers(args.with_text)
        check_selected(read("qa.json")["model"])
        verify_qa(args.with_text)
        verify_rus_qa(args.with_text)
        verify_probe(args.with_text)
        check_selected(read("questions64.json")["model"])
        if not args.current_only:
            from .deploy import deployment
            from .reader_delta import compare

            verify_cascade(args.with_text, folder=Path("qwen36"))
            assert deployment() == read("deployment.json")
            verify_qa(args.with_text, Path("qwen36"))
            verify_rus_qa(args.with_text, Path("qwen36"))
            if (OUT / "reader_delta.json").exists():
                assert compare() == read("reader_delta.json")

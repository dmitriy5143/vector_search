"""Offline cross-checks for the Colab joint latency report."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.colab.benchmark import REVISION
from scripts.gpu_joint import EXTENDED, NEW_TOKENS, ORDER, REVISIONS, SEED, N, prompt, summary

RESULTS = Path(__file__).resolve().parents[1] / "results"


def fixed_inputs(offset, count):
    """The measured rows follow two warm-ups within each fixed permutation slice."""
    with np.load(RESULTS / "xquad.npz", allow_pickle=False) as archive:
        qids = sorted(archive["qid"].tolist())
    docs = json.loads((RESULTS / "xquad_document_ids.json").read_text())
    if (
        len(set(qids)) != len(qids)
        or len(qids) != 1190
        or len(set(docs)) != 240
        or len(docs) != 240
    ):
        raise ValueError("Malformed archived input identifiers")
    order = np.random.default_rng(SEED).permutation(qids)
    return order[offset + 2 : offset + 2 + count].tolist(), docs


def check_text(row, corpus, queries):
    from src.effdl.features import boundaries
    from src.effdl.train import SPAN

    match = row["match"]
    text = corpus[match["doc"]]
    start, stop = match["span"]
    words = boundaries(text, 128)
    left = next((i for i, (a, _, _) in enumerate(words) if a == start), None)
    right = next((i for i, (_, b, _) in enumerate(words) if b == stop), None)
    if left is None or right is None or not 0 <= right - left < SPAN:
        raise ValueError("Span outside reader window")
    value = prompt(queries[row["qid"]], text, start, stop)
    if hashlib.sha256(value.encode()).hexdigest() != match["prompt_sha256"]:
        raise ValueError("Prompt differs from the original question and evidence")


def verify(report, *, with_text=False):
    rows = report["rows"]
    n = report.get("count", N)
    if (report.get("offset", 0), n) not in ((0, N), (N + 2, EXTENDED)):
        raise ValueError("Unexpected sample")
    qids, docs = fixed_inputs(report.get("offset", 0), n)
    if with_text:
        from scripts.colab_qa_pack import texts

        corpus, queries = texts("corpus"), texts("queries")
        if set(corpus) != set(docs):
            raise ValueError("Unexpected corpus identifiers")
    if len(rows) != n or len({r["qid"] for r in rows}) != n:
        raise ValueError("Missing or repeated queries")
    if (
        report["index_shape"] != [240, 384]
        or report["models"] != REVISIONS
        or report["seed"] != SEED
        or report["revision"] != REVISION
        or report["gdn_dtype"] != "float32"
        or report["e5_qwen_dtype"] != "float16"
    ):
        raise ValueError("Unexpected corpus or model revision")
    if (
        report["gdn_checkpoint"]
        != "fa1c511ed6e6f5625cd726d39ce2e239c8d95c17ae395746d61f43f074df53b1"
    ):
        raise ValueError("Unexpected reader weights")
    if report["qwen_tokens"] != NEW_TOKENS or report["warmup"] != 2:
        raise ValueError("Unexpected generation budget or warm-up")
    for n, r in enumerate(rows):
        if tuple(r["order"]) != ORDER[:: (-1 if n % 2 else 1)]:
            raise ValueError("Mismatched paired order")
        if r["qid"] != qids[n]:
            raise ValueError("Question IDs do not follow the fixed sample order")
        m = r["match"]
        if (
            len(m["top5"]) != 5
            or len(set(m["top5"])) != 5
            or not set(m["top5"]).issubset(docs)
            or len(m["span"]) != 2
            or not all(type(v) is int for v in m["span"])
            or m["doc"] not in m["top5"]
            or not 0 <= m["span"][0] < m["span"][1]
        ):
            raise ValueError("Invalid source or span")
        if (
            m["new_tokens"] != NEW_TOKENS
            or type(m["tokens"]) is not int
            or m["tokens"] <= 0
            or not 0 <= r["max_abs_logit_error"] <= 1e-3
        ):
            raise ValueError("Invalid token lengths or score discrepancy")
        for key in ("answer_sha256", "prompt_sha256", "output_sha256"):
            if len(bytes.fromhex(m[key])) != 32:
                raise ValueError("Invalid output digest")
        if with_text:
            check_text(r, corpus, queries)
    expected = summary(rows)
    if report["summary"].keys() != expected.keys():
        raise ValueError("Unexpected summary stages")
    for stage, metrics in expected.items():
        saved = report["summary"][stage]
        if saved.keys() != metrics.keys():
            raise ValueError("Missing summary fields")
        for key, value in metrics.items():
            if np.shape(saved[key]) != np.shape(value) or not np.allclose(
                saved[key], value, atol=1e-10, rtol=1e-10
            ):
                raise ValueError("Paired estimates differ from the raw rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--with-text",
        action="store_true",
        help="Reconstruct all prompts with local pinned rus-XQuAD texts",
    )
    args = parser.parse_args()
    data = json.loads(args.file.read_text())
    verify(data, with_text=args.with_text)
    print("Validated", len(data["rows"]), "paired requests.", data["summary"]["total"])

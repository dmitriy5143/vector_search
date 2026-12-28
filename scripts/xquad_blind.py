"""Rebuild the rus-XQuAD Blend top 50 from the two unlabelled HF files.

Run `python -m scripts.xquad_blind` to build only, or add `--verify` to compare
the completed ranking with the released archive. The archive is never needed
to generate candidates. Pinned input files may be supplied via --directory.
The verification uses exact equality with the MPS run. Fresh embeddings from
another device may yield different scores or break near ties differently.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts import xquad_trec
from src.experiment.data import download
from src.experiment.encoder import Encoder
from src.experiment.retrieval import BM25, scale, top
from src.experiment.rusbeir import trec_order

DIRECTORY = Path(".cache/rus-xquad")
RELEASE = Path("results/xquad.npz")


class Candidates(NamedTuple):
    docs: list[str]  # sorted by text
    doc_ids: list[str]  # original external IDs in the same order as docs
    questions: list[str]  # original queries.jsonl order, including repeated questions
    qids: list[str]
    ids: np.ndarray  # [questions, 50] indices into docs
    scores: np.ndarray  # [questions, 50] scores aligned with ids


def _records(name, directory):
    if name not in ("corpus.jsonl", "queries.jsonl"):
        raise ValueError(f"Unexpected input file: {name}")
    path = Path(directory) / name
    checksum = xquad_trec.FILES[name]
    if path.is_file():
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"SHA-256 mismatch for {path}")
        content = raw.decode("utf-8")
    else:
        content = xquad_trec.fetch(xquad_trec.REPO + name, checksum)
    rows = [json.loads(line) for line in content.splitlines()]
    if any(not isinstance(row["text"], str) or not row["text"].strip() for row in rows):
        raise ValueError(f"Empty or invalid text in {name}")
    if len({row["_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate identifier in {name}")
    return rows


def sources(directory=DIRECTORY):
    """Return docs, external doc IDs, questions and question IDs, without labels."""
    corpus = _records("corpus.jsonl", directory)
    queries = _records("queries.jsonl", directory)
    if (len(corpus), len(queries)) != (240, 1190):
        raise ValueError("Unexpected rus-XQuAD split")
    if any(row["title"] for row in corpus) or len({r["text"] for r in corpus}) != len(corpus):
        raise ValueError("Expected distinct passages with empty titles")
    corpus.sort(key=lambda row: row["text"])
    return (
        [r["text"] for r in corpus],
        [r["_id"] for r in corpus],
        [r["text"] for r in queries],
        [r["_id"] for r in queries],
    )


def blend(docs, questions, encoder):
    """Only these two text lists enter retrieval. IDs never enter either encoder."""
    # The released cascade uses Copies on the sorted texts. All texts here are
    # unique, so only its deterministic order for breaking ties is needed.
    order = trec_order(len(docs))
    passages = encoder.encode([docs[i] for i in order], "passage")
    vectors = encoder.encode(questions, "query")
    lexical = BM25(docs)
    ids, scores = [], []
    for start in range(0, len(questions), 96):
        batch = questions[start : start + 96]
        bm = lexical.score(batch)[:, order]
        dense = vectors[start : start + 96] @ passages.T
        mix = 0.6 * scale(bm, top(bm, 100)) + 0.4 * scale(dense, top(dense, 100))
        pool = top(mix, 50)
        ids.append(order[pool])
        scores.append(np.take_along_axis(mix, pool, axis=1))
    ids, scores = np.vstack(ids), np.vstack(scores)
    if ids.shape != (len(questions), 50) or not np.isfinite(scores).all():
        raise ValueError("Incomplete or nonfinite candidate scores")
    return ids, scores


def build(directory=DIRECTORY, device=None):
    """Generate a full shortlist independently of saved predictions or judgments."""
    docs, doc_ids, questions, qids = sources(directory)
    download(("e5",))
    ids, scores = blend(docs, questions, Encoder(device=device))
    return Candidates(docs, doc_ids, questions, qids, ids, scores)


def compare(built, path=RELEASE):
    """Post-hoc check, aligning rows by ID. Load only the three required arrays."""
    with np.load(path, allow_pickle=False) as archive:
        qids = archive["qid"].tolist()
        ids, scores = archive["ids"], archive["scores"]
    index = {qid: i for i, qid in enumerate(built.qids)}
    if len(index) != len(built.qids) or len(qids) != len(index) or set(qids) != index.keys():
        raise ValueError("Question IDs differ between the two runs")
    rows = np.array([index[qid] for qid in qids])
    rebuilt_ids, rebuilt_scores = built.ids[rows], built.scores[rows]
    np.testing.assert_array_equal(rebuilt_ids, ids)
    np.testing.assert_array_equal(rebuilt_scores, scores)
    return {
        "queries": len(rows),
        "reordered_rows": int(np.count_nonzero(rows != np.arange(len(rows)))),
        "matched_candidates": int(ids.size),
        "max_score_difference": float(np.max(np.abs(rebuilt_scores - scores))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    parser.add_argument("--device", help="default follows Encoder (MPS, CUDA, CPU)")
    parser.add_argument("--verify", action="store_true", help="compare only after rebuilding")
    args = parser.parse_args()
    candidates = build(args.directory, args.device)
    print("Rebuilt", len(candidates.qids), "queries against", len(candidates.docs), "passages.")
    if args.verify:
        print(json.dumps(compare(candidates), indent=2))

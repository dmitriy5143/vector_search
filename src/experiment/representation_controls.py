"""Frozen first-stage controls on rus-XQuAD. CPU only, no language model in the timed path."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sqlite3
import tracemalloc
from contextlib import closing
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from .metrics import paired, per_question
from .retrieval import BM25, scale, top

ROOT = Path("results")
INPUT = ROOT / "representation_inputs.npz"
RAW = ROOT / "representation_controls.npz"
REPORT = RAW.with_suffix(".json")
REPS = 3
BATCH = 128
WIDTH = 64
NEIGHBORS = 8
STEPS = 24
MODES = ("e5", "fp16", "int8", "binary", "pca64", "sparse64", "sparse64_both", "ppr")
METHODS = ("bm25", *MODES, *("blend_" + m for m in MODES))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    """Export a replayable numerical snapshot. The original SQLite DB is read-only."""
    from scripts.xquad_trec import FILES

    directory = Path(".cache/rus-xquad")
    for name, digest in FILES.items():
        if sha(directory / name) != digest:
            raise ValueError(f"Incorrect official input {name}")

    def read(name):
        return list(map(json.loads, (directory / name).read_bytes().splitlines()))

    corpus = sorted(read("corpus.jsonl"), key=lambda r: r["text"])
    queries = read("queries.jsonl")
    docs = [x["text"] for x in corpus]
    questions = [x["text"] for x in queries]
    lexical = BM25(docs)
    counts = lexical.cv.transform(questions).tocsr()
    counts.sort_indices()
    db = Path(".cache/e5-614241f-v1.db").resolve().as_uri() + "?mode=ro"

    def vectors(texts, role):
        out = []
        with closing(sqlite3.connect(db, uri=True)) as conn:
            for text in texts:
                # The device string identifies existing cache entries. No device is opened.
                key = hashlib.sha256(f"mps{role}: {text}".encode()).digest()
                row = conn.execute("SELECT vec FROM embeddings WHERE key=?", (key,)).fetchone()
                if row is None:
                    raise ValueError(f"Missing archived E5 {role} vector")
                out.append(np.frombuffer(row[0], dtype=np.float32))
        return np.stack(out)

    raw = {
        "docs": vectors(docs, "passage"),
        "queries": vectors(questions, "query"),
        "doc_ids": [x["_id"] for x in corpus],
        "qid": [x["_id"] for x in queries],
    }
    for name, matrix in (("lex", lexical.index), ("counts", counts)):
        for attr in ("data", "indices", "indptr", "shape"):
            raw[name + "_" + attr] = getattr(matrix, attr)
    # Qrels are checked separately and never bundled with the inputs to search.
    refs = csv.DictReader((directory / "dev.tsv").read_text().splitlines(), delimiter="\t")
    truth = {r["query-id"]: (r["corpus-id"], int(r["score"])) for r in refs}
    with np.load(ROOT / "xquad.npz", allow_pickle=False) as source:
        expected = {
            qid: (raw["doc_ids"][i], 1)
            for qid, i in zip(source["qid"], source["gold"], strict=True)
        }
        if truth != expected:
            raise ValueError("Mismatch with official qrels")
    np.savez_compressed(INPUT, **raw)


def load_inputs():
    def sparse(d, prefix):
        a, b, c, shape = (d[prefix + "_" + k] for k in ("data", "indices", "indptr", "shape"))
        return csr_matrix((a, b, c), shape=tuple(shape))

    with np.load(INPUT, allow_pickle=False) as data:
        docs, queries = data["docs"], data["queries"]
        lex, counts = sparse(data, "lex"), sparse(data, "counts")
        if (docs.shape, queries.shape) != ((240, 384), (1190, 384)) or (
            counts.shape[0],
            lex.shape[1],
        ) != (1190, 240):
            raise ValueError("Unexpected split")
        for a in (docs, queries):
            np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1, atol=2e-6)
        return docs, queries, lex, counts, data["qid"], data["doc_ids"]


def normal(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def sparse_rows(a, k):
    """Threshold by magnitude; preserve signs. Ties use lower coordinate indices."""
    if not 0 < k <= a.shape[1]:
        raise ValueError("Invalid sparsity budget")
    ids = top(np.abs(a), k)
    values = normal(np.take_along_axis(a, ids, axis=1))
    result = csr_matrix((values.ravel(), ids.ravel(), np.arange(len(a) + 1) * k), shape=a.shape)
    result.sort_indices()
    return result


def softmax(a, temperature):
    exp = np.exp((a - a.max(axis=1, keepdims=True)) / temperature)
    return exp / exp.sum(axis=1, keepdims=True)


def transition(docs, k=NEIGHBORS):
    """Column-stochastic operator. Column j sends mass to the k nearest *other* passages."""
    if not 0 < k < len(docs):
        raise ValueError("Invalid neighborhood")
    sim = docs @ docs.T
    np.fill_diagonal(sim, -np.inf)
    ids = top(sim, k)
    values = softmax(np.take_along_axis(sim, ids, axis=1), 0.05)
    return csr_matrix(
        (values.ravel(), (ids.ravel(), np.repeat(np.arange(len(docs)), k))), shape=sim.shape
    )


def diffuse(graph, seed, steps=STEPS):
    mass = seed.T
    for _ in range(steps):
        mass = 0.5 * seed.T + 0.5 * (graph @ mass)
    return mass.T


def build(mode, docs):
    """Return only the arrays required for lookup. No query or label is used for fitting."""
    if mode == "e5":
        return (docs,)
    if mode == "fp16":
        return (docs.astype(np.float16),)
    if mode == "int8":
        factors = np.maximum(np.abs(docs).max(axis=1), 1e-12) / 127
        return np.rint(docs / factors[:, None]).clip(-127, 127).astype(np.int8), factors
    if mode == "binary":
        return (np.packbits(docs > 0, axis=1),)
    if mode == "pca64":
        mean = docs.mean(axis=0)
        _, _, vt = np.linalg.svd((docs - mean).astype(np.float64), full_matrices=False)
        basis = vt[:WIDTH].T.astype(np.float32, order="C")
        return normal((docs - mean) @ basis), mean, basis
    if mode in ("sparse64", "sparse64_both"):
        return (sparse_rows(docs, WIDTH),)
    if mode == "ppr":
        return docs, transition(docs)
    raise ValueError(mode)


def score(mode, index, q):
    d = index[0]
    if mode in ("e5", "ppr"):
        return q @ d.T
    if mode == "fp16":
        return q @ d.astype(np.float32).T
    if mode == "int8":
        return (q @ d.astype(np.float32).T) * index[1]
    if mode == "binary":
        packed = np.packbits(q > 0, axis=1)
        xor = np.bitwise_xor(packed[:, None, :], d[None, :, :])
        return -np.bitwise_count(xor).sum(axis=2, dtype=np.float32)
    if mode == "pca64":
        return normal((q - index[1]) @ index[2]) @ d.T
    if mode == "sparse64":
        return (d @ q.T).T
    if mode == "sparse64_both":
        return (sparse_rows(q, WIDTH) @ d.T).toarray()
    raise ValueError(mode)


def search(name, index, lex, q, words):
    mode = name.removeprefix("blend_")
    if mode == "bm25":
        scores = (words @ lex).toarray()
    else:
        scores = score(mode, index, q)
        hybrid = mode != name
        if hybrid:
            bm = (words @ lex).toarray()
            scores = 0.6 * scale(bm, top(bm, 100)) + 0.4 * scale(scores, top(scores, 100))
        if mode == "ppr":
            scores = diffuse(index[1], softmax(scores, 0.1 if hybrid else 0.05))
    return top(scores, 10)


def nbytes(a):
    if isinstance(a, csr_matrix):
        return a.indptr.nbytes + a.indices.nbytes + a.data.nbytes
    return a.nbytes


def footprints(indexes, lex):
    out = {}
    for name in METHODS:
        mode = name.removeprefix("blend_")
        state = indexes.get(mode, ())
        out[name] = sum(map(nbytes, state)) + (nbytes(lex) if mode != name or name == "bm25" else 0)
    return out


def evaluate_arrays(top10, gold):
    components = per_question(top10, gold)
    return {key: float(v.mean()) for key, v in components.items()} | {
        "correct": int(components["hit1"].sum())
    }


def summarize(raw):
    stats = {}
    gold = raw["gold"]
    for i, name in enumerate(METHODS):
        ids = raw[name]
        ref = "blend_e5" if name.startswith("blend_") else "e5"
        if (
            ids.shape != (len(gold), 10)
            or (ids >= 240).any()
            or (ids < 0).any()
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
        ):
            raise ValueError(f"Invalid top ten for {name}")
        deltas = paired(
            per_question(ids, gold)["ndcg10"], per_question(raw[ref], gold)["ndcg10"], gold
        )
        ns = raw["ns"][i]
        stats[name] = evaluate_arrays(ids, gold) | {
            "index_bytes": int(raw["sizes"][i]),
            "temporary_peak_bytes": int(raw["peaks"][i].max()),
            "p50_us": float(np.median(ns) / 1000),
            "p95_us": float(np.quantile(ns, 0.95) / 1000),
            "batch_us_per_query": float(np.median(raw["batch_ns"][i]) / len(gold) / 1000),
            "ref": ref,
            "ndcg10_minus_ref": deltas,
            "changed_top1": int((ids[:, 0] != raw[ref][:, 0]).sum()),
            "changed_top10": int((ids != raw[ref]).any(axis=1).sum()),
            "gained_top1": int(((ids[:, 0] == gold) & (raw[ref][:, 0] != gold)).sum()),
            "lost_top1": int(((ids[:, 0] != gold) & (raw[ref][:, 0] == gold)).sum()),
            "single_vs_batch_changed_top1": int(raw["single_vs_batch"][i].sum()),
        }
    return stats


def run(replay=False):
    docs, queries, lex, counts, qids, dids = load_inputs()
    indexes = {mode: build(mode, docs) for mode in MODES}
    sizes = footprints(indexes, lex)
    inputs = [(queries[i : i + 1], counts[i : i + 1]) for i in range(len(queries))]
    batches = [
        (queries[i : i + BATCH], counts[i : i + BATCH]) for i in range(0, len(queries), BATCH)
    ]
    args = [(name, indexes.get(name.removeprefix("blend_"), ()), lex) for name in METHODS]
    raw = {
        "qid": qids,
        "doc_ids": dids,
        "sizes": np.array(list(sizes.values())),
        "methods": np.array(METHODS),
    }
    for a in args:
        raw[a[0]] = np.vstack([search(*a, q, c) for q, c in batches]).astype(np.uint8)
    if not replay:
        rng = np.random.default_rng(2025)
        for a in args:
            for q, c in inputs[:8]:
                search(*a, q, c)
        # Interleave all methods and permute queries on every round.
        ns = np.empty((len(args), REPS, len(inputs)), dtype=np.int64)
        batch_ns = np.empty((len(args), REPS), dtype=np.int64)
        different = np.zeros((len(args), len(inputs)), dtype=bool)
        for r in range(REPS):
            for i in rng.permutation(len(inputs)):
                q, c = inputs[i]
                for j in rng.permutation(len(args)):
                    a = args[j]
                    start = perf_counter_ns()
                    idx = search(*a, q, c)
                    ns[j, r, i] = perf_counter_ns() - start
                    if r == 0:
                        different[j, i] = idx[0, 0] != raw[a[0]][i, 0]
            for j in rng.permutation(len(args)):
                a = args[j]
                start = perf_counter_ns()
                for q, c in batches:
                    search(*a, q, c)
                batch_ns[j, r] = perf_counter_ns() - start
            print(f"Timing pass {r + 1}/{REPS}", flush=True)
        probes = np.linspace(0, len(inputs) - 1, 64, dtype=int)
        peaks = np.empty((len(args), len(probes)), dtype=np.int64)
        for j, a in enumerate(args):
            for col, i in enumerate(probes):
                q, c = inputs[i]
                tracemalloc.start()
                try:
                    search(*a, q, c)
                    peaks[j, col] = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
        raw.update(ns=ns, batch_ns=batch_ns, peaks=peaks, single_vs_batch=different)
    # First access to labels during evaluation. No reranking or fitting below.
    with np.load(ROOT / "xquad.npz", allow_pickle=False) as baseline:
        np.testing.assert_array_equal(qids, baseline["qid"])
        raw["gold"] = baseline["gold"]
        for key, ref in (("bm25", "stem"), ("e5", "e5"), ("blend_e5", "blend")):
            np.testing.assert_array_equal(raw[key], baseline[ref])
    return raw


def verify(replay=False):
    saved = json.loads(REPORT.read_text())
    if sha(INPUT) != saved["inputs_sha256"] or sha(RAW) != saved["raw_sha256"]:
        raise ValueError("Artifact digest mismatch")
    with np.load(RAW, allow_pickle=False) as archive:
        raw = dict(archive)
    with np.load(ROOT / "xquad.npz", allow_pickle=False) as baseline:
        for key, ref in (
            ("qid", "qid"),
            ("gold", "gold"),
            ("bm25", "stem"),
            ("e5", "e5"),
            ("blend_e5", "blend"),
        ):
            np.testing.assert_array_equal(raw[key], baseline[ref])
    np.testing.assert_array_equal(raw["methods"], METHODS)
    if (
        raw["ns"].shape != (len(METHODS), REPS, len(raw["qid"]))
        or raw["batch_ns"].shape != (len(METHODS), REPS)
        or raw["peaks"].shape != (len(METHODS), saved["memory_probes"])
        or any((raw[k] <= 0).any() for k in ("ns", "batch_ns", "sizes", "peaks"))
    ):
        raise ValueError("Invalid resource measurements")
    if summarize(raw) != saved["methods"]:
        raise ValueError("Derived results differ")
    if replay:
        for key, array in run(replay=True).items():
            np.testing.assert_array_equal(array, raw[key], err_msg=key)
    print("Verified", len(METHODS), "retrievers on", len(raw["gold"]), "questions")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare",
        action="store_true",
        help="Rebuild the numerical snapshot from local caches only",
    )
    mode.add_argument(
        "--check", action="store_true", help="Check saved rankings and recompute metrics"
    )
    mode.add_argument(
        "--replay", action="store_true", help="Also rerun all rankings from cached numerical inputs"
    )
    args = cli.parse_args(argv)
    if args.prepare:
        prepare()
        return
    with threadpool_limits(limits=1):
        if args.check or args.replay:
            verify(args.replay)
            return
        raw = run()
    np.savez_compressed(RAW, **raw)
    report = {
        "n": len(raw["qid"]),
        "documents": len(raw["doc_ids"]),
        "inputs_sha256": sha(INPUT),
        "raw_sha256": sha(RAW),
        "backend": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "veclib_maximum_threads": os.getenv("VECLIB_MAXIMUM_THREADS"),
        },
        "repetitions": REPS,
        "batch_size": BATCH,
        "memory_probes": raw["peaks"].shape[1],
        "graph": {"out_degree": NEIGHBORS, "steps": STEPS, "restart": 0.5},
        "methods": summarize(raw),
    }
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, row in report["methods"].items():
        print(
            f"{name:20s} {row['ndcg10']:.6f} {row['correct']:4d} {row['index_bytes']:6d} B {row['p50_us']:.2f} µs"
        )


if __name__ == "__main__":
    main()

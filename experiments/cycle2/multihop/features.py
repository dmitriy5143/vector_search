"""Lexical input with a fixed, label-free candidate permutation."""

import argparse
import hashlib
import itertools
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .sources import CACHE, SOURCES, obtain

WORDS = re.compile(r"[^\W_]+")
STOP = {
    "the",
    "and",
    "for",
    "what",
    "where",
    "who",
    "which",
    "that",
    "when",
    "with",
    "did",
    "do",
    "does",
    "how",
    "old",
    "was",
    "were",
    "had",
    "by",
    "more",
    "have",
    "both",
    "has",
    "why",
    "into",
    "his",
    "her",
    "him",
    "their",
    "but",
    "this",
    "from",
    "all",
    "about",
    "than",
    "also",
    "she",
    "its",
    "they",
    "between",
    "first",
    "not",
    "you",
    "one",
    "are",
    "there",
}
N, D, E = 10, 21, 10


def hashed(value):
    return hashlib.sha256(value.encode("utf-8")).digest()


def norm(text):
    return " ".join(WORDS.findall(unicodedata.normalize("NFKC", text).casefold()))


def words(text):
    return [w for w in text.split() if (len(w) > 2 and w not in STOP) or w.isdecimal()]


def bigrams(seq):
    return set(itertools.pairwise(seq))


def frac(a, b):
    return len(a & b) / max(1, len(a))


def contains(title, text):
    return int(bool(title) and f" {title} " in text)


def features(question, paragraphs):
    """Consumes question, titles and sentences only, no answer, ID or supporting facts."""
    q = norm(question)
    query_text = f" {q} "
    ql = words(q)
    qw, qb = set(ql), bigrams(ql)
    titles = [norm(t) for t, _ in paragraphs]
    tw = [set(words(t)) for t in titles]
    bodies = [" " + norm(" ".join(ss)) + " " for _, ss in paragraphs]
    tokens = [words(b) for b in bodies]
    content = [set(t) for t in tokens]
    docs = [a | b for a, b in zip(tw, content, strict=True)]
    df = Counter(w for d in docs for w in d)
    weights = {w: math.log((len(docs) + 1) / (df[w] + 1)) + 1 for w in qw}
    z = sum(weights[w] for w in sorted(qw)) or 1
    x = np.zeros((N, D), dtype=np.float32)
    edges = np.zeros((N, N, E), dtype=np.float32)
    for i, d in enumerate(docs):
        common = qw & d
        others = [j for j in range(len(docs)) if j != i]
        incoming = [frac(tw[i], content[j]) for j in others]
        outgoing = [frac(tw[j], content[i]) for j in others]
        x[i] = (
            math.log1p(len(tokens[i])),
            math.log1p(len(d)),
            len(tw[i]),
            len(qw),
            frac(qw, tw[i]),
            frac(tw[i], qw),
            frac(qw, content[i]),
            frac(qw, d),
            frac(d, qw),
            len(common),
            len(qw & tw[i]),
            frac(qb, bigrams(tokens[i])),
            frac(qb, bigrams(words(titles[i]))),
            contains(titles[i], query_text),
            sum(weights[w] for w in sorted(common)) / z,
            max(incoming),
            max(outgoing),
            sum(incoming),
            sum(outgoing),
            sum(contains(titles[i], bodies[j]) for j in others),
            sum(contains(titles[j], bodies[i]) for j in others),
        )
        for j in others:
            overlap = len(d & docs[j])
            edges[i, j] = (
                frac(tw[i], content[j]),
                frac(tw[j], content[i]),
                contains(titles[i], bodies[j]),
                contains(titles[j], bodies[i]),
                frac(tw[i], tw[j]),
                frac(tw[j], tw[i]),
                overlap / max(1, len(d) + len(docs[j]) - overlap),
                frac(qw, docs[j] - d),
                frac(qw, common & docs[j]),
                frac(qw, d | docs[j]),
            )
    return x, edges


def candidates(item):
    """Merge repeated exact titles. Rank is independent of the source file order."""
    docs = {}
    ctx = item["context"]
    for title, ss in zip(ctx["title"], ctx["sentences"], strict=True):
        docs.setdefault(title, set()).add(tuple(ss))
    names = sorted(docs, key=lambda t: hashed(item["id"] + "\0" + t))
    return [(t, [s for sentences in sorted(docs[t]) for s in sentences]) for t in names]


def groups(keys):
    """Connect all questions that share at least one key, including transitive ties."""
    parent = list(range(len(keys)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(keys):
        for key in row:
            parent[root(i)] = root(seen.setdefault(key, i))
    return np.array([root(i) for i in parent], dtype=np.int32)


def metadata(paths):
    rows, counts = [], Counter()
    columns = ["id", "question", "supporting_facts.title", "context.title"]
    for file in paths:
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=2048, columns=columns, use_threads=False
        ):
            for item in batch.to_pylist():
                idx = counts["total"]
                counts["total"] += 1
                names = set(item["context"]["title"])
                support = set(item["supporting_facts"]["title"])
                if not 4 <= len(names) <= N:
                    counts["size"] += 1
                elif not 2 <= len(support) <= 4:
                    counts["num_gold"] += 1
                elif not support.issubset(names):
                    counts["absent"] += 1
                else:
                    counts["valid"] += 1
                    counts["merged"] += int(len(names) < len(item["context"]["title"]))
                    rows.append(
                        (
                            idx,
                            item["id"],
                            norm(item["question"]),
                            frozenset(norm(t) for t in support),
                        )
                    )
    return rows, counts


def split(train, dev, n=6000):
    questions = {r[2] for r in dev}
    sets = {r[3] for r in dev}
    ids = {r[1] for r in dev}
    allowed = [r for r in train if r[2] not in questions and r[3] not in sets and r[1] not in ids]
    if len(allowed) < n:
        raise ValueError("Too few rows after excluding overlap")
    sample = sorted(allowed, key=lambda r: hashed("cycle2" + r[1]))[:n]
    return sample, len(train) - len(allowed)


def build(paths, rows):
    n = len(rows)
    x = np.empty((n, N, D), dtype=np.float32)
    edges = np.empty((n, N, N, E), dtype=np.float32)
    valid = np.zeros((n, N), dtype=bool)
    gold = np.zeros_like(valid)
    ids = np.asarray([r[1] for r in rows], dtype="S64")
    if len(set(ids)) != n or any(v.decode() != r[1] for v, r in zip(ids, rows, strict=True)):
        raise ValueError("Duplicate or truncated IDs")
    wanted = {r[0]: i for i, r in enumerate(rows)}
    offset = 0
    count = 0
    for file in paths:
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=1024,
            columns=["id", "question", "supporting_facts.title", "context"],
            use_threads=False,
        ):
            ix = [i for i in range(len(batch)) if i + offset in wanted]
            if ix:
                items = batch.take(ix).to_pylist()
                for j, item in zip(ix, items, strict=True):
                    i = wanted[j + offset]
                    if item["id"] != rows[i][1]:
                        raise ValueError("Input alignment")
                    docs = candidates(item)
                    x[i], edges[i] = features(item["question"], docs)
                    valid[i, : len(docs)] = True
                    targets = set(item["supporting_facts"]["title"])
                    gold[i, : len(docs)] = [t in targets for t, _ in docs]
                    count += 1
                if count // 2000 != (count - len(ix)) // 2000:
                    print("Encoded", count, "of", n, flush=True)
            offset += len(batch)
    if count != n or np.any((gold.sum(1) < 2) | (gold.sum(1) > 4)):
        raise ValueError("Incomplete features or gold labels")
    return {"x": x, "edges": edges, "valid": valid, "gold": gold, "ids": ids}


def prepare(task, cache):
    paths = obtain(task, cache)
    train, ct = metadata(paths[:2])
    dev, cd = metadata(paths[2:])
    sample, excluded = split(train, dev)
    info = {"train": ct, "dev": cd, "excluded_train": excluded, "sample": len(sample)}
    print(task, info, flush=True)
    titles = set().union(*(r[3] for r in sample))
    group = groups([[("q", r[2]), *(("t", t) for t in sorted(r[3]))] for r in dev])
    fresh = np.asarray([not titles & r[3] for r in dev])
    a, b = build(paths[:2], sample), build(paths[2:], dev)
    b.update(fresh=fresh, group=group)
    dest = Path(cache) / task
    for key, d in [("train", a), ("dev", b)]:
        np.savez(dest / f"{key}.npz", **d)
    (dest / "data.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--task", choices=SOURCES)
    args = parser.parse_args()
    for task in [args.task] if args.task else SOURCES:
        prepare(task, args.cache)

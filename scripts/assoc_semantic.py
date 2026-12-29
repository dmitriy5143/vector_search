"""Append semantic and lowercase morphological features to the unchanged MultiQ pools."""

import argparse
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts import multiq
from src.experiment.retrieval import stem, tokens

FILE = Path(".cache/assoc_semantic.npz")
ORIGINAL = Path(".cache/assoc_multiq.npz")
POOL = Path("results/effdl/second_pass.npz")
NAMES = (
    "q_title",
    "q_head",
    "q_tail",
    "anchor_title",
    "anchor_head",
    "anchor_tail",
    "rest_doc",
    "rest_title",
    "rest_head",
    "rest_tail",
    "residual_share",
    "anchor_prefix",
    "anchor_prefix_reverse",
    "anchor_partial",
)
EDGE_NAMES = (
    "doc_title",
    "doc_head",
    "tail_title",
    "head_title",
    "title_title",
    "semantic_reverse",
    "prefix",
    "prefix_reverse",
    "partial_prefix",
    "late_prefix",
)


def inputs():
    rows = multiq.load()
    # Flatten the entire text collection before looking up any candidates.
    texts = sorted({r["inputs"][field] for r in rows for field in ("text", "support_text")})
    by_text = {multiq.norm(t): t for t in texts}
    docs = [by_text[k] for k in sorted(by_text, key=lambda s: hashlib.sha256(s.encode()).digest())]
    questions = [row["inputs"]["question"] for row in rows]
    with np.load(POOL, allow_pickle=False) as archive:
        ids = archive["directed"].astype(np.int64)
        anchors = archive["first"].astype(np.int64)
        links = archive["links"]
    with np.load(ORIGINAL, allow_pickle=False) as archive:
        original = archive["x"]
    np.testing.assert_array_equal(original[..., 9], links)
    nwords = np.log1p([len(d.split()) for d in docs])
    np.testing.assert_array_equal(nwords[ids].astype(np.float32), original[..., 0])
    if not (ids == anchors[:, None]).any(axis=1).all():
        raise ValueError("Missing hybrid anchor")
    np.testing.assert_array_equal(
        original[..., 1][ids == anchors[:, None]], original[..., 1].max(1)
    )
    return docs, questions, ids, anchors


def sections(doc):
    head = re.split(r"\s+[—–-]\s+|[\n(]", doc.strip(), maxsplit=1)[0].strip()
    title = " ".join((head or doc).split()[:8])
    sentences = re.split(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z0-9«])", doc.strip())
    return title, " ".join(sentences[:2]), " ".join(sentences[-3:])


def residual(question, anchor):
    known = set(tokens(anchor))
    query = re.findall(r"[^\W_]+", question)
    rest = [w for w in query if stem(multiq.norm(w)) not in known]
    return " ".join(rest), len(rest) / max(len(query), 1)


def semantic(docs, questions, ids, anchors, parts, device):
    import torch

    from src.experiment.encoder import Encoder

    torch.set_num_threads(2)
    encoder = Encoder(device=device)

    def encode(texts, role="passage"):
        return encoder.encode(texts, role, batch_size=64, cache=False)

    titles, heads, tails = zip(*parts, strict=True)
    remaining, share = zip(
        *(residual(q, docs[k]) for q, k in zip(questions, anchors, strict=True)), strict=True
    )
    query = encode(questions, "query")
    rest = encode(remaining, "query")
    rest[np.array(share) == 0] = 0
    source = encode(docs, "query")
    doc = encode(docs)
    title, head, tail = map(encode, (titles, heads, tails))

    def node(a, b):
        return np.take_along_axis(a @ b.T, ids, axis=1)

    def edge(a, b):
        return (a @ b.T)[ids[:, :, None], ids[:, None, :]]

    nodes = [node(query, b) for b in (title, head, tail)]
    nodes.extend(node(source[anchors], b) for b in (title, head, tail))
    nodes.extend(node(rest, b) for b in (doc, title, head, tail))
    nodes.append(np.broadcast_to(np.array(share)[:, None], ids.shape))
    links = [
        edge(source, title),
        edge(source, head),
        edge(tail, title),
        edge(head, title),
        edge(title, title),
    ]
    links.append(links[0].transpose(0, 2, 1))
    return nodes, links


def prefixes(word):
    if word.isalpha():
        for k in range(4, min(len(word), 8) + 1):
            yield word[:k], (k / min(len(word), 8)) ** 2


def morphology(docs, questions, ids, titles):
    """Match prefixes from any source word to a target title word outside the query."""
    index = defaultdict(list)
    df = Counter()
    for i, doc in enumerate(docs):
        words = tokens(doc, stemming=False)
        found = set()
        for pos, word in enumerate(words):
            early = 1 / math.sqrt(1 + pos / 36)
            late = 1 / math.sqrt(1 + (len(words) - 1 - pos) / 36)
            for key, scale in prefixes(word):
                index[key].append((i, word, scale * early, scale * late))
                found.add(key)
        df.update(found)
    incoming = []
    for j, title in enumerate(titles):
        links = []
        for pos, term in enumerate(tokens(title, stemming=False)):
            for key, scale in prefixes(term):
                idf = math.log((len(docs) + 1) / (df[key] + 1))
                gain = idf * scale / math.sqrt(1 + pos)
                for i, word, early, late in index[key]:
                    if i != j:
                        links.append((i, key, gain * early, gain * late, word != term))
        incoming.append(links)
    shape = (*ids.shape, ids.shape[1])
    match = np.zeros(shape, np.float32)
    partial = np.zeros_like(match)
    tail = np.zeros_like(match)
    for r, (question, row) in enumerate(zip(questions, ids, strict=True)):
        blocked = {key for w in tokens(question, stemming=False) for key, _ in prefixes(w)}
        local = {int(value): idx for idx, value in enumerate(row)}
        for j, target in enumerate(row):
            for src, key, early, late, changed in incoming[target]:
                i = local.get(src)
                if i is not None and key not in blocked:
                    match[r, i, j] = max(match[r, i, j], early)
                    tail[r, i, j] = max(tail[r, i, j], late)
                    if changed:
                        partial[r, i, j] = max(partial[r, i, j], early)
    return [match, match.transpose(0, 2, 1), partial, tail]


def build(device):
    docs, questions, ids, anchors = inputs()
    parts = [sections(d) for d in docs]
    nodes, links = semantic(docs, questions, ids, anchors, parts, device)
    morph = morphology(docs, questions, ids, [t for t, _, _ in parts])
    links.extend(morph)
    hit = ids == anchors[:, None]
    nodes.extend(m[hit] for m in morph[:3])
    x = np.stack(nodes, axis=-1).astype(np.float32)
    edges = np.stack(links, axis=-1).astype(np.float32)
    positions = np.arange(ids.shape[1])
    edges[:, positions, positions] = 0
    return {
        "x": x,
        "edges": edges,
        "names": np.asarray(NAMES),
        "edge_names": np.asarray(EDGE_NAMES),
    }


def verify(data):
    if set(data) != {"x", "edges", "names", "edge_names"}:
        raise ValueError("Unexpected output keys")
    x, edges = data["x"], data["edges"]
    if x.shape != (1056, 50, len(NAMES)) or edges.shape != (1056, 50, 50, len(EDGE_NAMES)):
        raise ValueError("Wrong pool dimensions")
    for a in (x, edges):
        if a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Invalid features")
    assert not edges.diagonal(axis1=1, axis2=2).any()
    np.testing.assert_array_equal(edges[..., 5], edges[..., 0].transpose(0, 2, 1))
    np.testing.assert_array_equal(edges[..., 7], edges[..., 6].transpose(0, 2, 1))
    np.testing.assert_array_equal(data["names"], NAMES)
    np.testing.assert_array_equal(data["edge_names"], EDGE_NAMES)
    with np.load(POOL, allow_pickle=False) as pool:
        selected = pool["directed"] == pool["first"][:, None]
    for node, link in [(3, 0), (4, 1), (11, 6), (12, 7), (13, 8)]:
        np.testing.assert_array_equal(
            x[..., node][~selected], edges[selected][..., link][~selected]
        )
    print("Validated", x.shape, edges.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with np.load(FILE, allow_pickle=False) as data:
            verify(data)
        return
    data = build(args.device)
    verify(data)
    with NamedTemporaryFile(dir=FILE.parent, delete=False) as target:
        temp = Path(target.name)
        try:
            np.savez(target, **data)
            target.flush()
            temp.replace(FILE)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

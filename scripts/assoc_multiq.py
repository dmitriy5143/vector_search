"""Reconstruct the frozen MultiQ pool and build label-free directed edge features."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from scripts import multiq, multiq_rank, second_pass
from src.experiment.retrieval import stem, tokens, top

FILE = Path(".cache/assoc_multiq.npz")
NAMES = (
    "log_length",
    "hybrid",
    "lexical",
    "semantic",
    "log_bm25",
    "e5",
    "feedback",
    "graph_bonus",
    "first_bonus",
    "second_pass",
    "query_coverage",
    "query_idf_coverage",
    "title_query_coverage",
    "query_title_coverage",
    "title_length",
    "title_idf",
    "name_density",
    "nearest_trigram_jaccard",
)
EDGE_NAMES = (
    "mention",
    "mention_reverse",
    "title_in_source",
    "source_in_title",
    "title_overlap",
    "title_bigram",
    "title_bigram_reverse",
    "residual_cosine",
    "joint_query_coverage",
    "new_query_mass",
    "trigram_jaccard",
    "near_duplicate",
)


def title(doc):
    """First few words before the common Wikipedia definiens separator."""
    head = re.split(r"\s+[—–-]\s+|[\n(]", doc.strip(), maxsplit=1)[0]
    return tokens(head)[:8] or tokens(doc)[:1]


def directed(docs, questions, ids):
    """Exact second_pass.mentions from every candidate, without a question loop per edge."""
    incoming = defaultdict(dict)
    outgoing = []
    for i, d in enumerate(docs):
        for pos, term in enumerate(tokens(d)[:40]):
            incoming[term].setdefault(i, 1 / (1 + pos / 4))
        names = {}
        for pos, word in enumerate(re.findall(r"[^\W_]+", d)):
            if len(word) >= 3 and word.isalpha() and word[0].isupper():
                names.setdefault(stem(multiq.norm(word)), 1 / math.sqrt(1 + pos / 24))
        outgoing.append(names)
    weights = {w: math.log((1 + len(docs)) / (1 + len(d))) for w, d in incoming.items()}
    out = np.zeros((*ids.shape, ids.shape[1]), np.float32)
    for r, (q, row) in enumerate(zip(questions, ids, strict=True)):
        local = {int(d): j for j, d in enumerate(row)}
        excluded = set(tokens(q))
        for i, src in enumerate(row):
            dest = out[r, i]
            for w, value in outgoing[src].items():
                if w not in weights or w in excluded:
                    continue
                scale = value * weights[w]
                for d, strength in incoming[w].items():
                    j = local.get(d)
                    if j is not None and j != i:
                        dest[j] = max(dest[j], scale * strength)
    return out


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 1e-10)


def gram(x, y):
    return (x @ y.T).toarray()


def interactions(docs, questions, ids):
    """Only unlabeled text, questions and the retrieved document indices enter here."""
    if len(questions) != len(ids) or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Pool must contain distinct documents for each question")
    cv = TfidfVectorizer(analyzer=tokens, norm="l2")
    tf = cv.fit_transform(docs).tocsr()
    binary = tf.copy()
    binary.data[:] = 1
    head = CountVectorizer(analyzer=title, binary=True, vocabulary=cv.vocabulary_).transform(docs)
    weighted = head.multiply(cv.idf_).tocsr()
    head_mass = np.asarray(weighted.sum(1)).ravel()
    heads = np.asarray(head.sum(1)).ravel()
    common_title = gram(weighted, head)
    same_title = ratio(common_title, head_mass[:, None] + head_mass[None, :] - common_title)
    title_hit = gram(binary, weighted)
    similarity = gram(tf, tf)
    bigrams = CountVectorizer(
        analyzer="word",
        tokenizer=tokens,
        lowercase=False,
        token_pattern=None,
        ngram_range=(2, 2),
        binary=True,
        dtype=np.float32,
    )
    body_pairs = bigrams.fit_transform(docs)
    # Use stemmed title words directly so they are not stemmed a second time.
    phrase = CountVectorizer(
        analyzer="word",
        tokenizer=title,
        lowercase=False,
        token_pattern=None,
        ngram_range=(2, 2),
        binary=True,
        dtype=np.float32,
        vocabulary=bigrams.vocabulary_,
    ).transform(docs)
    phrase_match = ratio(gram(body_pairs, phrase), np.asarray(phrase.sum(1)).ravel()[None, :])
    triple = CountVectorizer(
        ngram_range=(3, 3),
        token_pattern=r"(?u)\b[^\W_]+\b",
        binary=True,
        dtype=np.int32,
    ).fit_transform(list(map(multiq.norm, docs)))
    size = np.asarray(triple.sum(1)).ravel()
    common = gram(triple, triple)
    jaccard = ratio(common, size[:, None] + size[None, :] - common)
    np.fill_diagonal(jaccard, 0)
    density = np.array(
        [
            sum(w[0].isupper() and w.isalpha() and len(w) >= 3 for w in re.findall(r"[^\W_]+", d))
            / max(1, len(tokens(d)))
            for d in docs
        ]
    )

    nodes = np.zeros((*ids.shape, len(NAMES) - 10), np.float32)
    edge = np.zeros((*ids.shape, ids.shape[1], len(EDGE_NAMES)), np.float32)
    edge[..., 0] = directed(docs, questions, ids)
    edge[..., 1] = edge[..., 0].transpose(0, 2, 1)
    for r, (question, row) in enumerate(zip(questions, ids, strict=True)):
        query = set(tokens(question))
        cols = [cv.vocabulary_[w] for w in sorted(query) if w in cv.vocabulary_]
        qlen = max(len(query), 1)
        idf = cv.idf_[cols]
        qmass = max(1, idf.sum())
        sub = np.ix_(row, row)
        tfq = tf[row][:, cols].toarray()
        hq = head[row][:, cols].toarray()
        bq = (tfq > 0).astype(np.float64)
        covered = bq @ idf
        residual = similarity[sub] - tfq @ tfq.T
        norm = np.sqrt(np.maximum(np.diag(residual), 0))
        title_residual = head_mass[row] - hq @ idf
        to_title = ratio(title_hit[sub] - (bq * idf) @ hq.T, title_residual[None, :])
        to_title = np.clip(to_title, 0, 1)
        total = bq.sum(1)
        both = (total[:, None] + total[None, :] - bq @ bq.T) / qlen
        gain = ((1 - bq) * idf) @ bq.T / qmass
        dup = jaccard[sub]
        nodes[r] = np.stack(
            [
                total / qlen,
                covered / qmass,
                ratio(hq.sum(1), heads[row]),
                hq.sum(1) / qlen,
                heads[row],
                head_mass[row],
                density[row],
                dup.max(1),
            ],
            axis=-1,
        )
        edge[r, :, :, 2:] = np.stack(
            [
                to_title,
                to_title.T,
                same_title[sub],
                phrase_match[sub],
                phrase_match[sub].T,
                np.clip(ratio(residual, norm[:, None] * norm[None, :]), 0, 1),
                both,
                gain,
                dup,
                dup >= 0.8,
            ],
            axis=-1,
        )
    diagonal = np.arange(ids.shape[1])
    edge[:, diagonal, diagonal] = 0
    return nodes, edge


def features(docs, questions, dense):
    mix, lengths, values = multiq_rank.signals(docs, questions, dense)
    first = top(values[0], 1)[:, 0]
    signal = second_pass.mentions(docs, questions, first)
    ids = second_pass.combine(mix, signal)
    x = multiq_rank.gather(ids, lengths, [*values, signal])
    with np.load(second_pass.FILE) as original:
        np.testing.assert_array_equal(first, original["first"])
        np.testing.assert_array_equal(ids, original["directed"])
        np.testing.assert_array_equal(x[..., 9], original["links"])
    extra, edges = interactions(docs, questions, ids)
    src = ids == first[:, None]
    if not src.any(axis=1).all():
        raise ValueError("Missing anchor")
    np.testing.assert_array_equal(edges[src][:, :, 0], x[..., 9])
    return ids, np.concatenate((x, extra), axis=-1), edges


def build(device=None):
    rows = multiq.load()
    docs, questions, labels = multiq.corpus(rows)
    dense, _ = multiq.dense_scores(docs, questions, device)
    ids, x, edges = features(docs, questions, dense)
    with np.load(second_pass.FILE) as original:
        initial = top(original["gated_deltanet_edge"].mean(0), 5)
    groups = multiq.groups(docs, questions, labels, [r["meta"]["bridge_answers"] for r in rows])
    group = groups["group"]
    fold = multiq_rank.split(group)
    with np.load(multiq.REPLAY) as saved, np.load(multiq_rank.FILE) as rank:
        np.testing.assert_array_equal(labels, saved["gold"])
        np.testing.assert_array_equal(group, saved["group"])
        np.testing.assert_array_equal(fold, rank["fold"])
    gold = (ids[:, :, None] == labels[:, None, :]).any(axis=2)
    return {
        "x": x,
        "edges": edges,
        "valid": np.ones_like(gold),
        "gold": gold,
        "names": np.asarray(NAMES),
        "edge_names": np.asarray(EDGE_NAMES),
        "rows": np.arange(len(ids)),
        "fold": fold,
        "group": group,
        "initial": initial,
    }


def validate(data):
    x, edges, gold = data["x"], data["edges"], data["gold"]
    if x.shape != (1056, 50, len(NAMES)) or edges.shape != (1056, 50, 50, len(EDGE_NAMES)):
        raise ValueError("Unexpected feature dimensions")
    for a in (x, edges):
        if a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Invalid features")
    np.testing.assert_array_equal(data["names"], NAMES)
    np.testing.assert_array_equal(data["edge_names"], EDGE_NAMES)
    np.testing.assert_array_equal(data["rows"], np.arange(len(gold)))
    np.testing.assert_array_equal(data["valid"], np.ones((1056, 50), bool))
    np.testing.assert_array_equal(data["fold"], multiq_rank.split(data["group"]))
    np.testing.assert_array_equal(edges[..., 1], edges[..., 0].transpose(0, 2, 1))
    if gold.dtype != bool or data["valid"].dtype != bool or edges.diagonal(axis1=1, axis2=2).any():
        raise ValueError("Invalid labels, mask or self-links")
    with np.load(second_pass.FILE) as original, np.load(multiq.REPLAY) as saved:
        ids = original["directed"]
        np.testing.assert_array_equal(
            gold, (ids[:, :, None] == saved["gold"][:, None, :]).any(axis=2)
        )
        np.testing.assert_array_equal(data["group"], saved["group"])
        np.testing.assert_array_equal(
            data["initial"], top(original["gated_deltanet_edge"].mean(0), 5)
        )
        np.testing.assert_array_equal(x[..., 9], original["links"])
    success = np.take_along_axis(gold, data["initial"], axis=1).sum(1) == 2
    possible = gold.sum(1) == 2
    counts = tuple(int(z.sum()) for z in (success, possible & ~success, ~possible))
    if counts != (714, 251, 91):
        raise ValueError(f"Unexpected baseline counts {counts}")
    return counts


def diagnostics(data):
    """Post hoc error slices only. No inputs to candidate generation or model training."""
    gold, initial, group, fold = (data[k] for k in ("gold", "initial", "group", "fold"))
    selected = np.zeros_like(gold)
    np.put_along_axis(selected, initial, True, axis=1)
    hits = (selected & gold).sum(axis=1)
    possible = gold.sum(axis=1) == 2
    misses = possible & (hits < 2)
    duplicate = data["edges"][..., EDGE_NAMES.index("near_duplicate")].astype(bool)
    near_selected = (duplicate & selected[:, None, :]).any(axis=2)
    substitute = (gold & ~selected & near_selected).any(axis=1)
    with np.load(multiq.REPLAY) as saved:
        near = saved["exclude"]
    masks = {"all": np.ones_like(near), "near": near, "other": ~near}
    masks.update({f"fold_{k}": fold == k for k in range(5)})
    _, sizes = np.unique(group[misses], return_counts=True)
    return {
        "slices": {
            name: {
                "questions": int(mask.sum()),
                "components": len(np.unique(group[mask])),
                "both_top5": int((mask & (hits == 2)).sum()),
                "missed_in_pool": int((mask & misses).sum()),
                "outside_pool": int((mask & ~possible).sum()),
            }
            for name, mask in masks.items()
        },
        "among_missed_in_pool": {
            "one_hit": int((misses & (hits == 1)).sum()),
            "similar_selected": int((misses & substitute).sum()),
            "groups": len(sizes),
            "largest_group_errors": int(sizes.max()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with np.load(FILE, allow_pickle=False) as data:
            print(validate(data))
            print(json.dumps(diagnostics(data), indent=2))
    else:
        data = build(args.device)
        print(validate(data))
        part = FILE.with_suffix(".part.npz")
        np.savez(part, **data)
        part.replace(FILE)


if __name__ == "__main__":
    main()

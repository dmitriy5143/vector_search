"""MERA MultiQ pair retrieval. Rebuild with python -m scripts.multiq --build."""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261230
FOLDER = Path(".cache/multiq")
SOURCE = FOLDER / "train.jsonl"
SHA = "7e7b82b589fcc4c96535ee7bb36a211c8299efe2092a16fadc799e04f2536755"
REV = "15c0e5b8e27551b50aa27f5497074810c8740661"
URL = f"https://huggingface.co/datasets/MERA-evaluation/MERA/resolve/{REV}/data/multiq/train.jsonl"
REPLAY = Path("results/multiq.npz")
REPORT = Path("results/multiq.json")
METHODS = ("bm25", "e5", "hybrid", "shuffled", "feedback", "graph")


def norm(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().replace("ё", "е").split())


def corpus(rows):
    pairs = [(r["inputs"]["text"], r["inputs"]["support_text"]) for r in rows]
    texts = sorted({t for pair in pairs for t in pair})
    representatives = {norm(t): t for t in texts}
    keys = sorted(representatives, key=lambda x: hashlib.sha256(x.encode()).digest())
    docs = [representatives[k] for k in keys]
    idx = {key: i for i, key in enumerate(keys)}
    gold = np.array([[idx[norm(t)] for t in pair] for pair in pairs])
    if (gold[:, 0] == gold[:, 1]).any():
        raise ValueError("MultiQ requires two distinct texts per question.")
    questions = [r["inputs"]["question"] for r in rows]
    return docs, questions, gold


def load():
    import requests

    if not SOURCE.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA:
            raise ValueError("MERA download checksum mismatch")
        SOURCE.write_bytes(response.content)
    data = SOURCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("MERA checksum mismatch")
    return [json.loads(row) for row in data.splitlines()]


def dense_scores(docs, questions, device=None):
    from src.experiment.data import download
    from src.experiment.encoder import Encoder

    download(("e5",))
    encoder = Encoder(device=device)
    print(encoder.device, flush=True)
    query = encoder.encode(questions, "query", batch_size=24, cache=False)
    passage = encoder.encode(docs, "passage", batch_size=24, cache=False)
    return query @ passage.T, encoder.device


def near_duplicates(texts):
    from sklearn.feature_extraction.text import CountVectorizer

    matrix = CountVectorizer(
        ngram_range=(3, 3), token_pattern=r"(?u)\b[^\W_]+\b", binary=True, dtype=np.int32
    ).fit_transform(list(map(norm, texts)))
    sizes = np.asarray(matrix.sum(1)).ravel()
    overlap = (matrix @ matrix.T).tocoo()
    a, b = overlap.row, overlap.col
    keep = (a < b) & (5 * overlap.data >= 4 * (sizes[a] + sizes[b] - overlap.data))
    return list(zip(a[keep], b[keep]))


def groups(docs, questions, gold, bridges):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(questions)
    pairs = near_duplicates(docs)
    similar = near_duplicates(questions)
    exclude = np.isin(gold, np.asarray(pairs)).any(axis=1)
    if similar:
        exclude[np.asarray(similar).ravel()] = True
    unique, bridge = np.unique(list(map(norm, bridges)), return_inverse=True)
    links = [(i, n + int(d)) for i, ids in enumerate(gold) for d in ids]
    links += [(n + a, n + b) for a, b in pairs]
    links += similar
    links += [(i, n + len(docs) + b) for i, b in enumerate(bridge.ravel())]
    size = n + len(docs) + len(unique)
    matrix = coo_matrix((np.ones(len(links)), tuple(zip(*links))), shape=(size, size))
    _, component = connected_components(matrix, directed=False)
    return {
        "group": component[:n],
        "exclude": exclude,
        "near_docs": len(pairs),
        "near_questions": len(similar),
        "n_bridges": len(unique),
    }


def named_index(docs):
    from src.experiment.retrieval import stem

    posts = defaultdict(dict)
    for i, doc in enumerate(docs):
        for j, word in enumerate(re.findall(r"[^\W_]+", doc)):
            if len(word) >= 4 and word.isalpha() and word[0].isupper():
                posts[stem(norm(word))].setdefault(i, 2 if j < 8 else 1)
    index = [[] for _ in docs]
    for term, targets in posts.items():
        if 2 <= len(targets) <= 12:
            for src in targets:
                index[src].append((term, targets))
    return index


def transfer(base, seeds, index, excluded, permutation):
    """permutation maps text IDs to graph vertices. Apply its inverse to destinations."""
    inverse = np.argsort(permutation)
    bonus = np.zeros_like(base)
    for i, row in enumerate(seeds):
        for src in row:
            node = permutation[src]
            links = defaultdict(float)
            for term, targets in index[node]:
                if term not in excluded[i]:
                    for target, w in targets.items():
                        if target != node:
                            links[target] += w / (len(targets) - 1)
            for target, strength in links.items():
                dest = inverse[target]
                value = base[i, src] * (1 - math.exp(-strength))
                bonus[i, dest] = max(bonus[i, dest], value)
    return base + 0.4 * bonus


def feedback_scores(docs, questions, anchors):
    """Single-anchor feedback with question stems removed from both vectors."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    from src.experiment.retrieval import tokens

    cv = TfidfVectorizer(analyzer=tokens, norm=None)
    doc = cv.fit_transform(docs)
    mask = cv.transform(questions)
    mask.data[:] = 1
    anchor = doc[anchors]
    anchor -= anchor.multiply(mask)
    dot = (anchor @ doc.T).toarray()
    sq = doc.multiply(doc)
    squared = np.asarray(sq.sum(1)).ravel()[None, :] - (mask @ sq.T).toarray()
    norms = np.sqrt(np.maximum(squared, 0))
    rows = np.arange(len(questions))
    denominator = norms * norms[rows, anchors, None]
    similarity = np.divide(dot, denominator, out=np.zeros_like(dot), where=denominator > 1e-10)
    similarity[rows, anchors] = 0
    return similarity / np.maximum(similarity.max(axis=1, keepdims=True), 1e-10)


def candidate_pools(base, index, excluded, feedback):
    from src.experiment.retrieval import top

    ranked = top(base, base.shape[1])
    pools = []
    for row, ignore in zip(ranked, excluded, strict=True):
        candidates = set(row[:5])
        for doc in row[:5]:
            for term, neighbors in index[doc]:
                if term not in ignore:
                    candidates.update(neighbors)
        pools.append(sorted(candidates))
    expanded = np.full((len(base), max(map(len, pools))), -1, dtype=np.int16)
    plain = np.full_like(expanded, -1)
    tfidf = np.full_like(expanded, -1)
    feedback_ranking = top(feedback, expanded.shape[1])
    for i, ids in enumerate(pools):
        expanded[i, : len(ids)] = ids
        plain[i, : len(ids)] = ranked[i, : len(ids)]
        tfidf[i, : len(ids)] = feedback_ranking[i, : len(ids)]
    return np.stack((plain, expanded, tfidf))


def rank(docs, questions, dense):
    from src.experiment.retrieval import BM25, scale, tokens, top

    lex = BM25(docs).score(questions)
    base = 0.6 * scale(lex, top(lex, 100)) + 0.4 * scale(dense, top(dense, 100))
    index = named_index(docs)
    excluded = [set(tokens(q)) for q in questions]
    ids = np.arange(len(docs))
    perm = np.random.default_rng(SEED).permutation(ids)
    rankings = []
    for order in [ids, ids[::-1]]:
        seeds = top(base, 5, order)
        feedback = feedback_scores(docs, questions, seeds[:, 0])
        scores = {
            "bm25": lex,
            "e5": dense,
            "hybrid": base,
            "feedback": base + 0.4 * feedback,
            "shuffled": transfer(base, seeds, index, excluded, perm),
            "graph": transfer(base, seeds, index, excluded, ids),
        }
        rankings.append(np.stack([top(scores[m], 10, order) for m in METHODS]))
        if order is ids:
            pools = candidate_pools(base, index, excluded, scores["feedback"])
    return np.stack(rankings).astype(np.int16), pools


def indicators(top, gold):
    seen = (top[..., None] == gold[:, None, :]).any(axis=-1)
    return np.stack([seen[..., :5].sum(-1) == 2, seen.sum(-1) == 2, seen[..., :5].any(-1)], axis=-1)


def confidence(delta, group, samples=10000):
    """Cluster bootstrap retaining equal weight per sampled question, not per group."""
    _, idx, counts = np.unique(group, return_inverse=True, return_counts=True)
    totals = np.zeros((len(counts), *delta.shape[1:]))
    np.add.at(totals, idx, delta)
    rng = np.random.default_rng(SEED)
    values = []
    for start in range(0, samples, 250):
        draw = rng.integers(len(counts), size=(min(samples - start, 250), len(counts)))
        values.append(totals[draw].sum(1) / counts[draw].sum(1)[:, None, None])
    return np.quantile(np.concatenate(values), (0.025, 0.975), axis=0)


def coverage(pools, gold):
    counts = (pools >= 0).sum(axis=-1)
    if not np.all(counts == counts[0]):
        raise ValueError("Candidate pools must match in size")
    found = (pools[..., None] == gold[:, None, :]).any(axis=-2).all(axis=-1)
    return {
        "size_mean": float(counts.mean()),
        "size_p50_p90_max": np.quantile(counts, [0.5, 0.9, 1]).tolist(),
        "both_hybrid": int(found[0].sum()),
        "both_expanded": int(found[1].sum()),
        "both_feedback": int(found[2].sum()),
        "expanded_but_not_feedback": int((found[1] & ~found[2]).sum()),
        "feedback_but_not_expanded": int((found[2] & ~found[1]).sum()),
        "expanded_wins": int((found[1] & ~found[0]).sum()),
        "expanded_losses": int((found[0] & ~found[1]).sum()),
    }


def summary(top, pools, gold, group, exclude, near_docs, near_questions, n_bridges, device):
    n = len(gold)
    ndocs = len(np.unique(gold))
    if top.shape != (2, len(METHODS), n, 10) or (top < 0).any() or (top >= ndocs).any():
        raise ValueError("Invalid ranking")
    if (np.diff(np.sort(top, axis=-1), axis=-1) == 0).any() or (gold[:, 0] == gold[:, 1]).any():
        raise ValueError("Duplicate document")
    names = ("Both@5", "Both@10", "Any@5")
    scores = indicators(top, gold)
    delta = (scores[0, -1].astype(int) - scores[0, :-1]).transpose(1, 0, 2)
    baseline = scores[0, METHODS.index("e5")]
    extra = scores[0, METHODS.index("feedback")].astype(int) - baseline
    delta = np.concatenate([delta, extra[:, None, :]], axis=1)
    ci = confidence(delta, group)

    def paired(j):
        return {
            name: {
                "delta": float(delta[:, j, m].mean()),
                "ci95": ci[:, j, m].tolist(),
                "wins": int((delta[:, j, m] > 0).sum()),
                "losses": int((delta[:, j, m] < 0).sum()),
            }
            for m, name in enumerate(names)
        }

    _, sizes = np.unique(group, return_counts=True)
    result = {
        "sha256": SHA,
        "candidate_coverage": coverage(pools, gold),
        "seed": SEED,
        "device": str(device),
        "n": n,
        "n_docs": ndocs,
        "n_components": len(sizes),
        "max_component": int(sizes.max()),
        "n_bridges": int(n_bridges),
        "near_docs": int(near_docs),
        "near_questions": int(near_questions),
        "clean_n": int((~exclude).sum()),
        "metrics": {},
        "reversed_ties": {},
        "clean": {},
        "graph_minus": {},
        "feedback_minus_e5": paired(-1),
        "changed_sets_at_5": {},
    }
    for j, method in enumerate(METHODS):
        for key, values in [
            ("metrics", scores[0, j]),
            ("reversed_ties", scores[1, j]),
            ("clean", scores[0, j, ~exclude]),
        ]:
            result[key][method] = dict(zip(names, values.mean(axis=0).tolist()))
        result["changed_sets_at_5"][method] = int(
            (np.sort(top[0, j, :, :5]) != np.sort(top[1, j, :, :5])).any(1).sum()
        )
        if method != "graph":
            result["graph_minus"][method] = paired(j)
    return result


def build(device=None):
    rows = load()
    docs, questions, gold = corpus(rows)
    dense, backend = dense_scores(docs, questions, device)
    top, pools = rank(docs, questions, dense)
    bridges = [r["meta"]["bridge_answers"] for r in rows]
    info = groups(docs, questions, gold, bridges)
    return dict(top=top, pools=pools, gold=gold, device=backend, **info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"])
    args = parser.parse_args()
    if args.build:
        data = build(args.device)
        result = summary(**data)
        REPLAY.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(REPLAY, **data)
        REPORT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    else:
        with np.load(REPLAY, allow_pickle=False) as data:
            result = summary(**data)
        if result != json.loads(REPORT.read_text()):
            raise ValueError("Saved MultiQ metrics mismatch")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()

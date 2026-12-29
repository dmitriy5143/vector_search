"""Fixed-budget support retrieval on two partitions of MuSiQue-Ans dev."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SEED = 20261230
COUNT = 200
SOURCE = Path(".cache/bridge/data.zip")
MEMBER = "data/musique_ans_v1.0_dev.jsonl"
DIGEST = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
RESULT = Path("results/bridge_pilot")


def rows_for(confirm=False):
    pilot = random.Random(SEED).sample(range(2417), COUNT)
    if not confirm:
        return pilot
    return sorted(set(range(2417)).difference(pilot))


def sample(confirm=False):
    with ZipFile(SOURCE) as archive:
        raw = archive.read(MEMBER)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Check MuSiQue-Ans dev checksum")
    lines = raw.splitlines()
    assert len(lines) == 2417
    rows = rows_for(confirm)
    prompts, pools, labels = [], [], []
    for row in rows:
        item = json.loads(lines[row])
        candidates = sorted(item["paragraphs"], key=lambda p: (p["title"], p["paragraph_text"]))
        assert item["answerable"] and 5 <= len(candidates) <= 20
        prompts.append(item["question"])
        pools.append([(p["title"], p["paragraph_text"]) for p in candidates])
        labels.append([p["is_supporting"] for p in candidates] + [False] * (20 - len(candidates)))
    return rows, prompts, pools, np.array(labels, bool)


def dense_scores(prompts, pools):
    import torch

    torch.set_num_threads(2)
    from src.experiment.encoder import Encoder

    encoder = Encoder(device="cpu")
    docs = [title + "\n" + body for pool in pools for title, body in pool]
    unique = list(dict.fromkeys(docs))
    queries = encoder.encode(prompts, "query", batch_size=24, cache=False)
    vectors = encoder.encode(unique, "passage", batch_size=24, cache=False)
    by_doc = dict(zip(unique, vectors))
    scores = np.full((len(prompts), 20), np.nan)
    for i, pool in enumerate(pools):
        scores[i, : len(pool)] = [queries[i] @ by_doc[title + "\n" + body] for title, body in pool]
    return scores


def lexical_features(question, pool):
    """Use only the text of the question and its candidate paragraphs."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    def tokens(text):
        return [w for w in re.findall(r"\w+", text.lower()) if w not in ENGLISH_STOP_WORDS]

    query = set(tokens(question))
    titles = [set(tokens(re.sub(r"\s*\([^()]*\)$", "", t))) for t, _ in pool]
    bodies = [set(tokens(text)) for _, text in pool]
    docs = [Counter(tokens(t + " " + text)) for t, text in pool]
    n = len(docs)
    freq = Counter(w for d in docs for w in d)
    idf = {w: math.log((n + 1) / (df + 0.5)) for w, df in freq.items()}
    avg = max(1, sum(d.total() for d in docs) / n)
    bm25 = np.zeros(n)
    for i, d in enumerate(docs):
        k = 1.2 * (0.25 + 0.75 * d.total() / avg)
        bm25[i] = math.fsum(idf[w] * d[w] * 2.2 / (k + d[w]) for w in query.intersection(d))

    def weight(words):
        return math.fsum(idf[w] for w in words)

    # A bridge must include a new term. Do not connect passages merely
    # because the question mentions a popular entity in both.
    edges = np.zeros((n, n))
    for j, title in enumerate(titles):
        if not title - query:
            continue
        for i, body in enumerate(bodies):
            common = body & title
            if i != j and common - query:
                coverage = weight(common) / weight(title)
                edges[i, j] = coverage**2

    # Text-only feedback baseline, using shared IDF-weighted body terms.
    new_terms = [b - query for b in bodies]
    mass = [weight(b) for b in new_terms]
    similarity = np.zeros_like(edges)
    for i in range(n):
        for j in range(i):
            denom = math.sqrt(mass[i] * mass[j])
            if denom:
                similarity[i, j] = similarity[j, i] = weight(new_terms[i] & new_terms[j]) / denom
    return bm25, edges, similarity


def features(prompts, pools):
    bm25 = np.full((len(prompts), 20), np.nan)
    edges = np.zeros((len(prompts), 20, 20))
    similarity = np.zeros_like(edges)
    for i, (q, pool) in enumerate(zip(prompts, pools, strict=True)):
        n = len(pool)
        bm25[i, :n], edges[i, :n, :n], similarity[i, :n, :n] = lexical_features(q, pool)
    return {"bm25": bm25, "edges": edges, "similarity": similarity}


def norm(scores):
    low = np.min(scores)
    return (scores - low) / max(1e-12, np.max(scores) - low)


def expand(base, graph):
    trust = np.exp((base - base.max()) / 0.15)
    return base + 0.35 * (trust[:, None] * graph).max(axis=0)


def rank(bm25, dense, edges, similarity):
    rng = np.random.default_rng(SEED)
    methods = {}
    for i in range(len(dense)):
        n = np.isfinite(dense[i]).sum()
        lex = bm25[i, :n]
        e5 = dense[i, :n]
        base = (norm(lex) + norm(e5)) / 2
        anchor = np.argmax(base)
        adj = edges[i, :n, :n]
        perm = rng.permutation(n)

        feedback = base + 0.35 * norm(similarity[i, anchor, :n])
        bridge = expand(base, adj)

        scores = {
            "bm25": lex,
            "e5": e5,
            "hybrid": base,
            "feedback": feedback,
            "shuffled": expand(base, adj[perm][:, perm]),
            "bridge": bridge,
            "mix": (bridge + feedback) / 2,
        }
        for method, values in scores.items():
            methods.setdefault(method, []).append(np.argsort(-values, kind="stable")[:5])
    return {name: np.stack(top) for name, top in methods.items()}


def metrics(top, gold):
    support = gold.sum(axis=1)
    hits = np.take_along_axis(gold, top, axis=1).cumsum(axis=1)
    return {
        f"{name}@{k}": fn(hits[:, k - 1], support)
        for k in (2, 5)
        for name, fn in [("all", np.equal), ("recall", np.divide)]
    }


def paired(delta):
    """Paired percentile bootstrap. Batch so replay stays light on memory."""
    rng = np.random.default_rng(SEED)
    estimates = np.concatenate(
        [rng.choice(delta, (250, len(delta))).mean(axis=1) for _ in range(40)]
    )
    return {
        "delta": float(delta.mean()),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def describe(ranks, gold, mask, full=False):
    scores = {method: metrics(top[mask], gold[mask]) for method, top in ranks.items()}
    means = {method: {k: float(v.mean()) for k, v in m.items()} for method, m in scores.items()}
    comparisons = {}
    for method, baseline in [
        ("bridge", "hybrid"),
        ("bridge", "shuffled"),
        ("bridge", "feedback"),
        ("feedback", "hybrid"),
        ("mix", "feedback"),
        ("mix", "bridge"),
    ]:
        comparisons[f"{method}_minus_{baseline}"] = {
            k: paired(x.astype(float) - scores[baseline][k])
            for k, x in scores[method].items()
            if full or k == "all@5"
        }
    return {"n": int(mask.sum()), "means": means, "paired": comparisons}


def summarize(rows, gold, fresh=None, **inputs):
    confirm = fresh is not None
    assert list(rows) == rows_for(confirm)
    valid = np.isfinite(inputs["dense"])
    assert np.array_equal(np.isfinite(inputs["bm25"]), valid)
    assert np.all(valid[:, :5]) and not np.any(~valid[:, :-1] & valid[:, 1:])
    assert not np.any(gold & ~valid)
    ranks = rank(**inputs)
    counts = gold.sum(axis=1)
    assert np.all((counts >= 2) & (counts <= 4))
    report = {
        "phase": "confirmation" if confirm else "pilot",
        "seed": SEED,
        "dev_sha256": DIGEST,
        "primary": "mix_minus_feedback" if confirm else "bridge_minus_hybrid",
        "pool_sizes": dict(Counter(map(str, valid.sum(axis=1)))),
        "support_sizes": dict(Counter(map(str, counts))),
        "all": describe(ranks, gold, counts > 0, full=True),
        "two": describe(ranks, gold, counts == 2),
        "three_plus": describe(ranks, gold, counts >= 3),
    }
    if confirm:
        report["no_pilot_support_or_prompt"] = describe(ranks, gold, fresh)
    return report


def fresh_mask(prompts, pools, gold):
    # Diagnostic filter for evaluation only. Never passed to rank().
    _, prior, docs, labels = sample()
    questions = set(prior)
    support = {
        d for pool, rel in zip(docs, labels, strict=True) for i, d in enumerate(pool) if rel[i]
    }
    return np.array(
        [
            q not in questions and not any(rel[i] and d in support for i, d in enumerate(pool))
            for q, pool, rel in zip(prompts, pools, gold, strict=True)
        ]
    )


def build(confirm):
    rows, prompts, pools, labels = sample(confirm)
    dense = dense_scores(prompts, pools)
    extra = {"fresh": fresh_mask(prompts, pools, labels)} if confirm else {}
    return {"rows": rows, "gold": labels, "dense": dense, **features(prompts, pools), **extra}


def run(confirm, arrays=None):
    stem = RESULT.with_name("bridge_pilot_confirmation") if confirm else RESULT
    replay, output = stem.with_suffix(".npz"), stem.with_suffix(".json")
    if arrays is not None:
        np.savez_compressed(replay, **arrays)
    with np.load(replay, allow_pickle=False) as archive:
        report = summarize(**archive)
    if arrays is not None:
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    elif report != json.loads(output.read_text()):
        raise RuntimeError(f"Replay differs from {output}")
    print(report["phase"], report["all"]["n"])
    for name, means in report["all"]["means"].items():
        print(f"{name:10s}", " ".join(f"{key}={value:.4f}" for key, value in means.items()))
    print(report["primary"], report["all"]["paired"][report["primary"]]["all@5"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--build", action="store_true", help="Recompute features using local data and E5."
    )
    mode.add_argument(
        "--verify", action="store_true", help="Check saved metrics offline (default)."
    )
    args = parser.parse_args()
    for confirm in [False, True]:
        run(confirm, build(confirm) if args.build else None)


if __name__ == "__main__":
    main()

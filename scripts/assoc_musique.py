"""Text-only association features for MuSiQue-Ans. Split labels kept outside feature calls."""

import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

from scripts import bridge_pilot as pilot

TRAIN_MEMBER = "data/musique_ans_v1.0_train.jsonl"
TRAIN_SHA = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"
TRAIN_OUT = Path(".cache/assoc_musique_train.npz")
DEV_OUT = Path(".cache/assoc_musique_dev.npz")
REFERENCE = Path("results/bridge_pilot_confirmation.npz")
SEED = 20261230
TRAIN_N = 5000


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def lines(member, digest):
    with ZipFile(pilot.SOURCE) as archive:
        raw = archive.read(member)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected {member} checksum")
    return raw.splitlines()


def train_data():
    blocked = {canonical(json.loads(s)["question"]) for s in lines(pilot.MEMBER, pilot.DIGEST)}
    train = lines(TRAIN_MEMBER, TRAIN_SHA)
    eligible = [
        i for i, s in enumerate(train) if canonical(json.loads(s)["question"]) not in blocked
    ]
    rows = random.Random(SEED).sample(eligible, TRAIN_N)
    prompts, pools = [], []
    labels = np.zeros((TRAIN_N, 20), dtype=bool)
    for i, row in enumerate(rows):
        item = json.loads(train[row])
        candidates = sorted(item["paragraphs"], key=lambda p: (p["title"], p["paragraph_text"]))
        assert 5 <= len(candidates) <= 20
        prompts.append(item["question"])
        pools.append([(p["title"], p["paragraph_text"]) for p in candidates])
        labels[i, : len(candidates)] = [p["is_supporting"] for p in candidates]
    print(f"train={len(train)} eligible={len(eligible)} sampled={len(rows)}", flush=True)
    return rows, prompts, pools, labels


def embeddings(prompts, pools, device="mps"):
    import torch

    from src.experiment.encoder import Encoder

    torch.set_num_threads(2)
    encoder = Encoder(device=device)
    docs = [title + "\n" + body for pool in pools for title, body in pool]
    unique = list(dict.fromkeys(docs))
    queries = encoder.encode(prompts, "query", batch_size=96, cache=False)
    vectors = encoder.encode(unique, "passage", batch_size=96, cache=False)
    by_doc = dict(zip(unique, vectors, strict=True))
    scores = np.full((len(prompts), 20), np.nan)
    for i, pool in enumerate(pools):
        scores[i, : len(pool)] = [queries[i] @ by_doc[title + "\n" + body] for title, body in pool]
    return scores


NAMES = (
    "blend",
    "lexical",
    "dense",
    "title_overlap",
    "title_coverage",
    "log_doc_words",
    "bm25",
    "e5",
    "bridge",
    "feedback",
    "mix",
    "query_coverage",
    "query_idf_coverage",
    "query_numbers",
    "name_coverage",
    "body_coverage",
    "exact_title_question",
    "incoming",
    "outgoing",
    "similarity_max",
    "incoming_sum",
    "outgoing_sum",
    "similarity_sum",
    "query_gain_max",
    "new_title_coverage",
    "query_words",
)
EDGE_NAMES = (
    "title",
    "reverse",
    "similarity",
    "query_gain",
    "query_union",
    "query_overlap",
    "complement",
    "new_title",
    "exact_title",
    "exact_reverse",
)


def features(question, pool, bm25, dense, title, similarity):
    """No candidate indices, corpus-global IDs, labels, or answer annotations."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    def words(text):
        return [w for w in re.findall(r"\w+", text.lower()) if w not in ENGLISH_STOP_WORDS]

    def phrase(text):
        return " " + " ".join(re.findall(r"\w+", text.lower())) + " "

    n = len(pool)
    lex, sem = pilot.norm(bm25), pilot.norm(dense)
    base = (lex + sem) / 2
    # Match the pilot tie-break by text, independently of the supplied order.
    anchor = min(np.flatnonzero(base == base.max()), key=lambda i: pool[i])
    feedback = base + 0.35 * pilot.norm(similarity[anchor])
    bridge = pilot.expand(base, title)
    mix = (bridge + feedback) / 2
    p = np.exp((base - base.max()) / 0.15)
    p_norm = p / p.sum()
    query = set(words(question))
    names = {w.lower() for w in re.findall(r"\w+", question) if w[0].isupper()} & query
    digits = {w for w in query if w.isdecimal()}
    headings = [re.sub(r"\s*\([^()]*\)$", "", t) for t, _ in pool]
    titles = [set(words(t)) for t in headings]
    bodies = [set(words(body)) for _, body in pool]
    docs = [a | b for a, b in zip(titles, bodies, strict=True)]
    df = Counter(w for d in docs for w in d if w in query)
    terms = sorted(query)
    idf = np.array([math.log((n + 1) / (df[w] + 0.5)) for w in terms])
    idf /= max(idf.sum(), 1.0e-12)
    covered = np.array([[w in d for w in terms] for d in docs], dtype=float)
    coverage = covered @ idf
    common = (covered * idf) @ covered.T
    gain = np.maximum(0, coverage[None, :] - common)
    union = coverage[None, :] + coverage[:, None] - common

    new_title = np.zeros_like(title)
    exact = np.zeros_like(title)
    body_text = [phrase(b) for _, b in pool]
    q_text = phrase(question)
    exact_q = np.zeros(n)
    for j, t in enumerate(titles):
        unseen = t - query
        key = phrase(headings[j])
        exact_q[j] = bool(t and key in q_text)
        if unseen:
            for i, body in enumerate(bodies):
                if i != j:
                    new_title[i, j] = len(unseen & body) / len(unseen)
                    exact[i, j] = key in body_text[i]

    def overlap(items, lookup):
        return [len(row & lookup) / max(len(lookup), 1) for row in items]

    channels = [
        base,
        lex,
        sem,
        overlap(titles, query),
        [len(t & query) / max(len(t), 1) for t in titles],
        [math.log1p(len(body.split())) for _, body in pool],
        bm25,
        dense,
        bridge,
        feedback,
        mix,
        overlap(docs, query),
        coverage,
        overlap(docs, digits),
        overlap(docs, names),
        overlap(bodies, query),
        exact_q,
        (p[:, None] * title).max(0),
        (p[:, None] * title.T).max(0),
        (p[:, None] * similarity).max(0),
        p_norm @ title,
        p_norm @ title.T,
        p_norm @ similarity,
        (p[:, None] * gain).max(0),
        (p[:, None] * new_title).max(0),
        np.full(n, len(terms)),
    ]
    edges = np.stack(
        [
            title,
            title.T,
            similarity,
            gain,
            union,
            common,
            gain * (title + title.T) / 2,
            new_title,
            exact,
            exact.T,
        ],
        axis=-1,
    )
    edges[np.arange(n), np.arange(n)] = 0
    return np.stack(channels, axis=-1), edges


def assemble(rows, prompts, pools, gold, dense, archive=None):
    n = len(rows)
    x = np.zeros((n, 20, len(NAMES)), np.float32)
    edges = np.zeros((n, 20, 20, len(EDGE_NAMES)), np.float32)
    valid = np.arange(20)[None, :] < np.array(list(map(len, pools)))[:, None]
    np.testing.assert_array_equal(valid, np.isfinite(dense))
    if archive is not None:
        np.testing.assert_array_equal(archive["rows"], rows)
        np.testing.assert_array_equal(archive["gold"], gold)
    for i, (prompt, pool) in enumerate(zip(prompts, pools, strict=True)):
        k = len(pool)
        if archive is None:
            bm25, title, sim = pilot.lexical_features(prompt, pool)
        else:
            bm25 = archive["bm25"][i, :k]
            title = archive["edges"][i, :k, :k]
            sim = archive["similarity"][i, :k, :k]
        x[i, :k], edges[i, :k, :k] = features(prompt, pool, bm25, dense[i, :k], title, sim)
        if i % 1000 == 0:
            print("features", i, "/", n, flush=True)
    if not np.isfinite(x).all() or not np.isfinite(edges).all() or (gold & ~valid).any():
        raise ValueError("Invalid feature values or masks")
    result = {
        "rows": np.array(rows),
        "valid": valid,
        "gold": gold,
        "names": np.array(NAMES),
        "edge_names": np.array(EDGE_NAMES),
        "x": x,
        "edges": edges,
    }
    if archive is not None:
        initial = pilot.rank(archive["bm25"], dense, archive["edges"], archive["similarity"])["mix"]
        all5 = pilot.metrics(initial, gold)["all@5"]
        if (len(all5), all5.sum()) != (2217, 833):
            raise ValueError("Dev pilot replay mismatch")
        packed = np.where(valid, x[:, :, NAMES.index("mix")], -np.inf)
        np.testing.assert_array_equal(np.argsort(-packed, axis=1, kind="stable")[:, :5], initial)
        result["initial"] = initial.astype(np.int64)
    return result


def fresh_support(train_pools, dev_pools, dev_gold):
    """Diagnostic slice only, after all ranking features have been produced."""
    seen = {doc for pool in train_pools for doc in pool}
    return np.array(
        [
            all(doc not in seen for i, doc in enumerate(pool) if labels[i])
            for pool, labels in zip(dev_pools, dev_gold, strict=True)
        ],
        dtype=bool,
    )


def save(path, arrays):
    # Readers see either the complete previous file or the complete update.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def build_dev(train_pools):
    with np.load(REFERENCE, allow_pickle=False) as raw:
        archive = dict(raw)
    dev = pilot.sample(True)
    result = assemble(*dev, archive["dense"], archive)
    result["fresh_support"] = fresh_support(train_pools, dev[2], dev[3])
    save(DEV_OUT, result)


def build_train(device="mps"):
    rows, prompts, pools, labels = train_data()
    dense = embeddings(prompts, pools, device)
    save(TRAIN_OUT, assemble(rows, prompts, pools, labels, dense))
    return pools


def overlap(train, dev):
    """Report source reuse separately, never used for scoring or row sampling."""

    def describe(data):
        _, prompts, pools, labels = data
        documents = {d for pool in pools for d in pool}
        supports = [
            {d for i, d in enumerate(pool) if mask[i]}
            for pool, mask in zip(pools, labels, strict=True)
        ]
        return {
            "questions": {canonical(q) for q in prompts},
            "titles": {t for t, _ in documents},
            "bodies": {b for _, b in documents},
            "documents": documents,
            "supports": set.union(*supports),
        }, supports

    sources, _ = describe(train)
    target, supports = describe(dev)
    counts = {
        k: {"train": len(v), "dev": len(target[k]), "both": len(v & target[k])}
        for k, v in sources.items()
    }
    for key in ["documents", "supports"]:
        counts["dev_questions_reusing_" + key] = sum(bool(q & sources[key]) for q in supports)
    counts["dev_questions_reusing_candidate"] = sum(
        bool(set(pool) & sources["documents"]) for pool in dev[2]
    )
    return counts


def verify():
    """Rebuild every term feature. Train E5 scores are reused, not independently verified."""
    train = train_data()
    dev = pilot.sample(True)
    with np.load(REFERENCE, allow_pickle=False) as archive:
        source = dict(archive)
    lexical = pilot.features(dev[1], dev[2])
    for key, values in lexical.items():
        np.testing.assert_array_equal(values, source[key])
    for saved, data, reference in [(TRAIN_OUT, train, None), (DEV_OUT, dev, source)]:
        with np.load(saved, allow_pickle=False) as stored:
            if reference is None:
                dense = stored["x"][:, :, NAMES.index("e5")].astype(float)
                dense[~stored["valid"]] = np.nan
            else:
                dense = reference["dense"]
            replay = assemble(*data, dense, reference)
            if reference is not None:
                replay["fresh_support"] = fresh_support(train[2], dev[2], dev[3])
                assert replay["fresh_support"].sum() == 1321
            if set(stored.files) != set(replay):
                raise ValueError(f"Unexpected keys in {saved}")
            for key, values in replay.items():
                np.testing.assert_array_equal(stored[key], values, strict=True)
            print("Verified", saved)
    print(json.dumps(overlap(train, dev), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Rebuild both local feature archives")
    mode.add_argument("--verify", action="store_true", help="Check saved data (default)")
    mode.add_argument("--audit", action="store_true", help="Report source overlap only")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    if args.build:
        train_pools = build_train(args.device)
        build_dev(train_pools)
    elif args.audit:
        print(json.dumps(overlap(train_data(), pilot.sample(True)), indent=2))
    else:
        verify()


if __name__ == "__main__":
    main()

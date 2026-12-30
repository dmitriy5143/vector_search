"""Frozen LongMemEval dialogue retrieval. The selector only sees question and text."""

import argparse
import hashlib
import json
import math
import mmap
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
URL = f"https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/{REVISION}"
FILES = {
    "s": ("s.json", 277383467, "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"),
    "m": (
        "m.prefix",
        188743680,
        "83bcc9a10470be061b8beff11987d1dabd892ca881d48bc732033bba57799fb2",
    ),
}
METHODS = ("U", "S", "E", "US", "U_turn", "USE")
FIELDS = re.compile(
    r"has_answer|answer_session_ids|question_id|haystack_dates|haystack_session_ids|haystack_sessions|answer_[0-9a-f]{8}",
    re.IGNORECASE,
)
TOKEN = re.compile(r"[^\W_]+")
M_TIES = "27f47f3ea4661142c21cd8786757ef5a89ceca8b54bdb09450e3f159ecd9e53d"
PROTOCOL = "7449157d6dfa0725c3792defbc725677c119b31d6fe7de4eae955cd41459bad9"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(root, variant, fetch):
    name, size, expected = FILES[variant]
    path = root / name
    if fetch and not path.exists():
        import requests

        root.mkdir(exist_ok=True, parents=True)
        headers = {"Range": f"bytes=0-{size - 1}"} if variant == "m" else {}
        part = path.with_suffix(".part")
        with requests.get(
            f"{URL}/longmemeval_{variant}_cleaned.json", stream=True, timeout=90, headers=headers
        ) as res:
            res.raise_for_status()
            if variant == "m":
                require(res.status_code == 206, "server did not honor the M byte limit")
            with part.open("wb") as file:
                for data in res.iter_content(2**20):
                    file.write(data)
                    require(file.tell() <= size, "download too large")
        require(sha(part) == expected, "download hash mismatch")
        part.replace(path)
    require(path.stat().st_size == size and sha(path) == expected, "unexpected input snapshot")
    return path


def rows(path):
    # Both immutable files are indented arrays. M is cut inside item 35.
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = 0
        while (i := data.find(b"\n    {", start)) != -1:
            stop = data.find(b"\n    }", i)
            if stop == -1:
                return
            start = stop + 6
            yield json.loads(data[i:start])


@lru_cache(maxsize=1)
def snowball():
    import snowballstemmer

    return snowballstemmer.stemmer("english")


@lru_cache(maxsize=250_000)
def stem(word):
    return snowball().stemWord(word)


def session_key(session):
    body = json.dumps(session, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(body).digest()


def texts(item):
    sessions = [tuple((t["role"], t["content"]) for t in h) for h in item["haystack_sessions"]]
    require(all(role in ("assistant", "user") for h in sessions for role, _ in h), "unknown role")
    require(
        not FIELDS.search(item["question"])
        and not any(FIELDS.search(s) for h in sessions for _, s in h),
        "inline labels",
    )
    return sessions


def project(text, query):
    tokens = TOKEN.findall(text.lower())
    return len(tokens), Counter(t for t in map(stem, tokens) if t in query)


def pool(turns):
    counts = Counter()
    n = 0
    for length, terms in turns:
        counts.update(terms)
        n += length
    return n, counts


def exchanges(turns):
    i = 0
    while i < len(turns):
        if i + 1 < len(turns) and turns[i][0] == "user" and turns[i + 1][0] == "assistant":
            yield pool([turns[i][1], turns[i + 1][1]])
            i += 2
        else:
            yield turns[i][1]
            i += 1


def bm25(docs):
    if not docs:
        return []
    size = len(docs)
    avg = sum(length for length, _ in docs) / size or 1.0
    df = Counter(t for _, terms in docs for t in terms)
    idf = {t: math.log1p((size - freq + 0.5) / (freq + 0.5)) for t, freq in df.items()}
    out = []
    for length, terms in docs:
        norm = 1.2 * (0.25 + 0.75 * length / avg)
        out.append(math.fsum(idf[t] * tf * 2.2 / (tf + norm) for t, tf in terms.items()))
    return out


def max_pool(groups):
    scores = iter(bm25([doc for group in groups for doc in group]))
    return [max((next(scores) for _ in group), default=0.0) for group in groups]


def reciprocal(scores):
    by_score = {}
    n = 0
    for score, count in sorted(Counter(scores).items(), reverse=True):
        by_score[score] = 1 / (10 + n + (count + 1) / 2)
        n += count
    return [by_score[v] for v in scores]


def channels(question, sessions):
    """Scores use only query stems and turn-level lengths, frequencies and roles."""
    query = set(map(stem, TOKEN.findall(question.lower())))
    users, whole, local = [], [], []
    for h in sessions:
        doc = [(role, project(text, query)) for role, text in h]
        users.append([x for role, x in doc if role == "user"])
        whole.append(pool(x for _, x in doc))
        local.append(list(exchanges(doc)))
    u = bm25([pool(g) for g in users])
    s = bm25(whole)
    e = max_pool(local)
    us = [a + b for a, b in zip(reciprocal(u), reciprocal(s), strict=True)]
    use = [a + b for a, b in zip(us, reciprocal(e), strict=True)]
    return dict(zip(METHODS, (u, s, e, us, max_pool(users), use), strict=True))


def rank(question, sessions):
    return {
        name: sorted(range(len(sessions)), key=score.__getitem__, reverse=True)[:10]
        for name, score in channels(question, sessions).items()
    }


def predict(record):
    sessions = texts(record)
    keys = list(map(session_key, sessions))
    order = sorted(range(len(keys)), key=keys.__getitem__)
    by_rank = rank(record["question"], [sessions[i] for i in order])
    # Original offsets only reappear after retrieval to compare with labels.
    return {name: [order[j] for j in indices] for name, indices in by_rank.items()}, keys


def evaluate_record(record, index):
    pred, keys = predict(record)
    ids = record["haystack_session_ids"]
    targets = set(record["answer_session_ids"])
    gold = [j for j, x in enumerate(ids) if x in targets]
    require(
        len(ids) == len(keys) and targets and all(ids.count(t) == 1 for t in targets), "bad qrels"
    )
    copies = [j for j, k in enumerate(keys) if any(k == keys[g] for g in gold)]
    require(len(gold) == 1 or copies == gold, "ambiguous multi-session evidence")
    user = [
        j
        for j, h in enumerate(record["haystack_sessions"])
        if any(t["role"] == "user" and t.get("has_answer") for t in h)
    ]
    require(set(user) <= set(gold), "unexpected user annotations")
    require({d for d in ids if "answer" in d} == targets, "check upstream evaluation")
    meta = {
        "index": index,
        "kind": record["question_type"],
        "n": len(ids),
        "duplicates": len(keys) - len(set(keys)),
        "gold": gold,
        "user": user,
        "pred": pred,
    }
    if copies != gold:
        meta["copies"] = copies
    group_keys = {("id", ids[j]) for j in gold} | {("text", keys[j]) for j in gold}
    return meta, group_keys


def components(keys):
    parent = list(range(len(keys)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    seen = {}
    for i, group in enumerate(keys):
        for key in group:
            other = seen.setdefault(key, i)
            a, b = root(i), root(other)
            parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(keys))]


def process(root, fetch):
    result = {}
    s_index = {}
    for variant, expected in (("s", 500), ("m", 34)):
        path = source(root, variant, fetch)
        qs, keys = [], []
        for index, r in enumerate(rows(path)):
            qid = r["question_id"]
            if qid.endswith("_abs"):
                continue
            meta, group = evaluate_record(r, index)
            if variant == "s":
                require(qid not in s_index, "duplicate")
                s_index[qid] = (index, r["question"], group)
            else:
                i, q, reference = s_index[qid]
                require(q == r["question"] and reference == group, "M/S evidence mismatch")
                meta["pair"] = i
            qs.append(meta)
            keys.append(group)
            if len(qs) % 20 == 0:
                print(variant, len(qs), file=sys.stderr, flush=True)
        require(index + 1 == expected, "bad row count")
        for q, group_id in zip(qs, components(keys), strict=True):
            q["cluster"] = group_id
        result[variant] = qs
    return result


def hit(row, method, k, label="gold"):
    retrieved = set(row["pred"][method][:k])
    if "copies" in row:
        hits = len(retrieved.intersection(row["copies"]))
        return int(hits > 0 if label == "upper" else hits == len(row["copies"]))
    return len(set(row["gold" if label == "upper" else label]).intersection(retrieved))


def signs(deltas):
    """Two-sided exact sign randomization over nonzero cluster sums."""
    counts = Counter({0: 1})
    for d in deltas:
        if not d:
            continue
        both = Counter()
        for value, n in counts.items():
            both[value + d] += n
            both[value - d] += n
        counts = both
    observed = abs(sum(deltas))
    return sum(n for v, n in counts.items() if abs(v) >= observed) / sum(counts.values())


def holm(values):
    order = sorted(values, key=values.get)
    running = 0.0
    out = {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, values[k] * (len(order) - i)))
        out[k] = running
    return out


def statistics(data):
    ids, groups, size = np.unique(
        [q["cluster"] for q in data], return_inverse=True, return_counts=True
    )
    rep = np.random.default_rng(2025).integers(len(ids), size=(5000, len(ids)), dtype=np.int32)
    n_boot = size[rep].sum(axis=1)

    def all5(m):
        return np.array([hit(q, m, 5) == len(q["gold"]) for q in data], dtype=int)

    reference = all5("USE")
    out = {}
    for m in METHODS[:-1]:
        diff = reference - all5(m)
        deltas = np.bincount(groups, weights=diff).astype(int)
        ci = np.quantile(deltas[rep].sum(axis=1) / n_boot, [0.025, 0.975])
        out[m] = {
            "wins": int(sum(diff == 1)),
            "losses": int(sum(diff == -1)),
            "difference": round(float(diff.mean()), 7),
            "ci95": ci.round(7).tolist(),
            "p": signs(deltas.tolist()),
        }
    adjusted = holm({k: a["p"] for k, a in out.items()})
    for m, r in out.items():
        r["p"] = round(r["p"], 10)
        r["p_holm"] = round(adjusted[m], 10)
    return {
        "clusters": len(ids),
        "largest": int(size.max()),
        "comparisons": out,
        "superior": all(v["difference"] > 0 and v["p_holm"] < 0.05 for v in out.values()),
    }


def digest(rows_, label="gold"):
    count = len(rows_)
    sizes = [q["n"] for q in rows_]
    methods = {}
    target = "gold" if label == "upper" else label
    for m in METHODS:
        scores = {}
        for k in (5, 10):
            subj = [hit(q, m, k, label) / len(q[target]) for q in rows_]
            scores[f"complete{k}"] = subj.count(1.0)
            scores[f"all{k}"] = round(subj.count(1.0) / count, 7)
            scores[f"recall{k}"] = round(math.fsum(subj) / count, 7)
        methods[m] = scores
    return {
        "n": count,
        "sessions": [min(sizes), float(np.median(sizes)), max(sizes)],
        "duplicate_histories": sum(q["duplicates"] > 0 for q in rows_),
        "more_than_five": sum(len(q[target]) > 5 for q in rows_),
        "methods": methods,
    }


def summarize(dataset):
    s, m = dataset["s"], dataset["m"]
    require((len(s), len(m)) == (470, 34), "unexpected sample count")
    for data in (s, m):
        require(len({q["index"] for q in data}) == len(data), "repeated index")
        for q in data:
            require(set(q["pred"]) == set(METHODS), "missing method")
            require(q["gold"] and set(q["user"]) <= set(q["gold"]), "bad gold")
            for ranks in [q["gold"], *q["pred"].values()]:
                require(
                    len(set(ranks)) == len(ranks) and min(ranks) >= 0 and max(ranks) < q["n"],
                    "bad rank",
                )
            require(all(len(l) == 10 for l in q["pred"].values()), "invalid cutoff")
    require(
        not any("copies" in q for q in s) and [q["index"] for q in m if "copies" in q] == [2],
        "unexpected duplicate evidence",
    )
    user_rows = [q for q in s if q["user"]]
    require(len(user_rows) == 419, "wrong user subset")
    by_idx = {q["index"]: q for q in s}
    paired = [by_idx[q["pair"]] for q in m]
    require(len({q["pair"] for q in m}) == len(m), "duplicate matched item")
    require(all(q["kind"] == "single-session-assistant" for q in paired + m), "unmatched M subset")
    return {
        "s": digest(s),
        "inference": statistics(s),
        "s_user": digest(user_rows, "user"),
        "s_user_changed_qrels": sum(q["gold"] != q["user"] for q in user_rows),
        "s_single": digest([q for q in s if len(q["gold"]) == 1]),
        "s_multiple": digest([q for q in s if len(q["gold"]) > 1]),
        "s_type": {
            k: digest([q for q in s if q["kind"] == k]) for k in sorted({q["kind"] for q in s})
        },
        "s_matched": digest(paired),
        "m_prefix": digest(m),
        "m_upper": digest(m, "upper"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Recompute from raw data in this path")
    parser.add_argument("--download", action="store_true", help="Fetch missing files into --data")
    parser.add_argument(
        "--save", action="store_true", help="Replace archive with full recomputation"
    )
    args = parser.parse_args()
    require(sha(HERE / "M_TIES.md") == M_TIES, "tie protocol changed")
    require(sha(HERE / "PROTOCOL.md") == PROTOCOL, "protocol changed")
    if not args.data and (args.save or args.download):
        parser.error("pass --data")
    archive, summary = HERE / "predictions.json", HERE / "summary.json"
    data = process(args.data, args.download) if args.data else json.loads(archive.read_text())
    report = summarize(data)
    if args.save:
        archive.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        summary.write_text(json.dumps(report, indent=2) + "\n")
    else:
        require(json.loads(archive.read_text()) == data, "archive mismatch")
        require(json.loads(summary.read_text()) == report, "summary mismatch")
    print("S, All@5:", {m: x["complete5"] for m, x in report["s"]["methods"].items()})
    print("Verified 470 S, 419 user, 34 paired S and M.")


if __name__ == "__main__":
    main()

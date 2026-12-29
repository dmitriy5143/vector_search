"""ProofWriter OWA D5, evidence selection from facts and rules in the same theory."""

import hashlib
import json
import re
import struct
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

URL = "https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip"
# Two consecutive local ZIP entries only (train, dev). SHA-256 covers both headers and bodies.
START, DEV, END = 116144360, 122811654, 123744333
SHA = "1b2d523ac081063a437b6fec5721cb1f2fe009b4c8039bec28ba13a32ba92b67"
CACHE = Path(".cache/chain_proof.bin")
CAP = 25
STOP = {
    "is",
    "are",
    "does",
    "do",
    "if",
    "then",
    "and",
    "they",
    "the",
    "all",
    "it",
    "someone",
    "something",
    "things",
    "people",
}
NAMES = (
    "rule",
    "length",
    "body_length",
    "head_length",
    "query_length",
    "and",
    "negative",
    "query_negative",
    "subject_match",
    "query_tail_in_head",
    "query_tail_in_body",
    "query_cover",
    "head_query_cover",
    "body_query_cover",
    "head_cover",
    "body_cover",
    "head_incoming",
    "head_outgoing",
    "body_match_max",
    "head_match_max",
)
EDGE_NAMES = (
    "jaccard",
    "head_to_body",
    "body_to_head",
    "head_to_head",
    "body_to_body",
    "head_tail_in_body",
    "body_has_head_tail",
    "query_bridge",
)


def download(path=CACHE):
    if path.exists():
        blob = path.read_bytes()
    else:
        response = requests.get(URL, headers={"Range": f"bytes={START}-{END - 1}"}, timeout=90)
        response.raise_for_status()
        blob = response.content if response.status_code == 206 else response.content[START:END]
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Unexpected AI2 archive checksum")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    return blob


def theories(blob, split):
    """Inflate only one pinned member at a time."""
    member = blob[: DEV - START] if split == "train" else blob[DEV - START :]
    return decode(member, split)


def decode(member, split):
    n, extra = struct.unpack_from("<HH", member, 26)
    prefix = f"proofwriter-dataset-V2020.12.3/OWA/depth-5/meta-{split}.jsonl"
    if member[30 : 30 + n] != prefix.encode():
        raise ValueError(split)
    raw = zlib.decompress(member[30 + n + extra :], -15)
    for line in raw.splitlines():
        yield json.loads(line)


def support(q):
    """Keep only queries with one distinct annotated set, independent of proof order."""
    if q["QDep"] not in (4, 5) or q["strategy"] != "proof":
        return None
    alternatives = {
        frozenset(re.findall(r"(?:triple|rule)\d+", p["representation"]))
        for p in q["proofsWithIntermediates"]
    }
    if len(alternatives) != 1:
        return None
    ids = next(iter(alternatives))
    return ids if 6 <= len(ids) <= 8 else None


def tokens(text):
    return [w.removesuffix("s") for w in re.findall("[a-z]+", text.lower()) if w not in STOP]


def clauses(text):
    # Approximate surface split, e.g. 'Blue people are kind.' or 'If ... then ...'
    parts = re.split(r" then | (?:things|people) are ", text.lower(), maxsplit=1)
    return (set(tokens(parts[0])) if len(parts) == 2 else set(), tokens(parts[-1]))


def features(question, documents):
    """No logical forms, proof metadata, labels or source indices as input."""
    query = tokens(question)
    q = set(query)
    subjects = []
    for text in documents:
        body, tail = clauses(text)
        head = set(tail)
        full = head | body
        subjects.append((body, head, tail[-1], full))
    x = []
    links = []
    for text, (b, h, t, words) in zip(documents, subjects, strict=True):
        edges = []
        for other_b, other_h, other_t, other in subjects:
            edges.append(
                [
                    len(words & other) / len(words | other),
                    len(h & other_b) / len(h),
                    len(b & other_h) / len(other_h),
                    len(h & other_h) / len(h | other_h),
                    len(b & other_b) / max(1, len(b | other_b)),
                    t in other_b,
                    other_t in b,
                    len((words & other) - q),
                ]
            )
        links.append(edges)
        x.append(
            [
                bool(b),
                len(words),
                len(b),
                len(h),
                len(q),
                " and " in text.lower(),
                "not" in words,
                "not" in q,
                query[0] in words,
                query[-1] in h,
                query[-1] in b,
                len(words & q) / len(q),
                len(h & q) / len(q),
                len(b & q) / len(q),
                len(h & q) / len(h),
                len(b & q) / max(1, len(b)),
            ]
        )
    edges = np.asarray(links, dtype=np.float32)
    ix = np.arange(len(documents))
    edges[ix, ix] = 0
    degrees = [edges[:, :, i].sum(1) for i in (2, 1)] + [edges[:, :, i].max(1) for i in (2, 1)]
    return np.column_stack((np.asarray(x, dtype=np.float32), *degrees)), edges


@dataclass
class Inventory:
    pools: set[tuple[str, ...]]
    targets: set[frozenset[str]]
    questions: Counter[str]
    texts: set[str]


def build(records):
    data = []
    pools = set()
    collapsed = 0
    for group, r in enumerate(records):
        by_id = {k: d["text"] for k, d in (r["triples"] | r["rules"]).items()}
        docs = tuple(sorted(set(by_id.values())))
        if docs in pools:
            raise ValueError("Duplicate theory")
        pools.add(docs)
        collapsed += len(by_id) - len(docs)
        for key, q in r["questions"].items():
            ids = support(q)
            if not ids or not 12 <= len(docs) <= CAP:
                continue
            targets = {by_id[i] for i in ids}
            if len(targets) != len(ids):
                raise ValueError("Repeated support text")
            data.append((group, int(key[1:]), q["QDep"], q["question"], docs, targets))
    n = len(data)
    valid = np.zeros((n, CAP), bool)
    gold = np.zeros_like(valid)
    x = np.zeros((n, CAP, len(NAMES)), np.float32)
    edges = np.zeros((n, CAP, CAP, len(EDGE_NAMES)), np.float32)
    for i, (_, _, _, question, docs, targets) in enumerate(data):
        c = len(docs)
        valid[i, :c] = True
        gold[i, :c] = [d in targets for d in docs]
        x[i, :c], edges[i, :c, :c] = features(question, docs)
    group, qnum, depth = np.asarray([r[:3] for r in data], dtype=np.int64).T
    # Row combines zero-based line index and original question number.
    rows = group * 10000 + qnum
    if len(np.unique(rows)) != n:
        raise ValueError("Duplicate row")
    print(
        "theories",
        len(pools),
        "collapsed",
        collapsed,
        "n",
        n,
        "groups",
        len(set(group.tolist())),
        "depth",
        Counter(depth.tolist()),
        "gold",
        Counter(gold.sum(1).tolist()),
        "candidates",
        valid.sum(1).min(),
        valid.sum(1).max(),
    )
    return {
        "x": x,
        "edges": edges,
        "valid": valid,
        "gold": gold,
        "rows": rows,
        "group": group,
        "depth": depth,
        "names": np.asarray(NAMES),
        "edge_names": np.asarray(EDGE_NAMES),
    }, Inventory(
        pools=pools,
        targets={frozenset(r[5]) for r in data},
        questions=Counter(r[3] for r in data),
        texts={text for r in data for text in r[4]},
    )


def main():
    blob = download()
    train, a = build(theories(blob, "train"))
    dev, b = build(theories(blob, "dev"))
    if (a.pools & b.pools) or (a.targets & b.targets):
        raise ValueError("Overlapping train and dev theories or support sets")
    print(
        "Repeated dev prompts",
        sum(n for q, n in b.questions.items() if q in a.questions),
        "shared premise texts",
        len(a.texts & b.texts),
        "of",
        len(b.texts),
    )
    if (len(train["rows"]), len(dev["rows"])) != (2990, 421):
        raise ValueError("Unexpected ProofWriter population")
    for split, data in (("train", train), ("dev", dev)):
        np.savez_compressed(f".cache/chain_proof_{split}.npz", **data)


if __name__ == "__main__":
    main()

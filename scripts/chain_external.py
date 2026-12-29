"""CLUTRR/v1 structured evidence retrieval with reproducible branch distractors.

Use only source graph edges, relation types and query endpoints. No text parsing,
classification labels or proofs. The original task is kinship classification.
"""

import ast
import csv
import hashlib
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import requests

ROOT = Path(".cache/chain_external")
REVISION = "e5b496941e91abb7c319d2618a3ce96752bc4ab7"
SOURCE = f"https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/{REVISION}/gen_train234_test2to10"
DIGESTS = {
    "train": "a6123f6e305cc528f0cd9fe441014fc244cc4b4a1e13a56c381624a7ca26c392",
    "test": "e139a9ebeece6901f0aa076dd6dd86ee9ff4a750473e3d477362b7f81da359cf",
}
CANDIDATES = 20
BUDGET = 10
SEED = 147
EDGE_NAMES = ("next", "previous", "shared_source", "shared_target", "same_relation_incident")
NAMES = (
    "from_start",
    "to_start",
    "from_end",
    "to_end",
    "in_source",
    "out_source",
    "in_target",
    "out_target",
    "neighbor_start",
    "neighbor_end",
    "relation_frequency",
)


def rows(split):
    filename = ROOT / f"{split}.csv"
    if filename.exists():
        content = filename.read_bytes()
    else:
        response = requests.get(f"{SOURCE}/{split}.csv", timeout=90)
        response.raise_for_status()
        content = response.content
    if hashlib.sha256(content).hexdigest() != DIGESTS[split]:
        raise ValueError(f"CLUTRR: unexpected bytes for {split}")
    if not filename.exists():
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_bytes(content)
    with filename.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def simple_path(row):
    """Check that the provided facts form a simple path after anonymization."""
    relations = tuple(ast.literal_eval(row["edge_types"]))
    edges = ast.literal_eval(row["story_edges"])
    query = ast.literal_eval(row["query_edge"])
    if not relations or len(edges) != len(relations):
        raise ValueError("Malformed story")
    if edges != [(i, i + 1) for i in range(len(relations))] or query != (0, len(edges)):
        return None
    return relations


def split_paths(train, test):
    rng = np.random.default_rng(SEED)
    by_length = defaultdict(list)
    for i, row in enumerate(train):
        path = simple_path(row)
        if path:
            by_length[len(path)].append((i, path))
    learn = []
    donors = []
    for length in (2, 3, 4):
        items = by_length[length]
        rng.shuffle(items)
        learn.extend(items[:800])
        donors.extend(path for _, path in items[800:])
    external = [
        (i, path)
        for i, row in enumerate(test)
        if (path := simple_path(row)) and 5 <= len(path) <= BUDGET
    ]
    if {path for _, path in learn} & {path for _, path in external}:
        raise ValueError("Shared anonymized path")
    if {train[i]["id"] for i, _ in learn} & {test[i]["id"] for i, _ in external}:
        raise ValueError("Shared story ID")
    return learn, external, donors


def tree(path, donors, rng):
    """Graft subpaths sampled from reserved training stories on fresh vertices."""
    facts = [(i, i + 1, relation) for i, relation in enumerate(path)]
    while len(facts) < CANDIDATES:
        donor = donors[rng.integers(len(donors))]
        length = rng.integers(1, min(len(donor), CANDIDATES - len(facts)) + 1)
        offset = rng.integers(len(donor) - length + 1)
        # Uniform attachment, including endpoints, previous branches and the interior.
        parent = int(rng.integers(len(facts) + 1))
        nodes = [parent, *range(len(facts) + 1, len(facts) + 1 + length)]
        if rng.integers(2):
            nodes.reverse()
        facts.extend(zip(nodes[:-1], nodes[1:], donor[offset : offset + length], strict=True))
    perm = rng.permutation(CANDIDATES)
    return [facts[j] for j in perm], (0, len(path)), perm < len(path)


def bfs(facts, query):
    """Find an undirected shortest path, then pad with unused candidates by index."""
    adjacent = defaultdict(list)
    for i, (a, b, _) in enumerate(facts):
        adjacent[a].append((b, i))
        adjacent[b].append((a, i))
    start, end = query
    seen = {start}
    pending = deque([(start, [])])
    while pending:
        node, prefix = pending.popleft()
        if node == end:
            return (prefix + [i for i in range(len(facts)) if i not in prefix])[:BUDGET]
        for neighbor, idx in adjacent[node]:
            if neighbor not in seen:
                pending.append((neighbor, [*prefix, idx]))
                seen.add(neighbor)
    raise ValueError("Unreachable endpoint")


def features(facts, query, vocabulary):
    """Local query matches and incidence only. No vertex IDs, paths or answers."""
    a, b, relation = zip(*facts, strict=True)
    u, v = np.array(a), np.array(b)
    r = np.array([vocabulary[label] for label in relation])
    start, end = query
    before, after = (
        np.bincount(u, minlength=len(facts) + 1),
        np.bincount(v, minlength=len(facts) + 1),
    )
    incident = [v[:, None] == u, u[:, None] == v, u[:, None] == u, v[:, None] == v]
    adjacent = np.logical_or.reduce(incident)
    np.fill_diagonal(adjacent, False)
    links = np.stack([*incident, adjacent & (r[:, None] == r)], axis=-1)
    links &= adjacent[..., None]
    local = np.stack(
        [
            u == start,
            v == start,
            u == end,
            v == end,
            after[u],
            before[u],
            after[v],
            before[v],
            adjacent @ ((u == start) | (v == start)),
            adjacent @ ((u == end) | (v == end)),
            np.bincount(r)[r],
        ],
        axis=-1,
    )
    x = np.concatenate((local, np.eye(len(vocabulary))[r]), axis=-1)
    return x.astype(np.float32), links.astype(np.float32)


def build(paths, donors, vocabulary, groups, split):
    rows = np.array([i for i, _ in paths], dtype=np.int64)
    group = np.array([groups[p] for _, p in paths], dtype=np.int64)
    x, edges, gold, predictions = [], [], [], []
    for i, path in paths:
        rng = np.random.default_rng([SEED, split, i])
        facts, query, target = tree(path, donors, rng)
        nodes, links = features(facts, query, vocabulary)
        pred = bfs(facts, query)
        if set(pred[: len(path)]) != set(np.flatnonzero(target)):
            raise ValueError("Invalid generated support path")
        x.append(nodes)
        edges.append(links)
        gold.append(target)
        predictions.append(pred)
    return {
        "x": np.stack(x),
        "edges": np.stack(edges),
        "gold": np.stack(gold),
        "valid": np.ones_like(gold, dtype=bool),
        "rows": rows,
        "group": group,
        "initial": np.array(predictions, dtype=np.int16),
        "names": np.array([*NAMES, *vocabulary]),
        "edge_names": np.array(EDGE_NAMES),
    }


def main():
    learn, dev, donors = split_paths(rows("train"), rows("test"))
    vocabulary = {label: i for i, label in enumerate(sorted({r for _, p in learn for r in p}))}
    groups = {path: i for i, path in enumerate(sorted({p for _, p in learn + dev}))}
    for split, paths in enumerate((learn, dev)):
        data = build(paths, donors, vocabulary, groups, split)
        name = ("train", "dev")[split]
        print(
            name,
            len(paths),
            len(np.unique(data["group"])),
            Counter(data["gold"].sum(1).tolist()),
            data["x"].shape,
        )
        np.savez_compressed(ROOT.parent / f"chain_external_{name}.npz", **data)


if __name__ == "__main__":
    main()

"""MuSiQue-Ans dev clusters for paired resampling after ranking.

Run `python -m scripts.chain_groups` after building the associative dev cache.
Join the 2,217 retained questions transitively by equal normalized question or
an exact (title, paragraph_text) pair marked as evidence for both questions.
Shared distractors and the 200 excluded pilot questions do not connect groups.
The output contains one int64 per dev row in cache order. These IDs depend on
gold evidence and must stay outside the selector and its input features.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scripts.assoc_musique import DEV_OUT, canonical
from scripts.bridge_pilot import sample

OUT = Path(".cache/chain_musique_groups.npy")


def groups(prompts, pools, gold):
    """Link each duplicate to its first occurrence, then take connected components."""
    first = {}
    source, target = [], []
    for i, (q, pool, mask) in enumerate(zip(prompts, pools, gold, strict=True)):
        if len(pool) > len(mask) or mask[len(pool) :].any():
            raise ValueError("Invalid evidence mask")
        keys = [canonical(q), *(doc for j, doc in enumerate(pool) if mask[j])]
        for key in keys:
            partner = first.setdefault(key, i)
            if partner != i:
                source.append(i)
                target.append(partner)
    n = len(prompts)
    graph = coo_matrix((np.ones(len(source)), (source, target)), shape=(n, n))
    _, ids = connected_components(graph, directed=False)
    return ids.astype(np.int64)


def build():
    rows, prompts, pools, gold = sample(confirm=True)
    with np.load(DEV_OUT, allow_pickle=False) as dev:
        np.testing.assert_array_equal(rows, dev["rows"])
        np.testing.assert_array_equal(gold, dev["gold"])
        np.testing.assert_array_equal([len(pool) for pool in pools], dev["valid"].sum(1))
    return groups(prompts, pools, gold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = build()
    sizes = np.bincount(result)
    if (len(result), len(sizes), sizes.max()) != (2217, 505, 77):
        raise ValueError("Unexpected MuSiQue-Ans dev groups")
    if args.verify:
        np.testing.assert_array_equal(np.load(OUT, allow_pickle=False), result, strict=True)
    else:
        np.save(OUT, result, allow_pickle=False)
    print(f"MuSiQue dev: {len(result)} rows, {len(sizes)} groups, largest {sizes.max()}")

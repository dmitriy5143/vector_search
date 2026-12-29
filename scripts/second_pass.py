"""Reallocate 25 of 50 slots to a directed search from the first source."""

import argparse
import json
import math
import re
from collections import defaultdict

import numpy as np
import torch

from scripts import multiq, multiq_rank
from scripts.pool_rank import ARCHS
from src.effdl.train import RUN, device_name
from src.experiment.metrics import paired
from src.experiment.retrieval import stem, tokens, top

FILE = RUN / "second_pass.npz"
REPORT = FILE.with_suffix(".json")
POOLS = ("old", "feedback", "shuffled", "directed")


def mentions(docs, questions, first):
    """Match names in the anchor to early mentions in a different page."""
    by_term = defaultdict(list)
    anchors = []
    for j, d in enumerate(docs):
        for pos, w in enumerate(tokens(d)[:40]):
            by_term[w].append((j, 1 / (1 + pos / 4)))
        values = {}
        for pos, word in enumerate(re.findall(r"[^\W_]+", d)):
            if len(word) >= 3 and word.isalpha() and word[0].isupper():
                values.setdefault(stem(multiq.norm(word)), 1 / math.sqrt(1 + pos / 24))
        anchors.append(values)
    idf = {k: math.log((1 + len(docs)) / (1 + len({j for j, _ in v}))) for k, v in by_term.items()}
    result = np.zeros((len(first), len(docs)), np.float32)
    for i, (q, src) in enumerate(zip(questions, first, strict=True)):
        exclude = set(tokens(q))
        for word, z in anchors[src].items():
            if word in exclude or word not in idf:
                continue
            value = z * idf[word]
            for j, strength in by_term[word]:
                if j != src:
                    result[i, j] = max(result[i, j], value * strength)
    return result


def combine(mix, signal, keep=25):
    """Use the initial ranking to break all ties and re-sort the final pool."""
    base = top(mix, mix.shape[1])
    weights = np.take_along_axis(signal, base, axis=1)
    weights[:, :keep] = np.inf
    chosen = top(weights, 2 * keep)
    return np.take_along_axis(base, np.sort(chosen, axis=1), axis=1).astype(np.int16)


def summary(archive):
    with np.load(multiq.REPLAY) as saved, np.load(multiq_rank.FILE) as node:
        gold, group = saved["gold"], saved["group"]
        near = saved["exclude"]
        lead = saved["top"][0, multiq.METHODS.index("hybrid"), :, 0]
        np.testing.assert_array_equal(lead, archive["first"])
        np.testing.assert_array_equal(node["ids"], archive["old"])
        outputs = {
            name + "_old": np.take_along_axis(node["ids"], top(node[name].mean(0), 5), axis=1)
            for name in ARCHS
        }
    coverage = {}
    details = {}
    for key in POOLS:
        ids = archive[key]
        np.testing.assert_array_equal(ids[:, :25], archive["old"][:, :25])
        if ids.shape != (len(gold), 50) or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
            raise ValueError("Invalid candidate budget")
        hit = (ids[:, :, None] == gold[:, None, :]).any(axis=1)
        coverage[key] = hit.all(1)
        details[key] = {
            "text": int(hit[:, 0].sum()),
            "support_text": int(hit[:, 1].sum()),
            "both": int(hit.all(1).sum()),
        }
    old_miss = ~coverage["old"]
    weights = archive["links"].copy()
    if weights.shape != archive["directed"].shape or not np.isfinite(weights).all():
        raise ValueError("Invalid edge weights")
    weights[archive["directed"] == lead[:, None]] = np.inf
    outputs["anchor_and_links"] = np.take_along_axis(archive["directed"], top(weights, 5), axis=1)
    seeds = {}
    for stage in ("pool", "edge"):
        for name in ARCHS:
            key = name + "_" + stage
            z = archive[key]
            if z.shape != (3, len(gold), 50) or not np.isfinite(z).all():
                raise ValueError("Invalid logits")
            seeds[key] = []
            for single in z:
                selected = np.take_along_axis(archive["directed"], top(single, 5), axis=1)
                seeds[key].append(
                    int((selected[:, :, None] == gold[:, None, :]).any(1).all(1).sum())
                )
            outputs[key] = np.take_along_axis(archive["directed"], top(z.mean(0), 5), axis=1)
    hits = {
        k: (ids[:, :, None] == gold[:, None, :]).any(axis=1).all(1) for k, ids in outputs.items()
    }
    pairs = [(name + "_pool", name + "_old") for name in ARCHS]
    pairs += [(name + "_edge", name + "_" + s) for name in ARCHS for s in ("old", "pool")]
    pairs += [("gated_deltanet_edge", a + "_edge") for a in ("mlp", "full_attn")]
    pairs.append(("gated_deltanet_edge", "anchor_and_links"))
    diagnostic = {}
    for label, mask in [("near", near), ("other", ~near)]:
        diagnostic[label] = {
            "n": int(mask.sum()),
            "both_at_50": {k: int(v[mask].sum()) for k, v in coverage.items()},
            "both_at_5": {k: int(v[mask].sum()) for k, v in hits.items()},
        }
    return {
        "n": len(group),
        "diagnostic": diagnostic,
        "seeds": seeds,
        "coverage": details,
        "first_correct_on_old_misses": int((old_miss & (lead[:, None] == gold).any(1)).sum()),
        "pool_delta": {
            k: paired(coverage["directed"], v, group)
            for k, v in coverage.items()
            if k != "directed"
        },
        "both_at_5": {k: int(v.sum()) for k, v in hits.items()},
        "paired_5": {a + " - " + b: paired(hits[a], hits[b], group) for a, b in pairs},
    }


def run(device):
    docs, questions, gold = multiq.corpus(multiq.load())
    dense, _ = multiq.dense_scores(docs, questions, device)
    mix, lengths, values = multiq_rank.signals(docs, questions, dense)
    base = values[0]
    lead = top(base, 1)[:, 0]
    signal = mentions(docs, questions, lead)
    shuffled = mentions(docs, questions, np.random.default_rng(multiq.SEED).permutation(lead))
    ids = combine(mix, signal)
    result = {
        "first": lead,
        "old": top(mix, 50).astype(np.int16),
        "directed": ids,
        "links": np.take_along_axis(signal, ids, axis=1),
        "shuffled": combine(mix, shuffled),
        "feedback": combine(mix, values[5]),
    }
    with np.load(multiq_rank.FILE) as original:
        np.testing.assert_array_equal(result["old"], original["ids"])
        fold = original["fold"]
    y = multiq_rank.targets(ids, gold)
    for stage, parts in [("pool", values), ("edge", [*values, signal])]:
        z = multiq_rank.predict(
            multiq_rank.gather(ids, lengths, parts), y, fold, device, controls=False
        )
        result.update({k + "_" + stage: v for k, v in z.items()})
    report = summary(result)
    np.savez_compressed(FILE, **result)
    REPORT.write_text(
        json.dumps({"device": device, "results": report}, indent=2, allow_nan=False) + "\n"
    )
    print(report["coverage"], report["both_at_5"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.verify:
        with np.load(FILE) as archive:
            np.testing.assert_equal(summary(archive), json.loads(REPORT.read_text())["results"])
        print("Verified the directed second pass.")
    else:
        run(args.device)

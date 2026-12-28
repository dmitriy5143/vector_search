"""Sensitivity of RusBEIR to equal-scoring duplicate passages. No ranking changes."""

import argparse

import numpy as np

from . import rusbeir
from .benchmark import Copies
from .evaluate import OUT, write
from .metrics import per_question


def discount(rank):
    return float(rank <= 10) / np.log2(1 + rank)


def audit(copies, representatives, gold):
    # Evaluate a fixed text ranking under four pre-specified ID comparators.
    selected = copies.inverse[representatives]
    assert np.all(np.diff(np.sort(selected, axis=1), axis=1) > 0)
    locations = []
    means = []
    for row, target in zip(selected, gold, strict=True):
        count = 0
        for group in row:
            ids = copies.groups[group]
            if target in ids:
                offsets = [
                    sorted(ids, key=key, reverse=reverse).index(target) + 1
                    for key in (str, int)
                    for reverse in (True, False)
                ]
                locations.append(np.array(offsets) + count)
                means.append(float(np.mean([discount(count + j + 1) for j in range(len(ids))])))
                break
            count += len(ids)
        else:
            locations.append(np.full(4, 11))
            means.append(0.0)
    ranks = np.array(locations)
    values = np.where(ranks <= 10, 1 / np.log2(1 + ranks), 0).mean(axis=0)
    result = {
        name: float(v)
        for name, v in zip(("str_desc", "str_asc", "int_desc", "int_asc"), values, strict=True)
    }
    result["expected_uniform"] = float(np.mean(means))
    result["deduplicated"] = float(per_question(selected, copies.inverse[gold])["ndcg10"].mean())
    return result


def summarize(include_harrier=True):
    docs, _, gold = rusbeir.load()
    copies = Copies(docs)
    gold = np.asarray(gold)
    archive = np.load(OUT / "rusbeir_top10.npz")
    np.testing.assert_array_equal(archive["gold"], gold)
    systems = {
        key: archive[key + "_text"] for key in ("stem", "e5", "blend", "expanded", "joint_expanded")
    }
    if include_harrier:
        systems["harrier"] = np.load(OUT / "harrier.npz")["rus_text"]
    out = {}
    for key, ids in systems.items():
        out[key] = audit(copies, ids, gold)
        ordered = archive[key] if key != "harrier" else np.load(OUT / "harrier.npz")["rus"]
        np.testing.assert_allclose(
            out[key]["str_desc"], per_question(ordered, gold)["ndcg10"].mean(), rtol=0, atol=1e-10
        )
    out["oracle"] = audit(copies, gold[:, None], gold)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-harrier", action="store_true")
    result = summarize(not parser.parse_args().skip_harrier)
    write("ties.json", result)
    print(result)

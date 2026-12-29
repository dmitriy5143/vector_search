"""Audit already frozen MultiQ predictions for possible alternative citations."""

import argparse
import json
import re
from collections import defaultdict

import numpy as np

from scripts import multiq, second_pass
from scripts.assoc_scores import ARCHS, OUT, check_origin, counts

FILE = OUT / "alternatives.npz"
REPORT = FILE.with_suffix(".json")
METHODS = ("initial", *ARCHS)
BREAK = re.compile(r"[,\(\[\n—–]|\s-\s")


def words(value):
    return tuple(re.findall(r"[^\W_]+", multiq.norm(value)))


def header(value):
    """Use a conservative article prefix. Keep hyphens inside proper names."""
    prefix = words(BREAK.split(value.strip(), maxsplit=1)[0])
    return prefix if 1 <= len(prefix) <= 8 else ()


def includes(tokens, answer):
    """Exact contiguous token span, without stemming or partial word matches."""
    n = len(answer)
    return bool(n) and any(
        t == answer[0] and tokens[i : i + n] == answer for i, t in enumerate(tokens)
    )


def inspect(docs, answers, gold, selected):
    """Test candidate identity, title, answer and near duplication independently."""
    titles = [header(d) for d in docs]
    tokenized = [words(d) for d in docs]
    near = defaultdict(set)
    for i, j in multiq.near_duplicates(docs):
        near[i].add(j)
        near[j].add(i)
    checks = {
        key: np.zeros(selected.shape, dtype=bool)
        for key in ("same_title", "answer_hit", "near_text", "near_support")
    }
    reference_hit = np.zeros(len(gold), bool)
    for r, ((text, support), answer) in enumerate(zip(gold, answers, strict=True)):
        needle = words(answer)
        reference_hit[r] = includes(tokenized[text], needle)
        for j in np.unique(selected[:, r]):
            where = selected[:, r] == j
            checks["near_text"][:, r][where] = j in near[text]
            checks["near_support"][:, r][where] = j in near[support]
            if j in (text, support):
                continue
            checks["same_title"][:, r][where] = bool(titles[text]) and titles[j] == titles[text]
            checks["answer_hit"][:, r][where] = includes(tokenized[j], needle)
    return {"reference_hit": reference_hit, **checks}


def frozen(folder=OUT):
    with np.load(folder / "multiq.npz", allow_pickle=False) as archive:
        data = dict(archive)
    check_origin(data, "multiq")
    with np.load(second_pass.FILE) as src, np.load(multiq.REPLAY) as base:
        ids = src["directed"]
        gold = base["gold"]
        near_slice = base["exclude"]
    chosen = []
    for m in METHODS:
        idx = data[m] if m == "initial" else data[m][-1]
        counts(idx, data["valid"], data["gold"])
        chosen.append(np.take_along_axis(ids, idx, axis=1))
    return {
        "selected": np.stack(chosen),
        "gold": gold,
        "possible": data["gold"].sum(1) == 2,
        "near_slice": near_slice,
        "rows": data["rows"],
        "group": data["group"],
    }


def build(folder=OUT):
    base = frozen(folder)
    rows = multiq.load()
    docs, _, gold = multiq.corpus(rows)
    np.testing.assert_array_equal(gold, base["gold"])
    # These answer labels are consulted only here, after loading saved predictions.
    checks = inspect(docs, [r["outputs"] for r in rows], gold, base["selected"])
    return {**base, **checks}


def flags(data):
    ids, gold = data["selected"], data["gold"]
    text = (ids == gold[None, :, 0, None]).any(-1)
    support = (ids == gold[None, :, 1, None]).any(-1)
    eligible = support & ~text
    same = data["same_title"] & eligible[..., None]
    matched = same & data["answer_hit"]
    if (matched & (ids[..., None] == gold[None, :, None, :]).any(-1)).any():
        raise ValueError("An original support was treated as an alternative")
    near = (~text & data["near_text"].any(-1)) | (~support & data["near_support"].any(-1))
    return {
        "strict": text & support,
        "exact_support_missing_text": eligible,
        "same_title": same.any(-1),
        "alternative": matched.any(-1),
        "alternative_with_answer_in_gold": matched.any(-1) & data["reference_hit"][None],
        "alternative_itself_near": (matched & data["near_text"]).any(-1),
        "near_selected": near,
        "alternative_and_near_selected": matched.any(-1) & near,
        "alternative_no_near_selected": matched.any(-1) & ~near,
        "alternative_in_near_slice": matched.any(-1) & data["near_slice"][None],
    }


def summarize(data):
    fields = flags(data)
    old = fields["strict"][0]
    possible = data["possible"]
    fixable = ~old & possible
    np.testing.assert_equal([old.sum(), fixable.sum(), (~possible).sum()], [714, 251, 91])
    with np.load(OUT / "diagnostics.npz") as diagnostic:
        np.testing.assert_array_equal(
            fields["near_selected"][0] & possible, diagnostic["near_selected"]
        )
    result = {}
    for i, m in enumerate(METHODS):
        success = fields["strict"][i]
        masks = {
            "initial_251": fixable,
            "still_missed": fixable & ~success,
            "new_losses": old & ~success,
            "missed_in_pool": possible & ~success,
            "outside_pool": ~possible,
            "all_misses": ~success,
        }
        result[m] = {}
        for key, mask in masks.items():
            subset = fields["alternative"][i] & mask
            _, freq = np.unique(data["group"][subset], return_counts=True)
            result[m][key] = {
                "n": int(mask.sum()),
                **{f: int((field[i] & mask).sum()) for f, field in fields.items()},
                "alternative_groups": len(freq),
                "largest_group": int(freq.max(initial=0)),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--build", action="store_true", help="Recompute flags using cached MERA texts"
    )
    mode.add_argument(
        "--with-texts", action="store_true", help="Check every flag against the source"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Check frozen predictions and flags offline"
    )
    parser.add_argument(
        "--variant", choices=("primary", "online", "semantic", "no_links"), default="primary"
    )
    args = parser.parse_args()
    folder = OUT if args.variant == "primary" else OUT / args.variant
    scores = folder / REPORT.name
    arrays = folder / FILE.name
    if args.build:
        data = build(folder)
        report = summarize(data)
        np.savez_compressed(arrays, **data)
        scores.write_text(json.dumps(report, indent=2) + "\n")
    else:
        with np.load(arrays, allow_pickle=False) as archive:
            data = dict(archive)
        compare = build(folder) if args.with_texts else frozen(folder)
        for key, val in compare.items():
            np.testing.assert_array_equal(data[key], val, strict=True)
        report = summarize(data)
        np.testing.assert_equal(report, json.loads(scores.read_text()))
    print("model initial_251 new_losses missed_in_pool outside_pool all_misses")
    for model, entries in report.items():
        print(
            model,
            *[f"{v['alternative']}/{v['n']}" for k, v in entries.items() if k != "still_missed"],
        )


if __name__ == "__main__":
    main()

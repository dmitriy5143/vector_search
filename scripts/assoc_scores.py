"""Reproduce the two held-out comparisons and the exact 251-error ledger offline."""

import argparse
import csv
import io
import json

import numpy as np

from scripts import bridge_pilot, multiq, multiq_rank, second_pass
from scripts.assoc_fit import ARCHS, OUT, SEEDS, STEPS, TASKS
from scripts.pool_bge import correct_pvalues, sign_test
from src.experiment.metrics import paired
from src.experiment.retrieval import top

SLICES = OUT / "diagnostics.npz"
REPORT = OUT / "scores.json"
LEDGER = OUT / "multiq_audit.csv"
CONTROLS = tuple(f"{k}_{m}" for k in ("attention", "gdn", "gdn2") for m in ("zero", "last"))


def diagnostic_masks():
    with np.load(".cache/assoc_multiq.npz") as a:
        selected = np.zeros_like(a["gold"])
        np.put_along_axis(selected, a["initial"], True, axis=1)
        near = a["edges"][..., a["edge_names"].tolist().index("near_duplicate")] > 0
        clash = (a["gold"] & ~selected & (near & selected[:, None, :]).any(2)).any(1)
    with np.load(".cache/assoc_musique_dev.npz") as b:
        fresh = b["fresh_support"]
    return {"near_selected": clash, "fresh_support": fresh}


def check_origin(data, task):
    """Align the pre-existing reference independently of the training cache."""
    if task == "multiq":
        with np.load(multiq.REPLAY) as base, np.load(second_pass.FILE) as prev:
            gold = (prev["directed"][:, :, None] == base["gold"][:, None, :]).any(2)
            np.testing.assert_array_equal(data["gold"], gold)
            np.testing.assert_array_equal(data["group"], base["group"])
            np.testing.assert_array_equal(data["fold"], multiq_rank.split(base["group"]))
            np.testing.assert_array_equal(data["rows"], np.arange(len(gold)))
            np.testing.assert_array_equal(
                data["initial"], top(prev["gated_deltanet_edge"].mean(0), 5)
            )
            np.testing.assert_array_equal(data["valid"], np.ones_like(gold))
    else:
        with np.load("results/bridge_pilot_confirmation.npz") as ref:
            np.testing.assert_array_equal(data["rows"], ref["rows"])
            np.testing.assert_array_equal(data["group"], ref["rows"])
            np.testing.assert_array_equal(data["gold"], ref["gold"])
            np.testing.assert_array_equal(data["valid"], np.isfinite(ref["dense"]))
            mix = bridge_pilot.rank(*(ref[k] for k in ("bm25", "dense", "edges", "similarity")))[
                "mix"
            ]
            np.testing.assert_array_equal(data["initial"], mix)


def counts(idx, valid, gold):
    if (
        idx.shape != (len(valid), STEPS)
        or idx.dtype.kind not in "iu"
        or (idx < 0).any()
        or (idx >= valid.shape[1]).any()
    ):
        raise ValueError("Invalid decision matrix")
    if (np.diff(np.sort(idx, axis=1), axis=1) == 0).any() or not np.take_along_axis(
        valid, idx, 1
    ).all():
        raise ValueError("Repeated or padded document")
    return np.take_along_axis(gold, idx, 1).cumsum(1)


def comparison(a, b, groups):
    delta = paired(a, b, groups)
    delta["p"] = sign_test(a.astype(int) - b.astype(int), groups)
    return delta


def outcomes(data, task, diag):
    check_origin(data, task)
    gold, valid, groups = data["gold"], data["valid"], data["group"]
    need = np.full(len(gold), 2) if task == "multiq" else gold.sum(1)
    possible = gold.sum(1) == need
    methods = {
        "initial": data["initial"],
        **{a: data[a][-1] for a in ARCHS},
        **{a: data[a] for a in CONTROLS},
    }
    hits = {k: counts(z, valid, gold) for k, z in methods.items()}
    success = {k: v[:, -1] == need for k, v in hits.items()}
    old = success["initial"]
    fixable = possible & ~old
    if task == "multiq":
        np.testing.assert_equal([old.sum(), fixable.sum(), (~possible).sum()], [714, 251, 91])
        ids, freq = np.unique(groups[fixable], return_counts=True)
        largest = ids[freq.argmax()]
        with np.load(multiq.REPLAY) as source:
            near = source["exclude"]
        slices = {
            "without_largest": groups != largest,
            "largest": groups == largest,
            "near": near,
            "other": ~near,
            "substitute_251": fixable & diag["near_selected"],
            "different_251": fixable & ~diag["near_selected"],
        }
    else:
        np.testing.assert_equal(old.sum(), 833)
        slices = {"two": need == 2, "three_plus": need > 2, "fresh": diag["fresh_support"]}
    scores = {}
    for k, v in hits.items():
        succ = success[k]
        entry = {
            "all5": int(succ.sum()),
            "all5_rate": float(succ.mean()),
            "recall5": float((v[:, -1] / need).mean()),
            "all2_two_supports": int(((v[:, 1] == need) & (need == 2)).sum()),
            "recovered": int((succ & fixable).sum()),
            "lost": int((~succ & old).sum()),
            "remaining_in_pool": int((possible & ~succ).sum()),
        }
        if k in ARCHS:
            if len(data[k]) != len(SEEDS) + 1:
                raise ValueError("Missing seed")
            entry["individual"] = [
                int((counts(z, valid, gold)[:, -1] == need).sum()) for z in data[k][:-1]
            ]
        if (succ & ~possible).any():
            raise ValueError("Success without a full set of sources")
        scores[k] = entry
    comparisons = [(k, "initial") for k in ARCHS]
    comparisons += [("gdn2", k) for k in ARCHS if k != "gdn2"]
    comparisons += [
        (k, k + "_" + m) for k in ("gdn", "gdn2", "attention") for m in ("zero", "last")
    ]
    diffs = {a + " - " + b: comparison(success[a], success[b], groups) for a, b in comparisons}
    sub = {}
    for k, mask in slices.items():
        sub[k] = {
            "n": int(mask.sum()),
            "groups": len(np.unique(groups[mask])),
            "all5": {name: int(v[mask].sum()) for name, v in success.items()},
            "gdn2_minus_gdn": paired(success["gdn2"][mask], success["gdn"][mask], groups[mask]),
        }
    return {
        "n": len(need),
        "groups": len(np.unique(groups)),
        "fixable": int(fixable.sum()),
        "outside": int((~possible).sum()),
        "scores": scores,
        "slices": sub,
        "paired": diffs,
    }, success


def ledger(data, success, near):
    f = io.StringIO()
    header = ["row_0", "group", "fold", "initial_status", "near_substitute", "gold_documents"]
    models = ("initial", *ARCHS)
    w = csv.writer(f, lineterminator="\n")
    w.writerow([*header, *models, *[k + "_selected" for k in models]])
    with np.load(second_pass.FILE) as origin:
        ids = origin["directed"]
    for i, correct in enumerate(success["initial"]):
        label = "correct" if correct else "fixable" if data["gold"][i].sum() == 2 else "missing"
        order = [data["initial"][i], *[data[k][-1, i] for k in ARCHS]]
        w.writerow(
            [
                i,
                data["group"][i],
                data["fold"][i],
                label,
                int(near[i]),
                " ".join(map(str, ids[i, data["gold"][i]])),
                *[int(success[k][i]) for k in models],
                *[" ".join(map(str, ids[i, idx])) for idx in order],
            ]
        )
    return f.getvalue()


def evaluate(diag):
    report = {}
    for task in TASKS:
        with np.load(OUT / f"{task}.npz") as f:
            data = dict(f)
        report[task], success = outcomes(data, task, diag)
        if task == "multiq":
            table = ledger(data, success, diag["near_selected"])
    # The only two pre-specified primary tests. Other intervals/tests are descriptive.
    correct_pvalues([v["paired"]["gdn2 - gdn"] for v in report.values()])
    return report, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--with-cache", action="store_true")
    args = parser.parse_args()
    if args.verify:
        diag = dict(np.load(SLICES))
        if args.with_cache:
            np.testing.assert_equal(diag, diagnostic_masks())
    else:
        diag = diagnostic_masks()
    report, table = evaluate(diag)
    if args.verify:
        np.testing.assert_equal(report, json.loads(REPORT.read_text()))
        np.testing.assert_equal(table, LEDGER.read_text())
    else:
        np.savez_compressed(SLICES, **diag)
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        LEDGER.write_text(table)
    for task, block in report.items():
        print(task, block["n"])
        for k, r in block["scores"].items():
            print(k, r["all5"], r["recovered"], r["lost"], r.get("individual", ""))
        print(block["paired"]["gdn2 - gdn"])


if __name__ == "__main__":
    main()

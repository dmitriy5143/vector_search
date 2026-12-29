"""Exploratory own-history and semantic-link runs. Verify independently of raw data."""

import argparse
import json

import numpy as np

from scripts.assoc_scores import ARCHS, OUT, SLICES, comparison, ledger, outcomes


def evaluate(variant, task):
    with np.load(OUT / variant / f"{task}.npz") as f:
        data = dict(f)
    diag = dict(np.load(SLICES))
    report, success = outcomes(data, task, diag)
    other = OUT if variant == "online" else OUT / "online"
    with np.load(other / f"{task}.npz") as prev:
        for name in ("rows", "valid", "gold", "initial", "fold", "group"):
            np.testing.assert_array_equal(prev[name], data[name])
        if variant == "no_links":
            np.testing.assert_array_equal(prev["independent"], data["independent"])
        needed = 2 if task == "multiq" else data["gold"].sum(1)
        prior = {
            k: np.take_along_axis(data["gold"], prev[k][-1], 1).sum(1) == needed for k in ARCHS
        }
    report["change_from_previous"] = {
        k: comparison(success[k], prior[k], data["group"]) for k in ARCHS
    }
    report["controls"] = {}
    for k in ("gdn", "gdn2", "attention"):
        main = data[k][-1]
        for mode in ("zero", "last"):
            z = data[k + "_" + mode]
            report["controls"][k + "_" + mode] = {
                "different_sets": int((np.sort(main, 1) != np.sort(z, 1)).any(1).sum()),
                "different_orders": int((main != z).any(1).sum()),
            }
    return report, ledger(data, success, diag["near_selected"]) if task == "multiq" else None


def write_or_check(path, text, verify):
    if verify:
        if path.read_text() != text:
            raise ValueError(f"{path} differs from recomputed results")
    else:
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--variant",
        choices=("online", "semantic", "no_links"),
        nargs="+",
        default=("online", "semantic", "no_links"),
    )
    args = parser.parse_args()
    for variant in args.variant:
        output = {}
        for task in ("multiq", "musique") if variant != "semantic" else ("multiq",):
            block, table = evaluate(variant, task)
            output[task] = block
            if table is not None:
                write_or_check(OUT / variant / "multiq_audit.csv", table, args.verify)
            print(
                variant,
                task,
                {k: (z["all5"], z["recovered"], z["lost"]) for k, z in block["scores"].items()},
            )
        write_or_check(
            OUT / variant / "scores.json",
            json.dumps(output, indent=2, allow_nan=False) + "\n",
            args.verify,
        )

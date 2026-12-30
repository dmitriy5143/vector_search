"""Descriptive gate interventions on already seen streams. No retraining."""

import argparse
import json

import numpy as np
import torch

from .run import (
    LENGTHS,
    MODES,
    ROOT,
    SEEDS,
    delta_step,
    evaluation_batch,
    initial,
    load_model,
    read,
    save_json,
)


def average(x):
    return x.mean(dim=-1, keepdim=True)


def variants(a, e, w):
    """Tie scalars without treating a key channel as a value channel."""
    return {
        "original": (a, e, w),
        "mean_erase": (a, average(e), w),
        "mean_write": (a, e, average(w)),
        "separate_scalars": (average(a), average(e), average(w)),
        "tie_at_erase": (average(a), average(e), average(e)),
        "tie_at_write": (average(a), average(w), average(w)),
    }


@torch.inference_mode()
def diagnose():
    estimates = []
    saved = {}
    with np.load(ROOT / "predictions.npz", allow_pickle=False) as archive:
        for length in LENGTHS:
            for mode in MODES:
                prefix = f"{mode}_{length}"
                data = evaluation_batch(length, mode)
                keys, values = data.pairs.unbind(2)
                rows = []
                predictions = {}
                for j, seed in enumerate(SEEDS):
                    model = load_model(ROOT, "gdn2", seed)
                    a, e, w = model(keys, values)
                    rows.append(
                        {
                            "seed": seed,
                            "mean_decay_multiplier": float(a.mean()),
                            "mean_erase": float(e.mean()),
                            "mean_write": float(w.mean()),
                            "mean_erase_along_key": float((keys.square() * e).sum(-1).mean()),
                            "mean_write_along_value": float((values * w).sum(-1).mean()),
                        }
                    )
                    for method, gates in variants(a, e, w).items():
                        state = initial(data.pairs, "gdn2")
                        for inputs in zip(
                            *(t.unbind(1) for t in (keys, values, *gates)), strict=True
                        ):
                            state = delta_step(state, *inputs)
                        pred = (
                            read(state, data.queries, "gdn2", length)
                            .argmax(-1)
                            .numpy()
                            .astype(np.uint8)
                        )
                        if method == "original":
                            # Vectorizing gate projections may change the rounding of one score.
                            rows[-1]["changed_from_streaming"] = int(
                                (pred != archive[prefix + "_gdn2"][j]).sum()
                            )
                        predictions.setdefault(method, []).append(pred)
                row = {"length": length, "mode": mode, "gates": rows}
                for method, guesses in predictions.items():
                    pred = np.stack(guesses)
                    row[method] = float((pred == data.labels.numpy()).mean())
                    saved[prefix + "_" + method] = pred
                estimates.append(row)
    return estimates, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    summary, guesses = diagnose()
    path = ROOT / "diagnostics.json"
    preds = ROOT / "diagnostics.npz"
    if args.verify:
        with np.load(preds, allow_pickle=False) as archived:
            if set(archived) != set(guesses):
                raise ValueError("Missing or unexpected diagnostic rows")
            for key, arr in guesses.items():
                np.testing.assert_array_equal(archived[key], arr, err_msg=key)
        if summary != json.loads(path.read_text()):
            raise ValueError("Diagnostic results changed.")
        print("All diagnostic rows match.")
    else:
        save_json(path, summary)
        np.savez_compressed(preds, **guesses)


if __name__ == "__main__":
    main()

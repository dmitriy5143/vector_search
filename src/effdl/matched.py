"""Capacity control at fixed width, head layout, initialization family and training budget."""

import json

import numpy as np
import torch

from src.experiment.metrics import paired

from .evaluate import intervals, metrics
from .features import examples
from .train import RUN, SEEDS, device_name, inputs, load, run, score


def summarize(controls):
    old = np.load(RUN / "validation_128.npz")
    val = controls["metrics"]
    gdn = old["gated_deltanet_metrics"]
    diffs = [paired(a[:, 1], b[:, 1], old["doc"]) for a, b in zip(gdn, val, strict=True)]
    return {
        "gdn_minus_matched": diffs,
        "individual": val[:-1].mean(axis=1).tolist(),
        "em": float(val[-1, :, 0].mean()),
        "f1": float(val[-1, :, 1].mean()),
    }


def main():
    device = device_name()
    torch.set_num_threads(3)
    x, info = inputs("train")
    for seed in SEEDS:
        run("matched", seed, x, info, device)
    x, info = inputs("validation")
    rows, docs, _ = examples("validation")
    predictions = []
    total = 0
    for seed in SEEDS:
        logits = score(load("matched", seed), x, info, device)
        predictions.append(intervals(logits, info))
        total += logits
    predictions.append(intervals(total / len(SEEDS), info))
    scores = np.stack([metrics(docs, rows, p) for p in predictions])
    np.savez_compressed(RUN / "matched.npz", spans=np.stack(predictions), metrics=scores)
    report = summarize({"metrics": scores})
    (RUN / "matched.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()

"""Portable replay of archived FP32 decisions, without changing GPU sources or scores."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from . import run

# An absolute bound on the gap between the chosen and the best local probability.
# The same key can be paired with multiple values carrying virtually equal mass.
TIE_ATOL = 2e-6


def verify_choices(scores, expected, actual):
    """Check all ranks; disagreement is permitted only at the top of a numeric tie."""
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite class scores")
    np.testing.assert_array_equal(scores.argmax(-1).numpy(), actual)
    ref = torch.as_tensor(expected, dtype=torch.long)
    if ref.shape != scores.shape[:-1] or ref.min() < 0 or ref.max() >= scores.shape[-1]:
        raise ValueError("Invalid archived class ID")
    gap = scores.amax(-1) - scores.gather(-1, ref.unsqueeze(-1)).squeeze(-1)
    if gap.max().item() > TIE_ATOL:
        raise ValueError(f"Different non-tied class, gap {gap.max().item():.9g}")
    return int(np.count_nonzero(expected != actual)), float(gap.max())


def archived_attention(row, pred, labels, age, changed, bins):
    """Reconstruct only the changed baseline row from the original decisions."""
    hit = pred == labels
    by_age = []
    for lo, hi in itertools.pairwise(bins):
        mask = (age >= lo) & (age < hi)
        by_age.append(float(hit[:, mask].mean()) if mask.any() else None)
    row["attention"] = {
        "accuracy": float(hit.mean()),
        "seed_scores": hit.mean((1, 2)).tolist(),
        "by_age": by_age,
        "changed": float(hit[:, changed].mean()) if changed.any() else None,
    }
    row["passes_1pp"] = (
        row["gdn2"]["accuracy"]
        >= max(row["attention"]["accuracy"], row["fresh"]["accuracy"]) - 0.01
    )


@torch.inference_mode()
def quality():
    metrics, raw = run.accuracy(run.ROOT)
    rows = {f"{r['mode']}_{r['length']}": r for r in metrics["rows"]}
    with np.load(run.ROOT / "predictions.npz", allow_pickle=False) as archive:
        if set(archive) != set(raw):
            raise ValueError("Incomplete archive")
        for key, pred in raw.items():
            ref = archive[key]
            if (
                key.startswith("overwrite_")
                and key.endswith("_attention")
                and not np.array_equal(ref, pred)
            ):
                prefix = key.removesuffix("_attention")
                row = rows[prefix]
                d = run.evaluation_batch(row["length"], row["mode"])
                state = run.write(d.pairs, "attention", None, run.initial(d.pairs, "attention"))
                scores = run.read(state, d.queries, "attention", row["length"])
                n, gap = verify_choices(scores.unsqueeze(0), ref, pred)
                print(
                    f"{key}: {n} near ties, max gap {gap:.9g}, local accuracy {row['attention']['accuracy']:.8f}"
                )
                archived_attention(
                    row,
                    ref,
                    d.labels.numpy(),
                    d.age.numpy(),
                    d.changed.numpy(),
                    metrics["age_bins_half_open"],
                )
                print(f"{key}: archived accuracy {row['attention']['accuracy']:.8f}")
            else:
                np.testing.assert_array_equal(pred, ref, err_msg=key)
    if metrics != json.loads((run.ROOT / "quality.json").read_text()):
        raise ValueError("Archived quality mismatch")


def timing(device):
    raw = json.loads((run.ROOT / f"{device}.json").read_text())
    if raw["device"] != device:
        raise ValueError("Device mismatch")
    for key, p in (
        ("algorithm", Path(run.__file__)),
        ("weights", run.ROOT / "weights.npz"),
        ("delta", Path(run.delta_step.__code__.co_filename)),
    ):
        if raw[key + "_sha256"] != run.digest(p):
            raise ValueError(f"Changed {key}")
    if run.summarize(raw) != json.loads((run.ROOT / f"{device}_summary.json").read_text()):
        raise ValueError("Timing summary mismatch")


def check_means(observed, archived, field=""):
    """FP32 gate averages may vary by reduction order. Counts and accuracy remain exact."""
    if (
        isinstance(observed, dict)
        and isinstance(archived, dict)
        and observed.keys() == archived.keys()
    ):
        for k, v in observed.items():
            check_means(v, archived[k], k)
    elif isinstance(observed, list) and isinstance(archived, list):
        for x, y in zip(observed, archived, strict=True):
            check_means(x, y, field)
    elif field.startswith("mean_") and isinstance(observed, float) and isinstance(archived, float):
        if not abs(observed - archived) <= TIE_ATOL:
            raise ValueError(f"Changed {field}: {observed} vs {archived}")
    elif observed != archived:
        raise ValueError(f"Changed {field}: {observed} vs {archived}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device == "cpu":
        quality()
    timing(args.device)
    print("Quality decisions and/or timing archive checked", args.device)

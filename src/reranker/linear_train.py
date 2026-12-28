"""Reproduce the listwise reranking ablation on precomputed first-stage lists."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from src.experiment.data import canonical

from .linear import MODES, SEEDS, Features, ListRanker

EPOCHS = 12
BATCH = 128
LR = 0.003


def check_split(train, validation):
    """Check that the positive training documents and queries do not repeat."""

    def values(data, field):
        texts = data[field]
        if field == "docs":
            texts = texts[np.unique(data["gold"])]
        return {canonical(t) for t in texts}

    for field in ("questions", "docs"):
        overlap = values(train, field) & values(validation, field)
        if overlap:
            raise ValueError(f"{len(overlap)} duplicate {field} across splits")


def targets(ids, gold):
    if ids.ndim != 2 or gold.shape != (len(ids),):
        raise ValueError("Expected candidate IDs [n, k] and gold document IDs [n]")
    if (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate documents in a first-stage list")
    hits = ids == gold[:, None]
    return hits.any(axis=1), torch.from_numpy(hits.argmax(axis=1))


def prepare(data, training=False):
    """For training only, drop lists with no positive. Never inject a gold passage."""
    start = perf_counter()
    ids, gold = data["ids"], data["gold"]
    found, labels = targets(ids, gold)
    keep = found if training else np.ones(len(ids), dtype=bool)
    if not keep.any():
        raise ValueError("No lists available for this split")
    features = Features(data["docs"])
    x = features(data["questions"][keep], ids[keep], data["bm25"][keep], data["dense"][keep])
    stats = {
        "n_queries": len(ids),
        "n_found": int(found.sum()),
        "feature_seconds": perf_counter() - start,
    }
    return x, labels[keep], stats


def fit(mode, seed, x, y):
    """Fixed schedule, no development or evaluation data used for selection."""
    torch.manual_seed(seed)
    model = ListRanker(mode)
    model.center.copy_(x.mean((0, 1)))
    model.scale.copy_(x.std((0, 1), correction=0).clamp(min=1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sampler = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(EPOCHS):
        total = 0.0
        for batch in torch.randperm(len(x), generator=sampler).split(BATCH):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(x))
    return model.eval(), losses


def metrics(ids, gold):
    hits = ids == gold[:, None]
    return {
        "hit1": float(hits[:, 0].mean()),
        "hit5": float(hits[:, :5].any(axis=1).mean()),
        "mrr": float((hits / np.arange(1, ids.shape[1] + 1)).sum(axis=1).mean()),
    }


def rank(ids, scores):
    return np.take_along_axis(ids, np.argsort(-scores, axis=1, kind="stable"), axis=1)


@torch.inference_mode()
def benchmark(model, x):
    """Median CPU forward time for one model, one query, precomputed features."""
    measurements = {}
    for k in (10, 100, 1000):
        batch = x[:1, torch.arange(k) % x.size(1)]
        for _ in range(10):
            model(batch)
        elapsed = []
        for _ in range(100):
            start = perf_counter()
            model(batch)
            elapsed.append((perf_counter() - start) * 1e3)
        measurements[str(k)] = float(np.median(elapsed))
    return measurements


def paired_intervals(rankings, gold):
    """Sample source passages with replacement, keeping their questions together."""
    _, groups = np.unique(gold, return_inverse=True)
    counts = np.bincount(groups)
    draws = np.random.default_rng(2025).integers(
        len(counts), size=(2000, len(counts)), dtype=np.int32
    )
    denom = counts[draws].sum(1)
    reference = (rankings["linear"][:, 0] == gold).astype(int)
    intervals = {}
    for mode, ids in rankings.items():
        if mode == "linear":
            continue
        diff = reference - (ids[:, 0] == gold)
        total = np.bincount(groups, weights=diff)
        delta = total[draws].sum(1) / denom
        intervals[mode] = {
            "delta": float(diff.mean()),
            "ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    report = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "train_threads": torch.get_num_threads(),
    }
    with np.load(args.cache / "train.npz") as train, np.load(args.cache / "validation.npz") as val:
        check_split(train, val)
        x, y, report["train"] = prepare(train, training=True)
        valid, _, report["validation"] = prepare(val)
        ids, gold = val["ids"], val["gold"]
    report["pool_size"] = ids.shape[1]
    report["first_stage"] = metrics(ids, gold)
    print(report, flush=True)

    rankings = {"rrf": ids}
    for mode in MODES:
        models = nn.ModuleList()
        runs, predictions = [], []
        for seed in SEEDS:
            start = perf_counter()
            model, losses = fit(mode, seed, x, y)
            seconds = perf_counter() - start
            with torch.inference_mode():
                scores = torch.cat([model(batch) for batch in valid.split(BATCH)]).numpy()
            runs.append(
                {
                    "seed": seed,
                    "train_seconds": seconds,
                    "train_loss": losses,
                    **metrics(rank(ids, scores), gold),
                }
            )
            print(mode, seed, runs[-1], flush=True)
            models.append(model)
            predictions.append(scores)
        ensemble = rank(ids, np.mean(predictions, axis=0))
        rankings[mode] = ensemble
        np.save(args.cache / f"{mode}.npy", ensemble)
        save_file(models.state_dict(), args.results / f"linear_{mode}.safetensors")
        torch.set_num_threads(1)
        report[mode] = {
            "parameters_per_model": sum(p.numel() for p in models[0].parameters()),
            "cpu_1_thread_median_ms": benchmark(models[0], valid),
            "runs": runs,
            "ensemble": metrics(ensemble, gold),
        }
        torch.set_num_threads(report["train_threads"])
        print(mode, report[mode]["ensemble"], flush=True)
    report["paired_hit1_linear_minus"] = paired_intervals(rankings, gold)
    (args.results / "linear.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

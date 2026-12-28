"""Measure extractive QA on real Russian questions and align spanning predictions."""

import argparse
import json

import numpy as np
import torch

from src.experiment.metrics import paired, qa_metrics

from .features import examples
from .train import ARCHS, RUN, SEEDS, device_name, inputs, load, score, select

SETS = [
    ("validation", 128),
    ("validation", 32),
    ("validation", 64),
    ("validation", 256),
    ("adaptive", 128),
    ("new", 128),
]


def intervals(logits, info):
    chosen = select(logits)
    idx = np.arange(len(logits))
    spans = info["bounds"]
    return np.stack((spans[idx, chosen[:, 0], 0], spans[idx, chosen[:, 1], 1]), axis=1)


def metrics(docs, rows, spans):
    values = []
    for d, r, (start, end) in zip(docs, rows, spans, strict=True):
        if not 0 <= start < end <= len(d):
            raise ValueError((r["id"], start, end))
        values.append(qa_metrics(d[start:end], r["answers"]["text"]))
    return np.asarray(values)


def summarize(scores, groups):
    methods = {}
    for name, val in scores.items():
        means = val.mean(axis=1)
        methods[name] = {
            "em": float(means[-1, 0]),
            "f1": float(means[-1, 1]),
            "individual": means[:-1].tolist(),
            "f1_seed_mean": float(means[:-1, 1].mean()),
            "f1_seed_std": float(means[:-1, 1].std(ddof=1)),
            "vs_full_attention": paired(val[-1, :, 1], scores["full_attn"][-1, :, 1], groups),
        }
    return {"n": len(groups), "methods": methods}


def evaluate(name, limit, device):
    rows, docs, ids = examples(name)
    x, info = inputs(name, limit)
    np.testing.assert_array_equal(info["doc"], ids)
    np.testing.assert_array_equal(info["qid"], [r["id"] for r in rows])
    spans = {}
    scores = {}
    for arch in ARCHS:
        predictions = []
        total = 0
        for seed in SEEDS:
            logits = score(load(arch, seed), x, info, device)
            predictions.append(intervals(logits, info))
            total += logits
        predictions.append(intervals(total / len(SEEDS), info))
        spans[arch] = np.array(predictions, dtype=np.int32)
        scores[arch] = np.stack([metrics(docs, rows, arr) for arr in predictions])
        print(name, limit, arch, np.round(scores[arch][-1].mean(axis=0), 4), flush=True)
    key = f"{name}_{limit}"
    np.savez_compressed(
        RUN / f"{key}.npz",
        doc=ids,
        qid=info["qid"],
        **spans,
        **{k + "_metrics": v for k, v in scores.items()},
    )
    return summarize(scores, ids)


def verify(with_text=False):
    summary = json.loads((RUN / "span_results.json").read_text())
    for name, limit in SETS:
        key = f"{name}_{limit}"
        archive = np.load(RUN / f"{key}.npz")
        scores = {m: archive[m + "_metrics"] for m in ARCHS}
        assert summarize(scores, archive["doc"]) == summary[key]
        if with_text:
            rows, docs, ids = examples(name)
            np.testing.assert_array_equal(archive["doc"], ids)
            np.testing.assert_array_equal(archive["qid"], [r["id"] for r in rows])
            for arch in ARCHS:
                for p, values in zip(archive[arch], scores[arch], strict=True):
                    np.testing.assert_allclose(metrics(docs, rows, p), values, rtol=0, atol=1e-10)
    print("EffDL span metrics verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=device_name())
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = {f"{k}_{n}": evaluate(k, n, args.device) for k, n in SETS}
    (RUN / "span_results.json").write_text(json.dumps(result, indent=2) + "\n")

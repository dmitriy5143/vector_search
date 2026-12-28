"""One fixed-window transfer test of frozen SberQuAD span readers on Russian XQuAD."""

import argparse
import hashlib
import json

import numpy as np
import torch

from src.experiment import xquad
from src.experiment.data import download
from src.experiment.encoder import Encoder
from src.experiment.metrics import paired

from .coverage import reachable
from .evaluate import intervals, metrics
from .features import WIDTH, inputs
from .train import RUN, SEEDS, SPAN, device_name, load, score
from .verify import check_spans

ARCHS = ("full_attn", "matched", "linear_attn", "gated_deltanet", "hybrid")
LIMIT = 128
FILE = RUN / "transfer.npz"
REPORT = RUN / "transfer.json"


def dataset():
    docs, rows, gold = xquad.corpus()
    np.testing.assert_equal((len(rows), len(docs)), (1190, 240))
    return rows, [docs[i] for i in gold], gold


def encode(encoder, questions, passages, batch_size=48):
    """Same truncation, batch ordering and E5 input features as on SberQuAD."""
    n = len(questions)
    x = np.empty((n, LIMIT, WIDTH), dtype=np.float16)
    bounds = np.empty((n, LIMIT, 2), dtype=np.int32)
    order = sorted(range(n), key=lambda i: len(passages[i][: LIMIT * 8]) + len(questions[i]))
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        x[idx], bounds[idx] = inputs(
            encoder, [questions[i] for i in idx], [passages[i] for i in idx], LIMIT
        )
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite E5 features")
    return x, bounds


def coverage(rows, passages, bounds):
    return np.array(
        [
            reachable(p, b, row["answers"]["text"])
            for p, b, row in zip(passages, bounds, rows, strict=True)
        ]
    )


def summarize(data):
    groups = data["doc"]
    n = len(groups)
    possible = data["reachable"]
    np.testing.assert_equal(
        (n, len(np.unique(groups)), len(np.unique(data["qid"]))), (1190, 240, n)
    )
    np.testing.assert_equal(possible.shape, (n,))
    methods = {}
    scores = {}
    for arch in ARCHS:
        values = data[arch + "_metrics"]
        check_spans(data[arch], values, n)
        if values[:, ~possible, 0].any():
            raise ValueError(f"{arch} exact match outside the accessible spans")
        seeds = values[:-1].mean(axis=1)
        scores[arch] = values[-1]
        methods[arch] = {
            "em": float(values[-1, :, 0].mean()),
            "f1": float(values[-1, :, 1].mean()),
            "individual": seeds.tolist(),
            "seed_mean": seeds.mean(axis=0).tolist(),
            "seed_std": seeds.std(axis=0, ddof=1).tolist(),
        }
    diffs = {
        arch: {
            name: paired(scores["gated_deltanet"][:, k], scores[arch][:, k], groups)
            for k, name in enumerate(("em", "f1"))
        }
        for arch in ("matched", "full_attn")
    }
    return {
        "dataset": "XQuAD.ru",
        "sha256": xquad.SHA,
        "context": "gold",
        "n": n,
        "documents": len(np.unique(groups)),
        "limit": LIMIT,
        "max_span": SPAN,
        "reachable": int(possible.sum()),
        "seeds": list(SEEDS),
        "methods": methods,
        "gdn_minus": diffs,
    }


def digests():
    hashes = {}
    for arch in ARCHS:
        for seed in SEEDS:
            name = f"{arch}_{seed}.safetensors"
            with (RUN / name).open("rb") as f:
                hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return hashes


@torch.inference_mode()
def run(device):
    weights = digests()
    download(("e5",))
    rows, passages, gold = dataset()
    x, bounds = encode(Encoder(device=device), [r["question"] for r in rows], passages)
    info = {"bounds": bounds}
    data = {"doc": gold, "qid": np.array([row["id"] for row in rows]), **info}
    for arch in ARCHS:
        logits = [score(load(arch, seed), x, info, device) for seed in SEEDS]
        logits.append(np.mean(logits, axis=0))
        data[arch] = np.stack([intervals(t, info) for t in logits])
        data[arch + "_metrics"] = np.stack([metrics(passages, rows, p) for p in data[arch]])
        print(arch, data[arch + "_metrics"][-1].mean(axis=0), flush=True)
    data["reachable"] = coverage(rows, passages, bounds)
    report = {**summarize(data), "device": device, "weights_sha256": weights}
    np.savez_compressed(FILE, **data)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def verify(with_text=False):
    data = dict(np.load(FILE))
    saved = json.loads(REPORT.read_text())
    actual = summarize(data)
    np.testing.assert_equal(actual, {k: saved[k] for k in actual})
    if with_text:
        rows, passages, gold = dataset()
        np.testing.assert_array_equal(data["doc"], gold)
        np.testing.assert_array_equal(data["qid"], [r["id"] for r in rows])
        np.testing.assert_array_equal(data["reachable"], coverage(rows, passages, data["bounds"]))
        for arch in ARCHS:
            check_spans(data[arch], data[arch + "_metrics"], len(rows), (rows, passages))
        np.testing.assert_equal(digests(), saved["weights_sha256"])
    print("Verified XQuAD.ru transfer scores and paired paragraph bootstrap.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--verify", action="store_true", help="check the saved results offline")
    parser.add_argument(
        "--with-text", action="store_true", help="also check XQuAD texts and weights"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.verify or args.with_text:
        verify(args.with_text)
    else:
        run(args.device)

"""Intervene on frozen Gated DeltaNet state and compare three query priors."""

import argparse
import itertools
import json
import math
import re
from collections import Counter
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from src.effdl import model, transfer
from src.effdl.coverage import reachable
from src.effdl.evaluate import intervals, metrics
from src.effdl.features import boundaries, examples
from src.effdl.train import BATCH, RUN, SEEDS, device_name, load
from src.experiment.encoder import Encoder
from src.experiment.metrics import paired
from src.experiment.retrieval import tokens

RULE = model.delta_rule
ARCH = "gated_deltanet"
FILE = RUN / "memory_probe.npz"
SBER = RUN / "memory_sber.npz"


def corpus(sber):
    return examples("validation") if sber else transfer.dataset()


PRIORS = ("lexical", "graph", "shuffled")
METHODS = ("original", "reset1", "reset8", "reset32", "no_decay") + tuple(
    f"{where}_{prior}" for where in ("beta", "output") for prior in PRIORS
)


def reset_rule(q, k, v, beta, g, *, period):
    """Split projected sequences, preserving the four-tap convolutions upstream."""
    if period is None:
        return RULE(q, k, v, beta, torch.zeros_like(g))
    b, h, t, d = q.shape
    if period < 1 or t % period:
        raise ValueError("period must divide the number of positions")
    # Fold chunks into the head dimension so there is no state between chunks.
    n = t // period
    parts = [a.reshape(b, h * n, period, *a.shape[3:]) for a in (q, k, v, beta, g)]
    y, s = RULE(*parts)
    return y.reshape(b, h, t, d), s.reshape(b, h, n, d, -1)[:, :, -1]


def centered(w):
    z = w - w.mean()
    scale = np.abs(z).max()
    return z / scale if scale > 1e-10 else np.zeros_like(w)


def importance(question, sentences):
    """Query similarity, then eight steps of personalized diffusion; no labels."""
    terms = [
        Counter(w for w in tokens(s) if len(w) >= 3 or w.isdecimal())
        for s in [*sentences, question]
    ]
    df = Counter(w for row in terms[:-1] for w in row)
    n = len(sentences)
    if n < 2 or not df:
        return np.zeros(n), np.zeros(n)
    words = sorted(df)
    mat = np.array([[row[w] for w in words] for row in terms], dtype=float)
    mat *= [1 + np.log((n + 1) / (1 + df[w])) for w in words]
    mat /= np.maximum(1e-12, np.linalg.norm(mat, axis=1, keepdims=True))
    seed = mat[:-1] @ mat[-1]
    if seed.sum() == 0:
        return np.zeros(n), np.zeros(n)
    seed /= seed.sum()
    edges = mat[:-1] @ mat[:-1].T
    np.fill_diagonal(edges, 0)
    edges[edges.sum(1) == 0] = seed
    edges /= edges.sum(1, keepdims=True)
    state = seed
    for _ in range(8):
        state = 0.5 * (seed + state @ edges)
    return centered(seed), centered(state)


def priors(questions, passages, bounds):
    rng = np.random.default_rng(20261230)
    weights = np.zeros((3, *bounds.shape[:2]), dtype=np.float32)
    for i, (q, text, b) in enumerate(zip(questions, passages, bounds, strict=True)):
        spans = boundaries(text, len(b))
        ends = [0]
        for j, (a, _, stop) in enumerate(spans, 1):
            if re.search(r'[.!?…][»"”)]*$', text[a:stop]):
                ends.append(j)
        if ends[-1] != len(spans):
            ends.append(len(spans))
        sentences = [
            text[spans[start][0] : spans[end - 1][2]] for start, end in itertools.pairwise(ends)
        ]
        lexical, graph = importance(q, sentences)
        z = np.stack((lexical, graph, rng.permutation(graph)))
        weights[:, i, : len(spans)] = np.repeat(z, np.diff(ends), axis=1)
    weights[:, bounds[:, :, 1] == 0] = 0
    return dict(zip(PRIORS, weights * math.log(2), strict=True))


def intervene(net, batch, mode, bias=None):
    if mode.startswith("reset") or mode == "no_decay":
        period = int(mode[5:]) if mode.startswith("reset") else None
        # This single-process probe patches only the duration of one forward call.
        with patch.object(model, "delta_rule", partial(reset_rule, period=period)):
            return net(batch)
    if mode == "original":
        return net(batch)
    if not mode.startswith("beta_") or bias is None:
        raise ValueError(mode)
    hooks = []
    try:
        for block in net.blocks:
            hooks.append(
                block.mixer.inner.b_proj.register_forward_hook(
                    lambda _module, _args, logits: logits + bias.unsqueeze(-1)
                )
            )
        return net(batch)
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def predict(x, bounds, weights, device):
    outputs = {key: [] for key in METHODS}
    for seed in SEEDS:
        net = load(ARCH, seed).to(device)
        for key in METHODS:
            if key.startswith("output_"):
                z = outputs["original"][-1] + weights[key[7:]][:, :, None] / 2
            else:
                batches = []
                for i in range(0, len(x), BATCH):
                    ix = slice(i, i + BATCH)
                    batch = torch.from_numpy(x[ix]).to(device, dtype=torch.float32)
                    bias = None
                    if key.startswith("beta_"):
                        bias = torch.from_numpy(weights[key[5:]][ix]).to(device)
                    batches.append(intervene(net, batch, key, bias).cpu().numpy())
                z = np.concatenate(batches)
            if not np.isfinite(z).all():
                raise FloatingPointError(key)
            z[bounds[:, :, 1] == 0] = -1e5
            outputs[key].append(z)
        print("Finished seed", seed, flush=True)
    info = {"bounds": bounds}
    return {
        k: np.stack([intervals(t, info) for t in [*vs, np.mean(vs, axis=0)]])
        for k, vs in outputs.items()
    }


def summarize(data, sber=False):
    groups = data["doc"]
    with np.load(RUN / "validation_128.npz" if sber else transfer.FILE) as prior:
        for key in ("doc", "qid") if sber else ("doc", "qid", "reachable"):
            np.testing.assert_array_equal(data[key], prior[key])
        changed = int((prior[ARCH][-1] != data["original"][-1]).any(1).sum())
    scores = {}
    deltas = {}
    for key in METHODS:
        v = data[key + "_metrics"]
        transfer.check_spans(data[key], v, len(groups))
        if v[:, ~data["reachable"], 0].any():
            raise ValueError(key)
        means = v.mean(1)
        scores[key] = {
            "em": float(means[-1, 0]),
            "f1": float(means[-1, 1]),
            "individual_f1": means[:-1, 1].tolist(),
            "spans_changed": int((data[key][-1] != data["original"][-1]).any(1).sum()),
        }
        comparisons = [] if key == "original" else ["original"]
        if key.endswith("_graph"):
            comparisons += [key.replace("graph", s) for s in ("lexical", "shuffled")]
        for base in comparisons:
            deltas[f"{key} - {base}"] = paired(
                v[-1, :, 1], data[base + "_metrics"][-1, :, 1], groups
            )
    return {
        "n": len(groups),
        "documents": len(np.unique(groups)),
        "seeds": list(SEEDS),
        "spans_differing_from_archive": changed,
        "reachable": int(data["reachable"].sum()),
        "reachable_all_words": int(data["full"].sum()),
        "graph_active": int(data["active"].sum()),
        "graph_differs_from_lexical": int(data["different"].sum()),
        "scores": scores,
        "paired_f1": deltas,
    }


def full_mask(rows, docs):
    return np.array(
        [
            reachable(
                d,
                [(a, b) if b > a else (0, 0) for a, b, _ in boundaries(d, len(d))],
                r["answers"]["text"],
            )
            for r, d in zip(rows, docs, strict=True)
        ]
    )


def run(device, sber=False):
    path = SBER if sber else FILE
    rows, docs, gold = corpus(sber)
    questions = [r["question"] for r in rows]
    x, bounds = transfer.encode(Encoder(device=device), questions, docs)
    if not sber:
        with np.load(transfer.FILE) as old:
            np.testing.assert_array_equal(bounds, old["bounds"])
    w = priors(questions, docs, bounds)
    data = predict(x, bounds, w, device)
    data.update(
        doc=gold,
        qid=np.array([r["id"] for r in rows]),
        reachable=transfer.coverage(rows, docs, bounds),
        full=full_mask(rows, docs),
        active=np.any(w["graph"] != 0, axis=1),
        different=np.any(abs(w["graph"] - w["lexical"]) > 1e-6, axis=1),
    )
    for k in METHODS:
        data[k + "_metrics"] = np.stack([metrics(docs, rows, p) for p in data[k]])
    report = {
        **summarize(data, sber),
        "device": device,
        "weights": {k: v for k, v in transfer.digests().items() if k.startswith(ARCH)},
    }
    np.savez_compressed(path, **data)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["scores"], indent=2))


def verify(with_text=False, sber=False):
    path = SBER if sber else FILE
    data = dict(np.load(path))
    saved = json.loads(path.with_suffix(".json").read_text())
    actual = summarize(data, sber)
    np.testing.assert_equal(actual, {k: saved[k] for k in actual})
    if with_text:
        rows, docs, gold = corpus(sber)
        np.testing.assert_array_equal(data["doc"], gold)
        np.testing.assert_array_equal(data["full"], full_mask(rows, docs))
        for key in METHODS:
            transfer.check_spans(data[key], data[key + "_metrics"], len(rows), (rows, docs))
        np.testing.assert_equal(
            saved["weights"], {k: v for k, v in transfer.digests().items() if k.startswith(ARCH)}
        )
    print("Memory probe verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sber", action="store_true")
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--with-text", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.verify or args.with_text:
        verify(args.with_text, args.sber)
    else:
        run(args.device, args.sber)

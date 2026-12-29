"""Cross-fit the small candidate models on grouped, paired-support MultiQ questions."""

import argparse
import json

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from scripts import multiq
from scripts.pool_rank import ARCHS, Pool, fit, infer
from src.effdl.train import RUN, SEEDS, device_name
from src.experiment.metrics import paired
from src.experiment.retrieval import BM25, scale, tokens, top

FILE = RUN / "multiq_rank.npz"
REPORT = FILE.with_suffix(".json")
GDN = "gated_deltanet"


def signals(docs, questions, dense):
    bm = BM25(docs).score(questions)
    lex, sem = (scale(mat, top(mat, 100)) for mat in (bm, dense))
    base = 0.6 * lex + 0.4 * sem
    seeds = top(base, 5)
    index = multiq.named_index(docs)
    excluded = [set(tokens(q)) for q in questions]
    feedback = multiq.feedback_scores(docs, questions, seeds[:, 0])
    graph = multiq.transfer(base, seeds, index, excluded, np.arange(len(docs)))
    first = multiq.transfer(base, seeds[:, :1], index, excluded, np.arange(len(docs)))
    mixture = (graph + base + 0.4 * feedback) / 2
    # No grade, role or document ID enters the features.
    lengths = np.log1p(np.array([len(d.split()) for d in docs]))
    values = [base, lex, sem, np.log1p(bm), dense, feedback, graph - base, first - base]
    return mixture, lengths, values


def gather(ids, lengths, values):
    parts = [np.take_along_axis(v, ids, axis=1) for v in values]
    x = np.stack([lengths[ids], *parts], axis=2).astype(np.float32)
    return x


def features(docs, questions, dense):
    mixture, lengths, values = signals(docs, questions, dense)
    ids = top(mixture, 50)
    return ids.astype(np.int16), gather(ids, lengths, values)


def targets(ids, gold):
    hit = (ids[:, :, None] == gold[:, None, :]).any(axis=2)
    return hit.astype(np.float32) / np.maximum(hit.sum(1, keepdims=True), 1).astype(np.float32)


def split(group):
    fold = np.full(len(group), -1)
    for i, (_, hold) in enumerate(GroupKFold(n_splits=5).split(group, groups=group)):
        fold[hold] = i
    return fold


def predict(x, y, fold, device, *, controls=True):
    perm = np.random.default_rng(multiq.SEED).random(x.shape[:2]).argsort(axis=1)
    train_methods = (*ARCHS, "no_names") if controls else ARCHS
    methods = (*train_methods, "permuted") if controls else train_methods
    scores = {name: np.zeros((len(SEEDS), *x.shape[:2]), np.float32) for name in methods}
    for i in range(5):
        val = fold == i
        train = (~val) & (y.sum(1) > 0)
        mean = x[train].mean(axis=(0, 1), dtype=np.float64)
        std = x[train].std(axis=(0, 1), dtype=np.float64).clip(min=1e-6)
        z = ((x - mean) / std).clip(-8, 8).astype(np.float32)
        a, b, c = (torch.from_numpy(t).to(device) for t in (z[train], z[val], y[train]))
        order = perm[val]
        shuffled = torch.from_numpy(np.take_along_axis(z[val], order[:, :, None], axis=1)).to(
            device
        )
        for method in train_methods:
            arch = GDN if method == "no_names" else method
            dim = x.shape[-1] - 2 if method == "no_names" else x.shape[-1]
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                model = Pool(arch, dim).to(device)
                fit(model, a[:, :, :dim], c, seed, batch_size=32)
                model.eval()
                scores[method][j, val] = infer(model, b[:, :, :dim])
                if method == GDN and controls:
                    out = infer(model, shuffled)
                    scores["permuted"][j, val] = np.take_along_axis(out, order.argsort(1), axis=1)
        print("Fold", i, int(train.sum()), int(val.sum()), flush=True)
    return scores


def summarize(archive):
    ids, fold = archive["ids"], archive["fold"]
    with np.load(multiq.REPLAY) as old:
        gold, group = old["gold"], old["group"]
        feedback = old["top"][0, multiq.METHODS.index("feedback")]
    np.testing.assert_array_equal(fold, split(group))
    if ids.shape != (len(group), 50) or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Invalid pool")

    def both(top):
        return (top[:, :, None] == gold[:, None, :]).any(1).all(1)

    success = {"feedback": both(feedback[:, :5]), "mix": both(ids[:, :5])}
    seeds = {}
    for name in (*ARCHS, "no_names", "permuted"):
        z = archive[name]
        if z.shape != (len(SEEDS), *ids.shape) or not np.isfinite(z).all():
            raise ValueError("Invalid scores")

        def select(s):
            return both(np.take_along_axis(ids, top(s, 5), axis=1))

        seeds[name] = [int(select(s).sum()) for s in z]
        success[name] = select(z.mean(0))
    return {
        "n": len(group),
        "group_count": len(np.unique(group)),
        "fold_sizes": np.bincount(fold).tolist(),
        "both_in_pool": int(both(ids).sum()),
        "both_at_5": {k: int(v.sum()) for k, v in success.items()},
        "individual": seeds,
        "gdn_minus": {k: paired(success[GDN], v, group) for k, v in success.items() if k != GDN},
        "by_fold": {
            k: np.bincount(fold, weights=v).astype(int).tolist() for k, v in success.items()
        },
    }


def run(device):
    docs, questions, gold = multiq.corpus(multiq.load())
    with np.load(multiq.REPLAY) as prior:
        np.testing.assert_array_equal(gold, prior["gold"])
        fold = split(prior["group"])
    dense, _ = multiq.dense_scores(docs, questions, device)
    ids, x = features(docs, questions, dense)
    archive = {"ids": ids, "fold": fold, **predict(x, targets(ids, gold), fold, device)}
    summary = summarize(archive)
    np.savez_compressed(FILE, **archive)
    REPORT.write_text(
        json.dumps({"device": device, "results": summary}, indent=2, allow_nan=False) + "\n"
    )
    print(summary["both_at_5"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.verify:
        with np.load(FILE) as archive:
            np.testing.assert_equal(summarize(archive), json.loads(REPORT.read_text())["results"])
        print("MultiQ grouped retrieval verified.")
    else:
        run(args.device)

"""Assign probability to unordered evidence pairs, then rank by marginal support."""

import argparse
import json

import numpy as np
import torch
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn import functional as F

from scripts import multiq, multiq_rank
from scripts.pool_features import masked_cosine
from scripts.pool_rank import ARCHS, Pool
from src.effdl.train import RUN, SEEDS, device_name
from src.experiment.metrics import paired
from src.experiment.retrieval import tokens, top

FILE = RUN / "multiq_pairs.npz"
REPORT = FILE.with_suffix(".json")
GDN = multiq_rank.GDN
COUNT = 50
A, B = np.triu_indices(COUNT, k=1)


def edges(docs, questions, ids):
    cv = TfidfVectorizer(analyzer=tokens)
    tf = cv.fit_transform(docs).tocsr()
    gram = (tf @ tf.T).toarray()
    index = multiq.named_index(docs)
    values = np.empty((len(questions), len(A), 3), dtype=np.float32)
    for i, (q, row) in enumerate(zip(questions, ids, strict=True)):
        query = set(tokens(q))
        cols = [cv.vocabulary_[w] for w in sorted(query) if w in cv.vocabulary_]
        common = tf[row][:, cols].toarray()
        mat = gram[np.ix_(row, row)]
        sim = masked_cosine(mat[None], common[None])[0]
        cover = ((common[A] > 0) | (common[B] > 0)).sum(1) / max(1, len(query))
        names = np.zeros_like(mat)
        loc = {d: j for j, d in enumerate(row)}
        for j, d in enumerate(row):
            for term, dest in index[d]:
                if term not in query:
                    for k in dest:
                        if k in loc and k != d:
                            names[j, loc[k]] += 1 / (len(dest) - 1)
        values[i] = np.stack((sim[A, B], np.log1p(names[A, B]), cover), axis=1)
    return values


def permute_edges(graph, perm):
    key = np.zeros((COUNT, COUNT), dtype=int)
    key[A, B] = key[B, A] = np.arange(len(A))
    take = key[perm[:, A], perm[:, B]]
    return np.take_along_axis(graph, take[:, :, None], axis=1)


def marginal(logits):
    p = softmax(logits, axis=-1)
    mat = np.zeros((*p.shape[:-1], COUNT, COUNT), dtype=p.dtype)
    mat[..., A, B] = p
    return mat.sum(-2) + mat.sum(-1)


class Pairs(nn.Module):
    def __init__(self, arch, dim):
        super().__init__()
        self.node = Pool(arch, dim)
        self.edge = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.register_buffer("a", torch.from_numpy(A))
        self.register_buffer("b", torch.from_numpy(B))

    def forward(self, x, e):
        node = self.node(x)
        scores = node[:, self.a] + node[:, self.b] + self.edge(e).squeeze(-1)
        return node, scores

    def loss(self, x, e, y):
        node, z = self(x, e)
        both = (y[:, self.a] > 0) & (y[:, self.b] > 0)
        # Missing pairs have zero weight, including when an entire batch lacks pairs.
        pair = -(F.log_softmax(z, dim=1) * both.float()).sum() / both.sum().clamp(min=1)
        return F.cross_entropy(node, y) + pair


def train_eval(model, x, e, y, train, val, shuffle, seed, device):
    def tensor(t):
        return torch.from_numpy(t).to(device)

    a, b, c = (tensor(t[train]) for t in (x, e, y))
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for _ in range(4):
        order = rng.permutation(len(a))
        for start in range(0, len(order), 32):
            ix = tensor(order[start : start + 32])
            opt.zero_grad(set_to_none=True)
            loss = model.loss(a[ix], b[ix], c[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.inference_mode():
        return [
            marginal(model(tensor(x[val]), tensor(edge))[1].cpu().numpy())
            for edge in (e[val], permute_edges(e[val], shuffle[val]))
        ]


def predict(x, e, y, fold, device):
    variants = (*ARCHS, "shuffled")
    out = {m: np.empty((len(SEEDS), *y.shape), np.float32) for m in variants}
    shuffle = np.random.default_rng(multiq.SEED).random(y.shape).argsort(1)
    for i in range(5):
        val = fold == i
        train = (~val) & (y.sum(1) > 0)

        def norm(t, train=train):
            mean = t[train].mean(axis=(0, 1), dtype=np.float64)
            std = t[train].std(axis=(0, 1), dtype=np.float64).clip(min=1e-6)
            return ((t - mean) / std).clip(-8, 8).astype(np.float32)

        nx, ne = norm(x), norm(e)
        for name in ARCHS:
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                model = Pairs(name, x.shape[2]).to(device)
                scores, control = train_eval(model, nx, ne, y, train, val, shuffle, seed, device)
                out[name][j, val] = scores
                if name == GDN:
                    out["shuffled"][j, val] = control
        print("Fold", i, flush=True)
    return out


def summarize(archive):
    with np.load(multiq.REPLAY) as old:
        gold, group = old["gold"], old["group"]
        excluded = old["exclude"]
    with np.load(multiq_rank.FILE) as node:
        ids = node["ids"]
        np.testing.assert_array_equal(node["fold"], multiq_rank.split(group))
        scores = {name + "_node": node[name] for name in ARCHS}
    np.testing.assert_array_equal(ids, archive["ids"])
    for name in (*ARCHS, "shuffled"):
        z = archive[name]
        if z.shape != (len(SEEDS), *ids.shape) or not ((z >= 0) & (z <= 1.00001)).all():
            raise ValueError("Invalid marginal probability")
        np.testing.assert_allclose(z.sum(-1), 2.0, atol=2e-6)
        scores[name] = z
    fold = multiq_rank.split(group)
    exposed = 0
    for j in np.unique(fold):
        held = np.unique(gold[fold == j])
        if np.intersect1d(held, gold[fold != j]).size:
            raise ValueError("Positive document shared across folds")
        exposed += int(np.intersect1d(held, ids[fold != j]).size)
    results = {"held_docs_in_train_candidates": exposed, "unique_gold": int(np.unique(gold).size)}
    for k in (2, 5):

        def hit(z, k=k):
            positions = top(z, k)
            docs = np.take_along_axis(ids, positions, axis=1)
            return (docs[:, :, None] == gold[:, None, :]).any(1).all(1)

        values = {name: hit(z.mean(0)) for name, z in scores.items()}
        possible = (ids[:, :, None] == gold[:, None, :]).any(1).all(1)
        slices = {}
        for label, mask in [("near", excluded), ("other", ~excluded)]:
            slices[label] = {
                "n": int(mask.sum()),
                "both_available": int(possible[mask].sum()),
                "counts": {m: int(v[mask].sum()) for m, v in values.items()},
            }
        results[f"both_at_{k}"] = {
            "diagnostic": slices,
            "counts": {m: int(v.sum()) for m, v in values.items()},
            "gdn_minus": {m: paired(values[GDN], v, group) for m, v in values.items() if m != GDN},
            "seeds": {m: [int(hit(a).sum()) for a in v] for m, v in scores.items()},
        }
    return results


def run(device):
    docs, questions, gold = multiq.corpus(multiq.load())
    dense, _ = multiq.dense_scores(docs, questions, device)
    ids, x = multiq_rank.features(docs, questions, dense)
    with np.load(multiq_rank.FILE) as source:
        np.testing.assert_array_equal(ids, source["ids"])
        fold = source["fold"]
    e = edges(docs, questions, ids)
    y = multiq_rank.targets(ids, gold)
    archive = {"ids": ids, **predict(x, e, y, fold, device)}
    summary = summarize(archive)
    np.savez_compressed(FILE, **archive)
    REPORT.write_text(
        json.dumps({"device": device, "results": summary}, indent=2, allow_nan=False) + "\n"
    )
    print(summary["both_at_5"]["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.verify:
        with np.load(FILE) as archive:
            np.testing.assert_equal(summarize(archive), json.loads(REPORT.read_text())["results"])
        print("MultiQ pair reranking verified.")
    else:
        run(args.device)

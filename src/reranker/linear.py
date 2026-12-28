"""Listwise SberQuAD reranking. One input vector per (question, passage) pair."""

import itertools
from collections import Counter
from math import log, log1p
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from src.experiment.retrieval import tokens

MODES = ("no_attention", "softmax", "linear")
SEEDS = (42, 43, 44)
N_FEATURES = 16


def _coverage(passage, weights):
    """Return matched IDF globally, maximum 12-token IDF and matched term count."""
    last_seen = {}
    window = 0.0
    best = 0.0
    for pos, term in enumerate(passage):
        if pos >= 12 and last_seen.get(passage[pos - 12]) == pos - 12:
            window -= weights[passage[pos - 12]]
        if term in weights:
            if last_seen.get(term, -12) <= pos - 12:
                window += weights[term]
                best = max(window, best)
            last_seen[term] = pos
    return sum(weights[t] for t in last_seen), best, len(last_seen)


class Features:
    """Corpus statistics use only passage text. Labels are never feature inputs."""

    def __init__(self, docs):
        self.passages = [tokens(str(doc)) for doc in docs]
        df = Counter(t for passage in self.passages for t in set(passage))
        self.unknown = log(2 * len(docs) + 2)
        self.idf = {t: log((len(docs) + 1) / (n + 0.5)) for t, n in df.items()}

    def __call__(self, questions, ids, bm25, dense):
        ids = np.asarray(ids)
        if ids.ndim != 2 or not ids.shape[1] or len(questions) != len(ids):
            raise ValueError("Expected N questions and an N x K matrix with K > 0")
        if (
            not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any()
            or (ids >= len(self.passages)).any()
        ):
            raise ValueError("Invalid candidate document indices")

        out = np.empty((*ids.shape, N_FEATURES), dtype=np.float32)
        for i, scores in enumerate((bm25, dense)):
            scores = np.asarray(scores, dtype=np.float32)
            if scores.shape != ids.shape or not np.isfinite(scores).all():
                raise ValueError("Scores must be finite and aligned with candidate indices")
            out[..., 3 * i] = scores
            out[..., 3 * i + 1] = scores - scores.max(axis=1, keepdims=True)
            out[..., 3 * i + 2] = (scores - scores.mean(axis=1, keepdims=True)) / scores.std(
                axis=1, keepdims=True
            ).clip(1e-5, None)

        for row, (question, indices) in enumerate(zip(questions, ids, strict=False)):
            query = tokens(str(question))
            weights = {t: self.idf.get(t, self.unknown) for t in query}
            total = sum(weights.values()) or 1.0
            bigrams = set(itertools.pairwise(query))
            for col, idx in enumerate(indices):
                passage = self.passages[idx]
                covered, local, count = _coverage(passage, weights)
                adjacent = bigrams.intersection(itertools.pairwise(passage))
                out[row, col, 6:] = (
                    log1p(len(query)),
                    log1p(len(passage)),
                    total,
                    covered,
                    covered / total,
                    local,
                    local / total,
                    count / max(len(weights), 1),
                    len(adjacent),
                    len(adjacent) / max(len(bigrams), 1),
                )
        return torch.from_numpy(out)


def mix(q, k, v, mode):
    """Shape [batch, head, candidates, head_width]. No causal mask or positions."""
    if mode == "linear":
        # Associate as Q(KᵀV) to avoid constructing the matrix of all K x K pairs.
        q, k = F.elu(q) + 1, F.elu(k) + 1
        state = k.transpose(-2, -1) @ v
        norm = q @ k.sum(-2, keepdim=True).transpose(-2, -1)
        return (q @ state) / norm.clamp_min(1e-6)
    if mode == "softmax":
        return F.scaled_dot_product_attention(q, k, v)
    if mode == "no_attention":
        # Token-wise gated MLP. Uses exactly the same projection parameters.
        return v + F.silu(q) * k
    raise ValueError(f"Unknown mixer: {mode}")


class ListRanker(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("center", torch.zeros(N_FEATURES))
        self.register_buffer("scale", torch.ones(N_FEATURES))
        self.encoder = nn.Sequential(nn.Linear(N_FEATURES, 32), nn.SiLU())
        self.qkv = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 96))
        self.project = nn.Linear(32, 32)
        self.readout = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features):
        x = self.encoder(((features - self.center) / self.scale).clamp(-6, 6))
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, 4, 8).permute(2, 0, 3, 1, 4)
        context = mix(q, k, v, self.mode).transpose(1, 2).reshape(b, n, 32)
        return self.readout(x + self.project(context)).squeeze(-1)


class LinearReranker:
    """Load once for a fixed corpus. rank() returns document indices, not ranks."""

    def __init__(self, docs, mode="linear", weights_dir="results"):
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.features = Features(docs)
        self.models = nn.ModuleList(ListRanker(mode) for _ in SEEDS)
        self.models.load_state_dict(load_file(Path(weights_dir) / f"linear_{mode}.safetensors"))
        self.models.eval()

    @torch.inference_mode()
    def rank(self, questions, ids, bm25, dense):
        features = self.features(questions, ids, bm25, dense)
        scores = torch.stack([model(features) for model in self.models]).mean(0)
        return np.take_along_axis(
            np.asarray(ids), np.argsort(-scores.numpy(), axis=1, kind="stable"), axis=1
        )

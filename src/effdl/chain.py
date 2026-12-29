"""Directed graph modulation for sequential evidence selection, with no label inputs."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .associative import STEPS, WIDTH, Selector, pick


class Trace(NamedTuple):
    numerator: torch.Tensor
    mass: torch.Tensor

    def mean(self):
        # A zero-valued prior lets weak links contribute less even at step one.
        return self.numerator / (1 + self.mass)


class Graph(nn.Module):
    """Edge- and endpoint-conditioned messages, streamed by source."""

    def __init__(self, links, rank=8):
        super().__init__()
        self.message = nn.Linear(links + 2 * WIDTH, rank)
        self.strength = nn.Linear(rank, 1)
        self.film = nn.Linear(rank, 2 * WIDTH, bias=False)

    def send(self, h, choice, outgoing, free, previous):
        source = pick(h, choice)[:, None].expand_as(h)
        values = torch.tanh(self.message(torch.cat((source, h, outgoing), dim=-1)))
        weight = self.strength(values).sigmoid() * free.unsqueeze(-1)
        weighted = weight * values
        # The source can inspect its neighbourhood before writing itself. No
        # neighbour's key/value enters the matrix as a separate observation.
        summary = weighted.sum(1) / (1 + weight.sum(1))
        if previous is not None:
            summary = summary + pick(previous.mean(), choice)
            weighted = weighted + previous.numerator
            weight = weight + previous.mass
        return Trace(weighted, weight), summary

    def modulate(self, h, context):
        scale, bias = self.film(context).chunk(2, dim=-1)
        return h * (1 + scale.tanh()) + bias


class ChainSelector(Selector):
    def __init__(self, model, nodes, links):
        base = {"graph_mlp": "mlp", "graph_attention": "attention"}.get(model, model)
        if model in ("contrast", "graph", "graph_contrast", "score_only"):
            base = "gdn2"
        super().__init__(base, nodes, links)
        self.graph = Graph(links) if model.startswith("graph") or model == "score_only" else None
        self.condition = self.graph is not None and self.history and model != "score_only"
        self.contrast = model in (
            "contrast",
            "graph_contrast",
            "score_only",
            "graph_attention",
            "graph_mlp",
        )

    def decide(self, z, state, links, trace, progress):
        if trace is not None:
            h = self.graph.modulate(z[1], trace.mean())
            z = (z[0], h, *z[2:])
        return self.logits(z, state, links, progress * (STEPS - 1))

    def commit(self, z, state, choice, edges, free, trace, mode):
        if self.graph is not None:
            trace, ctx = self.graph.send(z[1], choice, edges, free, trace)
            if self.condition and mode != "plain_gates":
                h = self.graph.modulate(pick(z[1], choice), ctx)
                # Reuse the reference update on a single-row view. The GDN-2
                # key and value are unchanged. Only its three gate logits use h.
                if self.recurrent:
                    key, val = (pick(part, choice)[:, None] for part in z[3:5])
                else:
                    # For softmax attention the memory write is the K,V pair.
                    _, key, val = self.qkv(h).reshape(len(h), 1, 3, *z[3].shape[-2:]).unbind(2)
                z = (None, h[:, None], None, key, val)
                choice = torch.zeros_like(choice)
        state = self.advance(z, state, choice, "full" if mode == "plain_gates" else mode)
        return state, trace


def select(models, x, edges, valid, steps, mode="full"):
    """All ensemble members follow the same prefix; edge messages stay per model."""
    if mode not in ("full", "plain_gates", "zero", "last") or steps < 2:
        raise ValueError((mode, steps))
    latent = [net.prepare(x) for net in models]
    memory = [(None, None) for _ in models]
    links = edges.new_zeros((*x.shape[:2], edges.shape[-1]))
    free = valid
    choices, logits = [], []
    for t in range(steps):
        parts = [
            net.decide(z, state, links, trace, t / (steps - 1))
            for net, z, (state, trace) in zip(models, latent, memory, strict=True)
        ]
        scores = (sum(parts) / len(parts)).masked_fill(~free, -1e6)
        action = scores.argmax(1)
        choices.append(action)
        logits.append(scores)
        if t + 1 < steps:
            free = free.scatter(1, action[:, None], False)
            outgoing = pick(edges, action)
            links = outgoing if t == 0 else torch.maximum(links, outgoing)
            memory = [
                net.commit(z, state, action, outgoing, free, trace, mode)
                for net, z, (state, trace) in zip(models, latent, memory, strict=True)
            ]
    return torch.stack(choices, 1), torch.stack(logits, 1)


def objectives(logits, actions, valid, gold, *, negatives=3, temperature=0.5):
    """Listwise CE and one-positive-vs-hard-negatives contrast on the same prefix."""
    ix = torch.arange(gold.size(-1), device=gold.device)
    picked = (actions.unsqueeze(-1) == ix).float()
    free = valid[:, None] & ((picked.cumsum(1) - picked) == 0)
    pos = free & gold[:, None]
    target = pos.float() / pos.float().sum(-1, keepdim=True).clamp_min(1)
    cost = -(F.log_softmax(logits.masked_fill(~free, -1e6), -1) * target).sum(-1)
    base = (cost.sum(1) / target.sum((1, 2)).clamp_min(1)).mean()
    if not negatives:
        return base, base.new_zeros(())
    neg = free & ~gold[:, None]
    # The denominator contains the current positive and at most K negatives.
    # A finite sentinel keeps the gradient finite on exhausted rows.
    hard = logits.masked_fill(~neg, -1e6).topk(min(negatives, logits.size(-1)), dim=-1).values
    log_mass = torch.logsumexp(hard / temperature, dim=-1, keepdim=True)
    pair = F.softplus(log_mass - logits / temperature)
    mask = target * neg.any(-1, keepdim=True)
    auxiliary = ((pair * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).mean()
    return base, auxiliary

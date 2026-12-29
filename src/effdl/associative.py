"""Small history-conditioned document selectors. All state is per question.

Memory operates on *selected* documents. Candidates query memory without changing it.
Gated Delta Rule-2 is adapted from Hatamizadeh et al., arXiv:2605.22791v2, eq. 8–12.
This module is also copied verbatim into the optional CUDA benchmark notebook.
"""

import torch
from torch import nn
from torch.nn import functional as F

ARCHS = ("independent", "mlp", "attention", "gdn", "gdn2")
HEADS, DIM = 2, 16
WIDTH = HEADS * DIM
STEPS = 5


def delta_step(state, k, v, alpha, erase, write):
    """S = diag(alpha) S + k (write * v - (diag(alpha) S)^T (erase * k))^T."""
    retained = state * alpha.unsqueeze(-1)
    old = ((erase * k).unsqueeze(-1) * retained).sum(-2)
    return retained + k.unsqueeze(-1) * (write * v - old).unsqueeze(-2)


def pick(values, indices):
    """Select one row along axis 1 per question, preserving trailing axes."""
    ix = indices.reshape(-1, *([1] * (values.ndim - 1)))
    return values.gather(1, ix.expand(-1, 1, *values.shape[2:])).squeeze(1)


class Selector(nn.Module):
    """Shared candidate encoder, per-step graph features, optional neural history."""

    def __init__(self, arch, nodes, links):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(arch)
        self.arch = arch
        self.encode = nn.Sequential(
            nn.Linear(nodes, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH)
        )
        self.recurrent = arch in ("gdn", "gdn2")
        self.history = self.recurrent or arch == "attention"
        if self.history:
            self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
            self.output_gate = nn.Linear(WIDTH, WIDTH, bias=False)
            self.norm = nn.RMSNorm(DIM, eps=1e-5)
        if self.recurrent:
            self.channels = DIM if arch == "gdn2" else 1
            self.gates = nn.Linear(
                WIDTH, HEADS * self.channels * (3 if arch == "gdn2" else 2), bias=False
            )
            self.log_rate = nn.Parameter(torch.zeros(HEADS, 1))
            self.offset = nn.Parameter(torch.full((HEADS, self.channels), -2.0))
        inputs = WIDTH + nodes
        if arch != "independent":
            inputs += links + 1
        if self.history:
            inputs += WIDTH
        # Compensate for the parameters in QKV, the output gate and the decay branches.
        hidden = max(32, (16000 - sum(p.numel() for p in self.parameters())) // (inputs + 2))
        self.score = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def prepare(self, x):
        h = self.encode(x)
        if not self.history:
            return (x, h)
        q, k, v = self.qkv(h).reshape(*h.shape[:2], 3, HEADS, DIM).unbind(2)
        if self.recurrent:
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        return x, h, q, k, v, F.silu(self.output_gate(h))

    def advance(self, encoded, state, choice, mode="full", update=delta_step):
        """Write just the chosen row. The null control bypasses learned state."""
        if not self.history or mode == "zero":
            return None
        if mode not in ("full", "last"):
            raise ValueError(mode)
        if mode == "last":
            state = None
        k, v = (pick(part, choice) for part in encoded[3:5])
        if not self.recurrent:
            latest = torch.stack((k, v), dim=1).unsqueeze(-2)
            return latest if state is None else torch.cat((state, latest), dim=-2)
        width = self.channels
        logits = self.gates(pick(encoded[1], choice)).reshape(len(choice), -1, HEADS, width)
        decay, erase = logits[:, 0], logits[:, 1].sigmoid()
        write = logits[:, 2].sigmoid() if self.arch == "gdn2" else erase
        alpha = (-self.log_rate.exp() * F.softplus(decay + self.offset)).exp()
        if state is None:
            state = k.new_zeros((len(k), HEADS, DIM, DIM))
        return update(state, k, v, alpha, erase, write)

    def read(self, encoded, state):
        if state is None:
            return torch.zeros_like(encoded[1])
        q = encoded[2].transpose(1, 2)
        if self.recurrent:
            out = (q @ state) * (DIM**-0.5)
        else:
            k, v = state.unbind(1)
            out = ((q @ k.transpose(-1, -2)) * (DIM**-0.5)).softmax(-1) @ v
        return self.norm(out.transpose(1, 2)).flatten(2) * encoded[5]

    def logits(self, encoded, state, links, t):
        parts = list(encoded[:2])
        if self.arch != "independent":
            parts.extend((links, links.new_full((*links.shape[:2], 1), t / (STEPS - 1))))
        if self.history:
            parts.append(self.read(encoded, state))
        return self.score(torch.cat(parts, dim=-1)).squeeze(-1)


def rollout(models, x, edges, valid, *, teacher=None, mode="full", update=delta_step):
    """Shared greedy decisions for all seeds. No labels or length oracle at inference."""
    encoded = [net.prepare(x) for net in models]
    states = [None] * len(models)
    links = edges.new_zeros((*x.shape[:2], edges.shape[-1]))
    available = valid
    choices = []
    logits = []
    for t in range(STEPS):
        parts = [
            net.logits(z, s, links, t) for net, z, s in zip(models, encoded, states, strict=True)
        ]
        scores = (sum(parts) / len(parts)).masked_fill(~available, -1e6)
        action = scores.argmax(-1) if teacher is None else teacher[:, t]
        choices.append(action)
        logits.append(scores)
        if t == STEPS - 1:
            break
        available = available.scatter(1, action[:, None], False)
        step = pick(edges, action)
        links = step if t == 0 else torch.maximum(step, links)
        states = [
            net.advance(z, s, action, mode, update)
            for net, z, s in zip(models, encoded, states, strict=True)
        ]
    return torch.stack(choices, dim=1), torch.stack(logits, dim=1)

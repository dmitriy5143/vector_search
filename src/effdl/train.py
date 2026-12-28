"""Small-context boundary extraction with the two-block EffDL models."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from src.experiment.evaluate import OUT

from .features import DIR, WIDTH, WORDS
from .model import build_model

RUN = OUT / "effdl"
SEEDS = (42, 43, 44)
ARCHS = ("pointwise", "full_attn", "linear_attn", "gated_deltanet", "hybrid")
STEPS = 4
BATCH = 64
SPAN = 24
LR = 0.001


class Pointwise(nn.Module):
    """Parameter-matched control with zero extra token mixing after E5."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(WIDTH, 128, bias=False)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))
            for _ in range(2)
        )
        self.norm_f = nn.LayerNorm(128)
        self.head = nn.Linear(128, 2, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.embedding(x)
        for f in self.blocks:
            x = x + f(x)
        return self.head(self.norm_f(x))

    def state_bytes(self, x):
        return 0


def make(arch):
    if arch == "pointwise":
        return Pointwise()
    if arch == "matched":
        model = build_model("full_attn", WIDTH)
        for block in model.blocks:
            block.mlp = nn.Sequential(nn.Linear(128, 330), nn.GELU(), nn.Linear(330, 128))
            block.mlp.apply(model._init_linear)
        return model
    if arch == "hybrid":
        model = build_model("gated_deltanet", WIDTH)
        model.blocks[1] = build_model("full_attn", WIDTH).blocks[1]
        return model
    return build_model(arch, WIDTH)


def inputs(name, limit=WORDS):
    x = np.load(DIR / f"{name}_{limit}.npy", mmap_mode="r")
    info = dict(np.load(DIR / f"{name}_{limit}.npz"))
    return x, info


def select(logits):
    """Highest start+end score among legal 1..SPAN-word spans. O(T*SPAN)."""
    start, end = logits[..., 0], logits[..., 1]
    ends = np.lib.stride_tricks.sliding_window_view(
        np.pad(end, ((0, 0), (0, SPAN - 1)), constant_values=-1e9), SPAN, axis=1
    )
    scores = start + ends.max(axis=2)
    a = scores.argmax(axis=1)
    return np.stack((a, a + ends[np.arange(len(a)), a].argmax(axis=1)), axis=1)


def rate(step, total):
    return LR * min(1, (step + 1) / min(200, total * 0.1), (total - step) / (total * 0.15))


def run(arch, seed, x, info, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make(arch).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    gold = info["target"]
    mask = info["bounds"][:, :, 1] > 0
    subset = np.flatnonzero((gold[:, 0] >= 0) & (gold[:, 1] - gold[:, 0] < SPAN))
    total = ((len(subset) + BATCH - 1) // BATCH) * STEPS
    loss_curve = []
    step = 0
    started = perf_counter()
    for epoch in range(STEPS):
        order = rng.permutation(subset)
        losses = []
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            opt.param_groups[0]["lr"] = rate(step, total)
            opt.zero_grad(set_to_none=True)
            data = torch.from_numpy(x[rows]).to(device, dtype=torch.float32)
            allowed = torch.from_numpy(mask[rows]).to(device)
            target = torch.from_numpy(gold[rows]).long().to(device)
            logits = model(data).masked_fill(~allowed[:, :, None], -1e5)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            step += 1
        value = float(torch.stack(losses).mean())
        if not np.isfinite(value):
            raise FloatingPointError((arch, seed, epoch))
        loss_curve.append(value)
        print(
            arch, seed, epoch + 1, round(value, 4), round(perf_counter() - started, 1), flush=True
        )
    file = RUN / f"{arch}_{seed}"
    seconds = perf_counter() - started
    save_file(model.cpu().state_dict(), str(file) + ".safetensors")
    data = {
        "arch": arch,
        "seed": seed,
        "params": sum(p.numel() for p in model.parameters()),
        "usable": len(subset),
        "total": len(gold),
        "epochs": STEPS,
        "steps": step,
        "losses": loss_curve,
        "seconds": seconds,
        "device": device,
    }
    file.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


def device_name():
    return (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def load(arch, seed):
    model = make(arch)
    model.load_state_dict(load_file(RUN / f"{arch}_{seed}.safetensors"))
    return model.eval()


@torch.inference_mode()
def score(model, x, info, device):
    model = model.to(device)
    result = []
    for i in range(0, len(x), BATCH):
        batch = torch.from_numpy(x[i : i + BATCH].copy()).to(device, dtype=torch.float32)
        result.append(model(batch).cpu().numpy())
    logits = np.concatenate(result)
    if not np.isfinite(logits).all():
        raise FloatingPointError()
    logits[info["bounds"][:, :, 1] == 0] = -1e5
    return logits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHS, nargs="+", default=ARCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--device", default=device_name())
    args = parser.parse_args()
    torch.set_num_threads(4)
    RUN.mkdir(exist_ok=True, parents=True)
    x, info = inputs("train")
    for seed in args.seeds:
        for arch in args.arch:
            run(arch, seed, x, info, args.device)

"""Isolated memory scaling, from the repository root. See protocol.md."""

import argparse
import hashlib
import itertools
import json
import platform
import random
import statistics
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.effdl.associative import DIM, HEADS, delta_step

ROOT = Path(__file__).resolve().parent
LENGTHS = (16, 32, 64, 128, 256, 512, 1024)
MODES = ("unique", "overwrite")
SEEDS = (42, 43, 44)
TRAINED = ("gdn", "gdn2", "gdn_mlp")
METHODS = (*TRAINED, "delta", "attention", "fresh", "ring8")
NQUERY = 16
STREAMS = 128
STEPS = 192


class Data(NamedTuple):
    pairs: torch.Tensor  # [batch, length, K or V, heads, dim]
    queries: torch.Tensor
    labels: torch.Tensor
    age: torch.Tensor
    changed: torch.Tensor


def sample(streams, length, mode, generator):
    """The target index is hidden from every reader."""
    if mode not in MODES or length % NQUERY or length < NQUERY:
        raise ValueError((length, mode))
    nkeys = length if mode == "unique" else NQUERY
    keys = F.normalize(torch.randn(streams, nkeys, HEADS, DIM, generator=generator), dim=-1)
    labels = torch.randint(DIM, (streams, length), generator=generator)
    row = torch.arange(streams)[:, None]
    changed = torch.zeros(streams, NQUERY, dtype=torch.bool)
    if mode == "overwrite":
        order = torch.rand(streams, length // NQUERY, NQUERY, generator=generator).argsort(-1)
        keys = keys[row, order.flatten(1)]
        index = torch.arange(length - NQUERY, length).expand(streams, -1)
        if length > NQUERY:
            previous = order[:, -2].argsort(1).gather(1, order[:, -1])
            changed = labels[row, index] != labels[row, previous + length - 2 * NQUERY]
    else:
        span = length // NQUERY
        offset = torch.randint(span, (streams, NQUERY), generator=generator)
        index = span * torch.arange(NQUERY) + offset
    values = F.one_hot(labels, DIM).float().unsqueeze(2).expand(-1, -1, HEADS, -1)
    return Data(
        torch.stack((keys, values), dim=2),
        keys[row, index],
        labels[row, index],
        length - index - 1,
        changed,
    )


def evaluation_batch(length, mode, streams=STREAMS):
    seed = 910000 + 10 * length + MODES.index(mode)
    return sample(streams, length, mode, torch.Generator().manual_seed(seed))


class Gates(nn.Module):
    """From Selector.advance, with a direct map from the synthetic observation."""

    def __init__(self, arch):
        super().__init__()
        if arch not in TRAINED:
            raise ValueError(arch)
        self.width = DIM if arch == "gdn2" else 1
        self.groups = 3 if arch == "gdn2" else 2
        width = (HEADS + 1) * DIM
        self.hidden = nn.Identity()
        if arch == "gdn_mlp":
            self.hidden = nn.Sequential(nn.Linear(width, 89), nn.GELU())
            width = 89
        self.linear = nn.Linear(width, self.groups * HEADS * self.width)
        self.log_rate = nn.Parameter(torch.zeros(HEADS, 1))
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.bias.view(self.groups, HEADS, self.width)[0].fill_(-7.0)
            self.linear.bias.view(self.groups, HEADS, self.width)[1:].fill_(1.5)

    def forward(self, k, v):
        # The value is shared by the two heads. No label, age or ID beyond observed K,V.
        observation = torch.cat((k.flatten(-2), v[..., 0, :]), dim=-1)
        projected = self.linear(self.hidden(observation)).unflatten(
            -1, (self.groups, HEADS, self.width)
        )
        logits = projected.unbind(-3)
        alpha = (-self.log_rate.exp() * F.softplus(logits[0])).exp()
        erase = logits[1].sigmoid()
        write = logits[2].sigmoid() if self.groups == 3 else erase
        return alpha, erase, write


def initial(pairs, method):
    batch, length = pairs.shape[:2]
    if method in TRAINED or method == "delta":
        return pairs.new_zeros(batch, HEADS, DIM, DIM)
    capacity = min(8, length) if method == "ring8" else length
    return pairs.new_empty(batch, 2, HEADS, capacity, DIM)


def write(pairs, method, model, state, *, train=False):
    """Sequential writes. Only training batches precompute gate projections."""
    if method not in TRAINED and method != "delta":
        capacity = state.size(-2)
        for t, pair in enumerate(pairs.unbind(1)):
            state.select(-2, t % capacity).copy_(pair)
        return state
    if train:
        gates = model(*pairs.unbind(2))
        for pair, a, e, w in zip(pairs.unbind(1), *[g.unbind(1) for g in gates], strict=True):
            state = delta_step(state, *pair.unbind(1), a, e, w)
        return state
    ones = pairs.new_ones((1, 1, 1)) if method == "delta" else None
    for pair in pairs.unbind(1):
        k, v = pair.unbind(1)
        a, e, w = model(k, v) if model is not None else (ones, ones, ones)
        state = delta_step(state, k, v, a, e, w)
    return state


def read(state, queries, method, length):
    q = queries.transpose(1, 2)
    if method in TRAINED or method == "delta":
        return (q @ state).mean(1)
    k, v = state.unbind(1)
    similarity = q @ k.transpose(-2, -1)
    if method != "attention":
        same = similarity.mean(1, keepdim=True) > 0.99999
        capacity = k.size(-2)
        # When the ring wraps, order is time since the oldest surviving write.
        position = (torch.arange(capacity, device=q.device) - length) % capacity
        latest = (same * position).amax(-1, keepdim=True)
        similarity = similarity.masked_fill(same & (position < latest), -torch.inf)
    return (((32 * similarity).softmax(-1)) @ v).mean(1)


def fit(arch, seed, steps=STEPS):
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = Gates(arch)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(steps):
        parts = [sample(16, 32, m, generator) for m in MODES]
        data = Data(*[torch.cat(col) for col in zip(*parts, strict=True)])
        state = write(data.pairs, arch, model, initial(data.pairs, arch), train=True)
        scores = read(state, data.queries, arch, 32)
        loss = F.cross_entropy(scores.flatten(0, 1) * 8, data.labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    return model.eval(), losses


def train_models(out):
    weights = {}
    progress = {}
    for method in TRAINED:
        for seed in SEEDS:
            model, losses = fit(method, seed)
            label = f"{method}_{seed}"
            for k, v in model.state_dict().items():
                weights[f"{label}.{k}"] = v.numpy()
            progress[label] = {
                "parameters": sum(p.numel() for p in model.parameters()),
                "loss_first16": float(np.mean(losses[:16])),
                "loss_last16": float(np.mean(losses[-16:])),
            }
            print("trained", label, progress[label], flush=True)
    np.savez_compressed(out / "weights.npz", **weights)
    save_json(out / "training.json", progress)


def load_model(folder, method, seed, device="cpu"):
    prefix = f"{method}_{seed}."
    model = Gates(method)
    with np.load(folder / "weights.npz", allow_pickle=False) as archive:
        model.load_state_dict(
            {
                k[len(prefix) :]: torch.from_numpy(archive[k])
                for k in archive
                if k.startswith(prefix)
            }
        )
    return model.eval().to(device)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confidence(loss, seed):
    rng = np.random.default_rng(seed)
    means = rng.choice(loss, size=(2000, len(loss))).mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


@torch.inference_mode()
def accuracy(folder):
    archive = {}
    rows = []
    bins = (0, 4, 16, 64, 256, 1024)
    for length in LENGTHS:
        for mode in MODES:
            data = evaluation_batch(length, mode)
            prefix = f"{mode}_{length}"
            labels = data.labels.numpy()
            age = data.age.numpy()
            changed = data.changed.numpy()
            archive[prefix + "_labels"] = labels.astype(np.uint8)
            archive[prefix + "_age"] = age.astype(np.int16)
            archive[prefix + "_changed"] = changed
            row = {
                "mode": mode,
                "length": length,
                "queries": labels.size,
                "changed_count": int(changed.sum()),
                "age_count": [
                    int(((age >= a) & (age < b)).sum()) for a, b in itertools.pairwise(bins)
                ],
            }
            by_stream = {}
            for method in METHODS:
                predictions = []
                for seed in SEEDS if method in TRAINED else (None,):
                    model = None if seed is None else load_model(folder, method, seed)
                    state = write(data.pairs, method, model, initial(data.pairs, method))
                    scores = read(state, data.queries, method, length)
                    if not torch.isfinite(scores).all():
                        raise ValueError(f"{prefix} {method}: nonfinite scores")
                    predictions.append(scores.argmax(-1).numpy())
                pred = np.stack(predictions).astype(np.uint8)
                archive[f"{prefix}_{method}"] = pred
                correct = pred == labels
                by_stream[method] = correct.mean((0, 2))
                values = {
                    "accuracy": float(correct.mean()),
                    "seed_scores": correct.mean((1, 2)).tolist(),
                    "by_age": [],
                    "changed": float(correct[:, changed].mean()) if changed.any() else None,
                }
                for lo, hi in itertools.pairwise(bins):
                    mask = (age >= lo) & (age < hi)
                    values["by_age"].append(float(correct[:, mask].mean()) if mask.any() else None)
                row[method] = values
            for other in ("gdn", "gdn_mlp"):
                delta = by_stream["gdn2"] - by_stream[other]
                row[f"gdn2_minus_{other}"] = {
                    "delta": float(delta.mean()),
                    "ci95": confidence(delta, 67000 + length + MODES.index(mode)),
                }
            row["passes_1pp"] = (
                row["gdn2"]["accuracy"]
                >= max(row[m]["accuracy"] for m in ("attention", "fresh")) - 0.01
            )
            rows.append(row)
            print(prefix, {m: round(row[m]["accuracy"], 4) for m in METHODS}, flush=True)
    metadata = {
        "streams": STREAMS,
        "queries_per_stream": NQUERY,
        "seeds": list(SEEDS),
        "age_bins_half_open": list(bins),
        "rows": rows,
    }
    return metadata, archive


def quality(folder, verify=False, destination=None):
    metrics, raw = accuracy(folder)
    if destination is not None:
        folder = destination
    if verify:
        with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
            if set(archive) != set(raw):
                raise ValueError("Missing or unexpected predictions")
            for k, v in raw.items():
                np.testing.assert_array_equal(v, archive[k], err_msg=k)
        if metrics != json.loads((folder / "quality.json").read_text()):
            raise ValueError("Quality summary does not match replayed predictions")
        print("All labels, predictions and quality metrics reproduced.")
    else:
        np.savez_compressed(folder / "predictions.npz", **raw)
        save_json(folder / "quality.json", metrics)


def timed_call(fn, cuda):
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_bytes = torch.cuda.memory_allocated()
    start = time.perf_counter_ns()
    result = fn()
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter_ns() - start
    peak = torch.cuda.max_memory_allocated() - start_bytes if cuda else None
    return result, elapsed, peak


def setup(folder, method, data, device):
    pairs = data.pairs.to(device)
    queries = data.queries.to(device)
    model = load_model(folder, method, SEEDS[0], device) if method in TRAINED else None
    state = initial(pairs, method)
    return (
        lambda: write(pairs, method, model, state),
        lambda s: read(s, queries, method, pairs.size(1)),
    )


def measure(ops, cuda):
    put, fetch = ops
    state, write_ns, wp = timed_call(put, cuda)
    scores, read_ns, rp = timed_call(lambda: fetch(state), cuda)
    return scores, state.untyped_storage().nbytes(), write_ns, read_ns, wp, rp


@torch.inference_mode()
def benchmark(folder, device):
    cuda = device == "cuda"
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("Для этого замера нужен рантайм GPU.")
        torch.backends.cuda.matmul.allow_tf32 = False
    info = {
        "device": device,
        "processor": torch.cuda.get_device_name() if cuda else platform.processor(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
        "seed": SEEDS[0],
        "batch": 1,
        "queries": NQUERY,
        "warmups": 2,
        "repetitions": 7,
        "weights_sha256": digest(folder / "weights.npz"),
        "algorithm_sha256": digest(Path(__file__)),
        "delta_sha256": digest(Path(delta_step.__code__.co_filename)),
        "columns": [
            "mode",
            "length",
            "method",
            "state_bytes",
            "max_abs_error_vs_cpu",
            "changed_labels",
            "write_ns",
            "read_ns",
            "write_peak_extra_bytes",
            "read_peak_extra_bytes",
        ],
        "rows": [],
    }
    rng = random.Random(9246)
    for length in LENGTHS:
        for mode in MODES:
            data = evaluation_batch(length, mode, 1)
            methods = list(METHODS)
            cases = {m: setup(folder, m, data, device) for m in methods}
            reference = {}
            rows = {}
            for m in methods:
                cpu_write, cpu_read = setup(folder, m, data, "cpu")
                reference[m] = cpu_read(cpu_write())
            for rep in range(-info["warmups"], info["repetitions"]):
                rng.shuffle(methods)
                for m in methods:
                    scores, nbytes, wn, rn, wp, rp = measure(cases[m], cuda)
                    if rep < 0:
                        continue
                    if not rep:
                        actual = scores.cpu()
                        diff = float((reference[m] - actual).abs().max())
                        changed = int((reference[m].argmax(-1) != actual.argmax(-1)).sum())
                        rows[m] = [mode, length, m, nbytes, diff, changed, [], [], wp, rp]
                    rows[m][6].append(wn)
                    rows[m][7].append(rn)
                    if cuda:
                        rows[m][8] = max(wp, rows[m][8])
                        rows[m][9] = max(rp, rows[m][9])
            info["rows"].extend(rows[m] for m in METHODS)
            print(device, mode, length, flush=True)
    return info


def summarize(timing):
    """Check all measured lengths and raw timings, then calculate throughput."""
    expected = {(mode, length, m) for mode in MODES for length in LENGTHS for m in METHODS}
    table = []
    for mode, length, m, nbytes, diff, changed, wn, rn, wp, rp in timing["rows"]:
        expected.remove((mode, length, m))
        size = 256 * length if m in ("attention", "fresh") else 2048
        if nbytes != size or len(wn) != 7 or len(rn) != 7 or min(wn + rn) <= 0:
            raise ValueError(f"Unexpected size or timing at {length} {mode} {m}")
        if timing["device"] == "cuda" and (min(wp, rp) < 0 or not timing["processor"]):
            raise ValueError("Missing GPU peak")
        if not (0 <= diff <= 2e-4) or changed:
            raise ValueError(f"CPU parity check failed for {mode} {length} {m}: {diff}, {changed}")
        w, r = statistics.median(wn) / 1e9, statistics.median(rn) / 1e9
        table.append(
            {
                "mode": mode,
                "length": length,
                "method": m,
                "state_bytes": nbytes,
                "write_ms": 1000 * w,
                "read_us": 1e6 * r,
                "writes_per_s": length / w,
                "queries_per_s": NQUERY / r,
            }
        )
    if expected:
        raise ValueError("Incomplete series")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--verify", action="store_true")
    choice.add_argument("--timing-only", action="store_true")
    choice.add_argument("--quality-only", action="store_true")
    choice.add_argument("--train", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    if args.train:
        torch.use_deterministic_algorithms(True)
        train_models(folder)
        torch.use_deterministic_algorithms(False)
    source = folder if (folder / "weights.npz").exists() else ROOT
    if not args.timing_only:
        quality(source, verify=args.verify, destination=folder if not args.verify else None)
    if args.quality_only:
        return
    target = folder / f"{args.device}.json"
    if args.verify:
        timing = json.loads(target.read_text())
        if timing["device"] != args.device:
            raise ValueError("Device mismatch")
        if timing["weights_sha256"] != digest(source / "weights.npz"):
            raise ValueError("Weights changed")
        if timing["algorithm_sha256"] != digest(Path(__file__)):
            raise ValueError("Benchmark source changed")
        if timing["delta_sha256"] != digest(Path(delta_step.__code__.co_filename)):
            raise ValueError("Memory source changed")
        if json.loads((folder / f"{args.device}_summary.json").read_text()) != summarize(timing):
            raise ValueError("Invalid throughput summary")
        print("Timing metadata, parity and summaries verified.")
        return
    timing = benchmark(source, args.device)
    save_json(target, timing)
    save_json(folder / f"{args.device}_summary.json", summarize(timing))


if __name__ == "__main__":
    main()

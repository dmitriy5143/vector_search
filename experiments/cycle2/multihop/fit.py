"""Fit or replay four graph selectors with identical supervision and shared rollout."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scripts.chain_fit import BATCH, EPOCHS, SEEDS, fit, infer
from src.effdl.associative import DIM, HEADS
from src.effdl.chain import ChainSelector

from .features import D, E
from .sources import CACHE, SOURCES

HERE = Path(__file__).parent
STEPS = 4
PRIMARY = "strength"
BASE = "graph_contrast"
MODELS = (PRIMARY, BASE, "graph_attention", "graph_mlp")
CONTROLS = ("no_strength", "zero")
FIELDS = ("ids", "valid", "gold", "group", "fresh")


class StrengthGDN2(ChainSelector):
    """Condition the history readout on the pre-normalization RMS of each head."""

    def __init__(self):
        super().__init__(BASE, D, E)
        self.strength = torch.nn.Parameter(torch.zeros(2, HEADS))
        self.enabled = True

    def read(self, encoded, state):
        if state is None or not self.enabled:
            return super().read(encoded, state)
        q = encoded[2].transpose(1, 2)
        z = ((q @ state) * (DIM**-0.5)).transpose(1, 2)
        log_rms = (z.square().mean(-1) + self.norm.eps).log() * 0.5
        a, b = self.strength.unbind()
        factor = 2 * torch.sigmoid(a * log_rms + b)
        return (self.norm(z) * factor.unsqueeze(-1)).flatten(2) * encoded[5]


def init(model, seed):
    torch.manual_seed(seed)
    return StrengthGDN2() if model == PRIMARY else ChainSelector(model, D, E)


def inputs(sample, stats):
    mean, std = stats
    x = np.clip((sample["x"] - mean) / std, -6, 6)
    x[~sample["valid"]] = 0
    return tuple(torch.from_numpy(a) for a in (x, sample["edges"], sample["valid"]))


def checksum(sample):
    h = hashlib.sha256()
    for key in sorted(sample):
        a = sample[key]
        h.update(f"{key} {a.shape} {a.dtype.str}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def predict(nets, dev, mode="full"):
    return np.stack(
        [
            infer(models, dev, STEPS, mode).astype("u1")
            for models in [[net] for net in nets] + [nets]
        ]
    )


def run(task, cache, replay=False, out=HERE):
    root = Path(cache) / task
    start = time.monotonic()
    with np.load(root / "train.npz") as a, np.load(root / "dev.npz") as b:
        train, dev = dict(a), dict(b)
    if len(train["ids"]) != 6000 or np.intersect1d(train["ids"], dev["ids"]).size:
        raise ValueError("Invalid training split")
    x = train["x"][train["valid"]].astype("f8")
    stats = np.stack([x.mean(0), x.std(0).clip(min=1e-5)]).astype("f4")
    data = inputs(train, stats)
    evaluation = inputs(dev, stats)
    file = out / f"{task}.npz"
    suffix = file.with_suffix(".safetensors")
    log_path = file.with_suffix(".json")
    archive = {key: dev[key] for key in FIELDS}
    weights = load_file(suffix) if replay else {}
    log = {
        "train_sha256": checksum(train),
        "dev_sha256": checksum(dev),
        "task": task,
        "data": json.loads((root / "data.json").read_text()),
        "protocol_sha256": hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest(),
        "features": [D, E],
        "steps": STEPS,
        "seeds": list(SEEDS),
        "batch": BATCH,
        "epochs": EPOCHS,
        "models": {},
    }
    if replay:
        expected = json.loads(log_path.read_text())
        for key in set(log) - {"models"}:
            if log[key] != expected[key]:
                raise ValueError(f"{task}: changed {key}")
        np.testing.assert_array_equal(stats, weights["stats"].numpy())
    else:
        weights["stats"] = torch.from_numpy(stats)
    for model in MODELS:
        nets = []
        for seed in SEEDS:
            net = init(model, seed)
            prefix = f"{model}.{seed}."
            if replay:
                net.load_state_dict(
                    {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
                )
            else:
                curve = fit(net, data, train["gold"], None, seed, STEPS)
                weights.update({prefix + k: v for k, v in net.state_dict().items()})
                record = {"parameters": sum(p.numel() for p in net.parameters()), "losses": curve}
                if model == PRIMARY:
                    record["strength"] = net.strength.detach().tolist()
                log["models"][f"{model}.{seed}"] = record
            nets.append(net.eval())
            print(task, model, seed, round(time.monotonic() - start, 1), flush=True)
        archive[model] = predict(nets, evaluation)
        if model == PRIMARY:
            archive["zero"] = predict(nets, evaluation, mode="zero")
            for net in nets:
                net.enabled = False
            archive["no_strength"] = predict(nets, evaluation)
    if replay:
        with np.load(file) as saved:
            for key, arr in archive.items():
                np.testing.assert_array_equal(arr, saved[key])
        print(task, "replay matched all predictions", flush=True)
    else:
        save_file(weights, suffix)
        np.savez_compressed(file, **archive)
        log_path.write_text(json.dumps(log, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--task", choices=SOURCES)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        help="Training writes to CACHE/run by default. Replay reads archived files by default.",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out = args.output or (HERE if args.replay else args.cache / "run")
    if not args.replay:
        out.mkdir(parents=True, exist_ok=True)
    for task in [args.task] if args.task else SOURCES:
        run(task, args.cache, args.replay, out)

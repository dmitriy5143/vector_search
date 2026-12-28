"""Latency and persistent decoding state. A CPU experiment, separate from the MPS training run."""

import json
from time import perf_counter_ns

import numpy as np
import torch

from src.experiment.encoder import Encoder

from .features import WIDTH, examples
from .features import inputs as encode
from .train import ARCHS, RUN, load

LENGTHS = (32, 64, 128, 256, 512, 1024, 2048)


def times(call, repeats):
    for _ in range(5):
        call()
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        call()
        samples.append((perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": float(np.median(samples)),
        "p90_ms": float(np.quantile(samples, 0.9)),
        "repeats": repeats,
    }


def measure(model, x):
    def forward():
        with torch.inference_mode():
            model(x)

    def backward():
        model.zero_grad(set_to_none=True)
        model(x).square().mean().backward()

    model.eval()
    state = model.state_bytes(x)
    f = times(forward, 35)
    model.train()
    fb = times(backward, 20)
    return {"forward": f, "forward_backward": fb, "state_bytes": int(state)}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(2025)
    results = {
        "threads": 2,
        "device": "cpu",
        "dtype": "float32",
        "batch": 1,
        "seed": 42,
        "times": {},
    }
    models = {k: load(k, 42) for k in ARCHS}
    for length in LENGTHS:
        x = torch.randn(1, length, WIDTH)
        results["times"][length] = {k: measure(model, x) for k, model in models.items()}
        print(
            length,
            [
                round(entry["forward"]["median_ms"], 3)
                for entry in results["times"][length].values()
            ],
            flush=True,
        )
    # Frozen front-end, actual questions. Includes tokenization, E5 and alignment.
    encoder = Encoder(device="cpu")
    rows, docs, _ = examples("adaptive")
    ids = iter(range(69))

    def process():
        i = next(ids)
        encode(encoder, [rows[i]["question"]], [docs[i]], 128)

    results["e5_real_128"] = times(process, 64)
    (RUN / "profile.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

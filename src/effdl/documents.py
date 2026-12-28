"""Can the same EffDL architecture identify documents among hard negatives?"""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from src.experiment.evaluate import OUT
from src.experiment.frontier_rank import rankings
from src.experiment.metrics import paired

from .train import ARCHS, BATCH, LR, RUN, SEEDS, device_name, inputs, make, rate

EPOCHS = 2


def relevance(logits, valid):
    # Log-mean-exp over non-padding positions, with two evidence channels.
    scores = logits[..., 0] - logits[..., 1]
    return (
        torch.logsumexp(scores.masked_fill(~valid, -1e5), dim=1)
        - valid.sum(1).float().clamp_min(1).log()
    )


def objective(values):
    positive, negative = values.chunk(2)
    pointwise = (F.softplus(-positive) + F.softplus(negative)) * 0.5
    preference = F.softplus(negative - positive)
    return (pointwise + preference).mean()


def train(arch, seed, features, masks, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make(arch).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    n = len(features[0])
    total = EPOCHS * ((n + BATCH - 1) // BATCH)
    losses = []
    step = 0
    start = perf_counter()
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        batch_losses = []
        for j in range(0, n, BATCH):
            idx = order[j : j + BATCH]
            x = torch.from_numpy(np.concatenate([m[idx] for m in features])).to(
                device, dtype=torch.float32
            )
            valid = torch.from_numpy(np.concatenate([m[idx] for m in masks])).to(device)
            optimizer.param_groups[0]["lr"] = rate(step, total)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(relevance(model(x), valid))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            batch_losses.append(loss.detach())
        losses.append(float(torch.stack(batch_losses).mean()))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError((arch, seed))
        print(
            arch,
            seed,
            epoch + 1,
            round(losses[-1], 4),
            round(perf_counter() - start, 1),
            flush=True,
        )
    file = RUN / f"document_{arch}_{seed}"
    save_file(model.cpu().eval().state_dict(), str(file) + ".safetensors")
    file.with_suffix(".json").write_text(
        json.dumps(
            {
                "arch": arch,
                "seed": seed,
                "pairs": n,
                "steps": step,
                "losses": losses,
                "seconds": perf_counter() - start,
                "device": device,
            },
            indent=2,
        )
        + "\n"
    )
    return model


@torch.inference_mode()
def predict(model, x, mask, device):
    values = []
    model = model.to(device).eval()
    for j in range(0, len(x), BATCH):
        batch = torch.from_numpy(x[j : j + BATCH].copy()).to(device, dtype=torch.float32)
        valid = torch.from_numpy(mask[j : j + BATCH]).to(device)
        values.append(relevance(model(batch), valid).cpu().numpy())
    logits = np.concatenate(values).reshape(-1, 6)
    if not np.isfinite(logits).all():
        raise FloatingPointError("Nonfinite document scores")
    return logits


def summarize(ordered):
    ref = np.load(OUT / "retrieval_top10.npz")
    gold = ref["gold"]
    data = dict(np.load(OUT / "local_cascade.npz"))
    routed = np.flatnonzero(data["depth"] > 0)
    hits = {}
    stats = {}
    for name, logits in ordered.items():
        one = [rankings(data, routed, a)[:, 0] == gold for a in logits]
        ens = rankings(data, routed, logits.mean(axis=0))[:, 0] == gold
        hits[name] = ens
        stats[name] = {
            "all": float(ens.mean()),
            "routed": float(ens[routed].mean()),
            "individual": [float(v[routed].mean()) for v in one],
        }
    for name in hits:
        stats[name]["routed_vs_full"] = paired(
            hits[name][routed], hits["full_attn"][routed], gold[routed]
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHS, nargs="+", default=ARCHS)
    parser.add_argument("--device", default=device_name())
    args = parser.parse_args()
    torch.set_num_threads(3)
    train_sets = [inputs(s) for s in ("train", "negative")]
    np.testing.assert_array_equal(train_sets[0][1]["qid"], train_sets[1][1]["qid"])
    assert np.all(train_sets[0][1]["doc"] != train_sets[1][1]["doc"])
    features = [v[0] for v in train_sets]
    masks = [v[1]["bounds"][:, :, 1] > 0 for v in train_sets]
    valid, info = inputs("routed")
    data = dict(np.load(OUT / "local_cascade.npz"))
    rows = np.flatnonzero(data["depth"] > 0)
    np.testing.assert_array_equal(data["ids"][rows, :6].ravel(), info["doc"])
    for name in args.arch:
        outputs = []
        for seed in SEEDS:
            model = train(name, seed, features, masks, args.device)
            outputs.append(predict(model, valid, info["bounds"][:, :, 1] > 0, args.device))
        np.save(RUN / f"routed_{name}.npy", np.stack(outputs))
        print(
            name,
            np.mean(
                data["ids"][rows, np.mean(outputs, axis=0).argmax(1)]
                == np.load(OUT / "retrieval_top10.npz")["gold"][rows]
            ),
            flush=True,
        )
    paths = {name: RUN / f"routed_{name}.npy" for name in ARCHS}
    if all(p.exists() for p in paths.values()):
        summary = summarize({key: np.load(p) for key, p in paths.items()})
        (RUN / "document_results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

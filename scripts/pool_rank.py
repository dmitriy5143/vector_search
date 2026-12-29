"""One gold document per list. Reselect six of the original fifty before BGE."""

import argparse
import json
import math

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from src.effdl.model import build_model
from src.effdl.train import RUN, SEEDS, device_name
from src.experiment.data import CACHE
from src.experiment.metrics import paired

FILE = RUN / "pool_rank.npz"
WEIGHTS = FILE.with_suffix(".safetensors")
REPORT = FILE.with_suffix(".json")
ARCHS = ("mlp", "full_attn", "gated_deltanet")
BATCH = 256


class Pool(nn.Module):
    """One shared network reads both orders. MLP receives one row in isolation."""

    def __init__(self, arch, width):
        super().__init__()
        self.arch = arch
        if arch == "mlp":
            self.net = nn.Sequential(
                nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 1)
            )
        else:
            self.net = build_model(arch, width, outputs=1, width=32, layers=1)

    def forward(self, x, bias=None):
        if self.arch == "mlp":
            return self.net(x).squeeze(-1)
        both = torch.cat((x, x.flip(1)))
        if bias is None:
            logits = self.net(both)
        else:
            if self.arch != "gated_deltanet":
                raise ValueError("beta requires GDN")
            z = torch.cat((bias, bias.flip(1))).unsqueeze(-1)
            handle = self.net.blocks[0].mixer.inner.b_proj.register_forward_hook(
                lambda _module, _args, y: y + z
            )
            try:
                logits = self.net(both)
            finally:
                handle.remove()
        left, right = logits.squeeze(-1).chunk(2)
        return (left + right.flip(1)) / 2


def messages(blend, graph):
    """Common-neighbour signal conditional on the strength of the source."""
    p = np.exp(10 * (blend - blend.max(axis=1, keepdims=True)))
    weighted = graph.astype(np.float32) * p[:, None, :]
    mean = weighted.sum(2) / p.sum(1, keepdims=True)
    strongest = weighted.max(2)
    return np.stack((mean, strongest), axis=2)


def data(split):
    with np.load(CACHE / f"pool_{split}.npz") as source:
        x = source["x"]
        ids, gold = source["ids"], source["gold"]
        if split == "validation":
            with np.load(RUN.parent / "local_cascade.npz") as pool:
                np.testing.assert_array_equal(ids, pool["ids"])
            with np.load(RUN.parent / "retrieval_top10.npz") as ref:
                np.testing.assert_array_equal(source["qid"], ref["qid"])
                np.testing.assert_array_equal(gold, ref["gold"])
        extra = messages(x[:, :, 0], source["graph"])
        return np.concatenate([x, extra], axis=2), ids == gold[:, None]


def fit(model, x, y, seed, batch_size=BATCH):
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(4):
        epoch = []
        order = rng.permutation(len(y))
        for start in range(0, len(order), batch_size):
            rows = torch.as_tensor(order[start : start + batch_size], device=x.device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[rows]), y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch.append(loss.detach() * len(rows))
        losses.append(float(torch.stack(epoch).sum() / len(y)))
    return losses


@torch.inference_mode()
def infer(model, x, bias=None):
    logits = torch.cat(
        [
            model(x[i : i + BATCH], None if bias is None else bias[i : i + BATCH])
            for i in range(0, len(x), BATCH)
        ]
    )
    if not torch.isfinite(logits).all():
        raise FloatingPointError()
    return logits.cpu().numpy()


def ordering(scores):
    avg = np.mean(scores, axis=0)
    return np.argsort(-np.stack([*scores, avg]), axis=-1, kind="stable").astype(np.uint8)


def summarize(orders):
    with (
        np.load(RUN.parent / "local_cascade.npz") as pool,
        np.load(RUN.parent / "retrieval_top10.npz") as ref,
    ):
        ids, gold = pool["ids"], ref["gold"]
        route = pool["depth"] > 0
        b = np.sort(pool["logits"][:, :6], axis=1)
        hard = route & (b[:, -1] - b[:, -2] < 3)
    correct = ids == gold[:, None]
    outcomes = {"hybrid": correct[:, :6].any(1)}
    first = {"hybrid": correct[:, 0]}
    individual = {}
    for name, order in orders.items():
        np.testing.assert_equal(order.shape, (len(SEEDS) + 1, *ids.shape))
        if not (np.sort(order, axis=-1) == np.arange(50)).all():
            raise ValueError("Not a permutation")
        hit = np.take_along_axis(correct[None, :, :], order, axis=2)
        outcomes[name] = hit[-1, :, :6].any(1)
        first[name] = hit[-1, :, 0]
        individual[name] = hit[:-1, :, :6].any(2)
    results = {}
    for key, mask in [("routed", route), ("all", np.ones(len(gold), bool)), ("hard", hard)]:
        summary = {}
        for name, val in outcomes.items():
            summary[name] = {"hits6": int(val[mask].sum()), "hits1": int(first[name][mask].sum())}
            if name in individual:
                summary[name]["seeds6"] = individual[name][:, mask].sum(1).tolist()
        pairs = [(name, "hybrid") for name in orders]
        for suffix in ("", "_graph"):
            base = "gated_deltanet" + suffix
            pairs.extend([(base, v + suffix) for v in ("mlp", "full_attn")])
            pairs.append((base + "_permuted", base))
        pairs.extend([(a + "_graph", a) for a in ARCHS])
        pairs.append(("gated_deltanet_beta", "gated_deltanet"))
        results[key] = {
            "n": int(mask.sum()),
            "present": int(correct[mask].any(1).sum()),
            "methods": summary,
            "paired6": {
                a + " - " + b: paired(
                    outcomes[a][mask].astype(float), outcomes[b][mask].astype(float), gold[mask]
                )
                for a, b in pairs
            },
        }
    return results


def run(device, replay=False):
    weights = load_file(WEIGHTS) if replay else {}
    if not replay:
        train, targets = data("train")
        keep = targets.any(1)
        train = train[keep]
        target = torch.from_numpy(targets[keep].argmax(1)).to(device)
        weights["mean"] = torch.tensor(train.mean((0, 1), dtype=np.float64), dtype=torch.float32)
        weights["scale"] = torch.tensor(
            train.std((0, 1), dtype=np.float64).clip(min=1e-6), dtype=torch.float32
        )
    validation, _ = data("validation")
    signal = validation[:, :, -2]
    signal = signal - signal.mean(axis=1, keepdims=True)
    bias = torch.from_numpy(
        math.log(2) * signal / np.maximum(np.abs(signal).max(axis=1, keepdims=True), 1e-8)
    ).to(device)

    def normalize(x):
        return ((torch.from_numpy(x) - weights["mean"]) / weights["scale"]).clamp(-8, 8).to(device)

    if not replay:
        train = normalize(train)
    val = normalize(validation)
    perms = np.random.default_rng(20261230).random(val.shape[:2]).argsort(axis=1)
    ix = torch.from_numpy(perms).to(device)[:, :, None].expand_as(val)
    metadata = {}
    orders = {}
    for graph in (False, True):
        for arch in ARCHS:
            name = arch + ("_graph" if graph else "")
            selected = slice(None) if graph else slice(None, -2)
            x = val[:, :, selected]
            variants = {name: []}
            if arch == "gated_deltanet":
                variants[name + "_permuted"] = []
                if not graph:
                    variants[name + "_beta"] = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = Pool(arch, x.shape[2]).to(device)
                prefix = f"{name}.{seed}."
                if not replay:
                    curve = fit(model, train[:, :, selected], target, seed)
                    metadata[name + str(seed)] = {
                        "params": sum(p.numel() for p in model.parameters()),
                        "loss": curve,
                    }
                    weights.update(
                        {prefix + k: v.cpu().contiguous() for k, v in model.state_dict().items()}
                    )
                else:
                    model.load_state_dict(
                        {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
                    )
                model.eval()
                variants[name].append(infer(model, x))
                if arch == "gated_deltanet":
                    z = infer(model, x.gather(1, ix[:, :, selected]))
                    variants[name + "_permuted"].append(
                        np.take_along_axis(z, perms.argsort(1), axis=1)
                    )
                    if not graph:
                        variants[name + "_beta"].append(infer(model, x, bias))
            orders.update({k: ordering(v) for k, v in variants.items()})
            print(name, flush=True)
    if replay:
        np.testing.assert_equal(dict(np.load(FILE)), orders)
        print("Replayed pool inference.")
        return
    report = {
        "device": device,
        "seeds": list(SEEDS),
        "training": metadata,
        "train_usable": int(keep.sum()),
        "results": summarize(orders),
    }
    save_file(weights, WEIGHTS)
    np.savez_compressed(FILE, **orders)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["results"]["routed"]["methods"])


def verify():
    np.testing.assert_equal(
        summarize(dict(np.load(FILE))), json.loads(REPORT.read_text())["results"]
    )
    print("All pool rankings verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.verify:
        verify()
    else:
        run(args.device, args.replay)

"""Fit sequential evidence selectors from fixed, text-only candidate features."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from src.effdl.associative import ARCHS, STEPS, Selector, rollout
from src.effdl.train import SEEDS, device_name

OUT = Path("results/associative")
BATCH = 128
EPOCHS = 6
TASKS = ("multiq", "musique")


def dataset(task, variant="primary"):
    def read(s):
        with np.load(f".cache/assoc_{s}.npz") as f:
            data = dict(f)
        for key in ("x", "edges"):
            if not np.isfinite(data[key]).all():
                raise ValueError(f"{key} must be finite")
        if np.any(data["valid"].sum(1) < STEPS) or np.any(data["gold"] & ~data["valid"]):
            raise ValueError("Invalid pool")
        if variant == "no_links":
            data["edges"].fill(0)
        return data

    if task == "multiq":
        data = read(task)
        if variant == "semantic":
            with np.load(".cache/assoc_semantic.npz") as extra:
                for key in ("x", "edges", "names", "edge_names"):
                    values = extra[key]
                    if key in ("x", "edges") and not np.isfinite(values).all():
                        raise ValueError(f"{key} must be finite")
                    data[key] = np.concatenate((data[key], values), axis=-1)
        return data, data, data["fold"]
    a, b = read("musique_train"), read("musique_dev")
    for key in ("names", "edge_names"):
        np.testing.assert_array_equal(a[key], b[key])
    return a, b, np.zeros(len(b["x"]), dtype=int)


def stats(data, idx):
    values = data["x"][idx][data["valid"][idx]]
    valid = data["valid"][idx]
    mask = valid[:, :, None] & valid[:, None, :]
    links = data["edges"][idx][mask]
    return {
        key: torch.tensor(value, dtype=torch.float32)
        for key, value in {
            "mean": values.mean(0, dtype=np.float64),
            "std": values.std(0, dtype=np.float64).clip(min=1e-5),
            "scale": np.sqrt(np.mean(np.square(links), axis=0, dtype=np.float64)).clip(min=0.05),
        }.items()
    }


def transform(data, idx, norm, device):
    x = ((data["x"][idx] - norm["mean"].numpy()) / norm["std"].numpy()).clip(-8, 8)
    links = (data["edges"][idx] / norm["scale"].numpy()).clip(-8, 8)
    return tuple(torch.from_numpy(a).to(device) for a in (x, links, data["valid"][idx]))


def traces(valid, gold, prior, rng):
    """Only for training. Mix in hard non-supports before the last correct choice."""
    n = len(valid)
    free = valid.copy()
    actions = []
    goals = []
    for t in range(STEPS):
        positives = free & gold
        remaining = positives.sum(1)
        goals.append(positives / np.maximum(remaining[:, None], 1))
        hard = free & ~gold
        distract = (rng.random(n) < 0.35) & (remaining < STEPS - t) & hard.any(1)
        want = np.where(((remaining > 0) & ~distract)[:, None], positives, hard)
        # Randomize ties and draw among top-scoring distractors.
        jitter = rng.gumbel(size=free.shape) * np.where(positives, 0.01, 0.095)
        choice = np.where(want, prior + jitter, -np.inf).argmax(1)
        free[np.arange(n), choice] = False
        actions.append(choice)
    return np.stack(actions, 1), np.stack(goals, 1).astype(np.float32)


def online_targets(actions, gold):
    idx = torch.arange(gold.size(-1), device=gold.device)
    chosen = (idx == actions.unsqueeze(-1)).float()
    previous = chosen.cumsum(1) - chosen
    remain = gold[:, None, :].float() * (1 - previous)
    return remain / remain.sum(2, keepdim=True).clamp_min(1)


def fit(net, features, y, prior, seed, *, online=False):
    device = features[0].device
    rng = np.random.default_rng(seed)
    valid = features[2].cpu().numpy()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    labels = torch.from_numpy(y).to(device)
    curve = []
    for _ in range(EPOCHS):
        actions, goals = traces(valid, y, prior, rng)
        # Keep identical batch order by consuming the same RNG stream for both runs.
        if not online:
            actions = torch.from_numpy(actions).to(device)
            goals = torch.from_numpy(goals).to(device)
        order = rng.permutation(len(y))
        steps = []
        for start in range(0, len(order), BATCH):
            idx = torch.from_numpy(order[start : start + BATCH]).to(device)
            batch = [a.index_select(0, idx) for a in features]
            opt.zero_grad(set_to_none=True)
            if online:
                picks, z = rollout([net], *batch)
                target = online_targets(picks, labels.index_select(0, idx))
            else:
                _, z = rollout([net], *batch, teacher=actions.index_select(0, idx))
                target = goals.index_select(0, idx)
            cost = -(F.log_softmax(z, -1) * target).sum(-1)
            loss = (cost.sum(1) / target.sum((1, 2)).clamp_min(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            steps.append(loss.detach() * len(idx))
        curve.append(float(torch.stack(steps).sum() / len(y)))
    if not np.isfinite(curve).all():
        raise FloatingPointError(curve)
    return curve


@torch.inference_mode()
def infer(nets, features, mode="full"):
    arrays = []
    for i in range(0, len(features[0]), BATCH):
        top, z = rollout(nets, *(f[i : i + BATCH] for f in features), mode=mode)
        if not torch.isfinite(z).all():
            raise FloatingPointError("Non-finite selection logits")
        arrays.append(top.cpu().numpy())
    return np.concatenate(arrays)


def select_weights(weights, prefix):
    return {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}


def run(task, device, replay=False, root=OUT, variant="primary"):
    if variant != "primary":
        root = root / variant
    train, dev, fold = dataset(task, variant)
    root.mkdir(exist_ok=True, parents=True)
    file = root / f"{task}.npz"
    weight_file = file.with_suffix(".safetensors")
    weights = load_file(weight_file) if replay else {}
    archive = {key: dev[key] for key in ("rows", "valid", "gold", "initial")}
    archive["fold"] = fold
    archive["group"] = dev.get("group", dev["rows"])
    log = {
        "task": task,
        "variant": variant,
        "device": device,
        "seeds": list(SEEDS),
        "batch": BATCH,
        "epochs": EPOCHS,
        "names": dev["names"].tolist(),
        "edge_names": dev["edge_names"].tolist(),
        "training_rows": len(train["rows"]),
        "models": {},
    }
    n = len(fold)
    for i in np.unique(fold):
        test = fold == i
        learn = ~test if task == "multiq" else np.ones(len(train["x"]), bool)
        if task == "multiq" and np.intersect1d(dev["group"][learn], dev["group"][test]).size:
            raise ValueError("Group leakage")
        prefix = f"fold{i}."
        if replay:
            norm = select_weights(weights, prefix + "norm.")
        else:
            norm = stats(train, learn)
            weights.update({prefix + "norm." + k: v for k, v in norm.items()})
            inputs = transform(train, learn, norm, device)
            index = 1 if task == "multiq" else 10
            prior = train["x"][learn, :, index]
        features = transform(dev, test, norm, device)
        for arch in ARCHS:
            started = perf_counter()
            nets = []
            archive.setdefault(arch, np.empty((len(SEEDS) + 1, n, STEPS), np.int16))
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                model = Selector(arch, features[0].size(-1), features[1].size(-1)).to(device)
                key = prefix + arch + "." + str(seed) + "."
                if replay:
                    model.load_state_dict(select_weights(weights, key))
                else:
                    curve = fit(
                        model,
                        inputs,
                        train["gold"][learn],
                        prior,
                        seed,
                        online=variant != "primary",
                    )
                    log["models"][key[:-1]] = {
                        "loss": curve,
                        "params": sum(p.numel() for p in model.parameters()),
                    }
                    weights.update(
                        {
                            key + k: v.detach().cpu().contiguous()
                            for k, v in model.state_dict().items()
                        }
                    )
                nets.append(model.eval())
                archive[arch][j, test] = infer([model], features)
            archive[arch][-1, test] = infer(nets, features)
            if nets[0].history:
                for mode in ("zero", "last"):
                    archive.setdefault(arch + "_" + mode, np.empty((n, STEPS), np.int16))[test] = (
                        infer(nets, features, mode)
                    )
            print(task, i, arch, round(perf_counter() - started, 2), flush=True)
    if replay:
        np.testing.assert_equal(archive, dict(np.load(file)))
        print("Replayed all selection decisions", task)
    else:
        save_file(weights, weight_file)
        np.savez_compressed(file, **archive)
        file.with_suffix(".training.json").write_text(
            json.dumps(log, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--device", default=device_name())
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--variant", choices=("primary", "online", "semantic", "no_links"), default="primary"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name in args.task:
        if name == "musique" and args.variant == "semantic":
            continue
        run(name, args.device, args.replay, variant=args.variant)

"""Fit (or replay) ten matched evidence selectors, with train-only normalization."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scripts import assoc_fit as old
from scripts.chain_config import CONTROLS, MODELS, OUT, STEPS
from src.effdl.chain import ChainSelector, objectives, select

PRIOR = {"multiq": "semantic", "musique": "online"}
PRETRAINED = ("gdn", "gdn2", "mlp", "attention")
BATCH, EPOCHS, SEEDS = old.BATCH, old.EPOCHS, old.SEEDS
WEIGHT = 0.25


def dataset(task):
    if task in PRIOR:
        train, dev, fold = old.dataset(task, PRIOR[task])
        if task == "musique":
            dev["group"] = np.load(".cache/chain_musique_groups.npy")
    else:
        train, dev = (
            dict(np.load(f".cache/chain_{task}_{split}.npz")) for split in ("train", "dev")
        )
        fold = np.zeros(len(dev["rows"]), dtype=int)
    for k in ("names", "edge_names"):
        np.testing.assert_array_equal(train[k], dev[k])
    for d in (train, dev):
        n, c = d["valid"].shape
        if d["x"].shape != (n, c, len(d["names"])) or d["edges"].shape != (
            n,
            c,
            c,
            len(d["edge_names"]),
        ):
            raise ValueError("Inconsistent inputs")
        if not all(np.isfinite(d[k]).all() for k in ("x", "edges")):
            raise ValueError("Non-finite features")
        if (
            (d["valid"].sum(1) < STEPS[task]).any()
            or (d["gold"] & ~d["valid"]).any()
            or (d["gold"].sum(1) > STEPS[task]).any()
        ):
            raise ValueError("Invalid selection budget or labels")
    return train, dev, fold


def fit(net, inputs, labels, prior, seed, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    y = torch.from_numpy(labels).to(inputs[0].device)
    curve = []
    for _ in range(EPOCHS):
        if prior is not None:
            # Consume the exact old trajectory draws to match the batch schedule.
            old.traces(inputs[2].cpu().numpy(), labels, prior, rng)
        order = rng.permutation(len(labels))
        losses = []
        for start in range(0, len(order), BATCH):
            idx = torch.from_numpy(order[start : start + BATCH]).to(y.device)
            x, edges, valid = (a.index_select(0, idx) for a in inputs)
            opt.zero_grad(set_to_none=True)
            selected, z = select([net], x, edges, valid, steps)
            base, aux = objectives(
                z, selected, valid, y.index_select(0, idx), negatives=3 if net.contrast else 0
            )
            loss = base + WEIGHT * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(torch.stack([base.detach(), aux.detach()]) * len(idx))
        curve.append((torch.stack(losses).sum(0) / len(order)).tolist())
    if not np.isfinite(curve).all():
        raise FloatingPointError(curve)
    return curve


@torch.inference_mode()
def infer(nets, features, steps, mode="full"):
    result = []
    for i in range(0, len(features[0]), BATCH):
        top, z = select(nets, *(f[i : i + BATCH] for f in features), steps, mode)
        if not torch.isfinite(z).all():
            raise FloatingPointError("Non-finite logits")
        result.append(top.cpu().numpy())
    return np.concatenate(result)


def run(task, device, replay=False, root=OUT):
    train, dev, fold = dataset(task)
    root.mkdir(exist_ok=True, parents=True)
    file = root / f"{task}.npz"
    suffix = file.with_suffix(".safetensors")
    archive = {
        k: dev[k]
        for k in ("rows", "group", "gold", "valid", "initial", "fresh_support", "depth")
        if k in dev
    }
    archive["fold"] = fold
    weights = load_file(suffix) if replay else {}
    previous = {}
    if task in PRIOR:
        past = old.OUT / PRIOR[task] / file.name
        previous = load_file(past.with_suffix(".safetensors"))
        with np.load(past) as ref:
            for k in ("rows", "gold", "valid", "initial", "fold"):
                np.testing.assert_array_equal(archive[k], ref[k])
    steps = STEPS[task]
    n = len(fold)
    log = {
        "task": task,
        "device": device,
        "seeds": SEEDS,
        "batch": BATCH,
        "epochs": EPOCHS,
        "steps": steps,
        "contrast_weight": WEIGHT,
        "temperature": 0.5,
        "negatives": 3,
        "seed_curve_columns": ["cross_entropy", "contrast"],
        "training_rows": len(train["x"]),
        "names": dev["names"].tolist(),
        "edge_names": dev["edge_names"].tolist(),
        "input_sha256": {
            s: {
                k: hashlib.sha256(np.ascontiguousarray(d[k])).hexdigest()
                for k in ("x", "edges", "gold", "valid", "rows")
            }
            for s, d in (("train", train), ("dev", dev))
        },
        "models": {},
    }
    if replay:
        saved = json.loads(file.with_suffix(".training.json").read_text())
        if saved["input_sha256"] != log["input_sha256"]:
            raise ValueError("Input cache changed")
    for i in np.unique(fold):
        test = fold == i
        learn = ~test if task == "multiq" else np.ones(len(train["x"]), bool)
        if task == "multiq" and np.intersect1d(dev["group"][learn], dev["group"][test]).size:
            raise ValueError("Shared training groups")
        prefix = f"fold{i}."
        prior = None
        if replay:
            norm = old.select_weights(weights, prefix + "norm.")
        else:
            norm = old.stats(train, learn)
            weights.update({prefix + "norm." + k: v for k, v in norm.items()})
            if previous:
                for k, v in norm.items():
                    torch.testing.assert_close(v, previous[prefix + "norm." + k], rtol=0, atol=0)
                prior = train["x"][learn, :, 1 if task == "multiq" else 10]
            inputs = old.transform(train, learn, norm, device)
        features = old.transform(dev, test, norm, device)
        for name in MODELS:
            start = perf_counter()
            nets = []
            archive.setdefault(name, np.empty((len(SEEDS) + 1, n, steps), np.int16))
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                net = ChainSelector(name, features[0].size(-1), features[1].size(-1)).to(device)
                key = prefix + name + "." + str(seed) + "."
                reuse = bool(previous) and name in PRETRAINED
                if replay or reuse:
                    net.load_state_dict(old.select_weights(weights if replay else previous, key))
                else:
                    curve = fit(net, inputs, train["gold"][learn], prior, seed, steps)
                if not replay:
                    log["models"][key[:-1]] = {
                        "params": sum(p.numel() for p in net.parameters()),
                        **(
                            {"from": str(past.with_suffix(".safetensors"))}
                            if reuse
                            else {"curve": curve}
                        ),
                    }
                    weights.update(
                        {
                            key + k: v.detach().cpu().contiguous()
                            for k, v in net.state_dict().items()
                        }
                    )
                nets.append(net.eval())
                archive[name][j, test] = infer([net], features, steps)
            archive[name][-1, test] = infer(nets, features, steps)
            if name == "graph_contrast":
                for mode in CONTROLS:
                    archive.setdefault(mode, np.empty((n, steps), np.int16))[test] = infer(
                        nets, features, steps, mode
                    )
            print(task, i, name, round(perf_counter() - start, 2), flush=True)
    if previous:
        with np.load(past) as ref:
            for name in PRETRAINED:
                np.testing.assert_equal(archive[name], ref[name])
    if replay:
        np.testing.assert_equal(archive, dict(np.load(file)))
        print("Replayed all selection decisions", task)
    else:
        save_file(weights, suffix)
        np.savez_compressed(file, **archive)
        file.with_suffix(".training.json").write_text(
            json.dumps(log, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(STEPS), nargs="+", default=list(STEPS))
    parser.add_argument("--device", default=old.device_name())
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for task in args.task:
        run(task, args.device, args.replay)

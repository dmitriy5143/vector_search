"""Post-hoc ablation of the original graph GDN-2, with no change to the primary archive."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file

from scripts.chain_fit import SEEDS, fit
from src.effdl.chain import ChainSelector, select

from .features import D, E, build, norm
from .fit import BASE, HERE, MODELS, STEPS, checksum, init, inputs, predict
from .sources import CACHE, SOURCES, obtain


class NoMatrix(ChainSelector):
    """Fixed-zero history for every training and inference step. Graph updates remain active."""

    def __init__(self):
        super().__init__(BASE, D, E)

    def advance(self, encoded, state, choice, mode):
        return None


class TwoSteps:
    """Truncate the decision loop, retaining the original four-step progress feature."""

    def __init__(self, model):
        self.model = model
        self.prepare = model.prepare
        self.commit = model.commit

    def decide(self, z, state, links, trace, progress):
        return self.model.decide(z, state, links, trace, progress / (STEPS - 1))


@torch.inference_mode()
def prefix(nets, data, mode):
    wrapped = [TwoSteps(net) for net in nets]
    orders = [
        select(ms, *data, 2, mode)[0].numpy().astype("u1")
        for ms in [[m] for m in wrapped] + [wrapped]
    ]
    return np.stack(orders)


def metadata(paths):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=2048,
            columns=["id", "question", "supporting_facts.title", "context.title"],
            use_threads=False,
        ):
            for row in batch.to_pylist():
                titles = set(row["context"]["title"])
                support = set(row["supporting_facts"]["title"])
                yield (
                    row["id"],
                    norm(row["question"]),
                    frozenset(norm(t) for t in support),
                    len(titles),
                    support.issubset(titles),
                )


def short_pool(cache, train, dev):
    paths = obtain("hotpot", cache)
    ids = {s.decode() for s in train["ids"]}
    known = [row for row in metadata(paths[:2]) if row[0] in ids]
    all_dev = list(metadata(paths[2:]))
    extra = [(i, *row) for i, row in enumerate(all_dev) if row[3] < 4]
    if (
        len(known) != 6000
        or len(extra) != 28
        or any(len(row[3]) != 2 or not row[5] for row in extra)
    ):
        raise ValueError("Unexpected validation population")
    if len(all_dev) != len(dev["ids"]) + len(extra):
        raise ValueError("Incomplete coverage")
    for i in range(3):
        if {r[i] for r in known} & {r[i + 1] for r in extra}:
            raise ValueError("Train and short pools overlap")
    sample = build(paths[2:], extra)
    if set(np.concatenate([sample["ids"], dev["ids"]])) != {row[0].encode() for row in all_dev}:
        raise ValueError("Short-pool IDs do not complement the archived validation set")
    return sample


def run(cache, output, refit):
    orders = {}
    path = output / "state.safetensors"
    cold = {} if refit else load_file(path)
    for task in SOURCES:
        with (
            np.load(Path(cache) / task / "train.npz") as a,
            np.load(Path(cache) / task / "dev.npz") as b,
        ):
            train, dev = dict(a), dict(b)
        log = json.loads((HERE / f"{task}.json").read_text())
        if checksum(train) != log["train_sha256"] or checksum(dev) != log["dev_sha256"]:
            raise ValueError("The primary sample changed")
        with np.load(HERE / f"{task}.npz") as pack:
            ref = dict(pack)
        frozen = load_file(HERE / f"{task}.safetensors")
        stats = frozen["stats"].numpy()
        x = inputs(train, stats)
        ds = inputs(dev, stats)
        if task == "hotpot":
            extra = short_pool(cache, train, dev)
            small = inputs(extra, stats)
            for key in ["ids", "valid", "gold"]:
                orders["extra_" + key] = extra[key]
        for arch in (*MODELS, "cold"):
            if task != "hotpot" and arch not in (BASE, "cold"):
                continue
            nets = []
            for seed in SEEDS:
                if arch == "cold":
                    torch.manual_seed(seed)
                    net = NoMatrix()
                    key = f"{task}.{seed}."
                    if refit:
                        fit(net, x, train["gold"], None, seed, STEPS)
                        cold.update({key + k: v for k, v in net.state_dict().items()})
                    else:
                        net.load_state_dict(
                            {k[len(key) :]: v for k, v in cold.items() if k.startswith(key)}
                        )
                else:
                    net = init(arch, seed)
                    key = f"{arch}.{seed}."
                    net.load_state_dict(
                        {k[len(key) :]: v for k, v in frozen.items() if k.startswith(key)}
                    )
                nets.append(net.eval())
            for mode in ["full", "zero"] if arch == BASE else ["full"]:
                name = "off" if mode == "zero" else arch
                if name in ["off", "cold", BASE]:
                    pred = predict(nets, ds, mode)
                    if name == BASE:
                        np.testing.assert_array_equal(pred, ref[BASE])
                    else:
                        orders[f"{task}_{name}"] = pred
                else:
                    pred = ref[name]
                if task == "hotpot":
                    probe = prefix(nets, tuple(a[:128] for a in ds), mode)
                    np.testing.assert_array_equal(pred[:, :128, :2], probe)
                    orders["extra_" + name] = prefix(nets, small, mode)
                print(task, name, "ok", flush=True)
    file = output / "state.npz"
    if refit:
        save_file(cold, path)
        np.savez_compressed(file, **orders)
    else:
        with np.load(file) as previous:
            if set(previous.files) != set(orders):
                raise ValueError("Unexpected archived decisions")
            for key, arr in orders.items():
                np.testing.assert_array_equal(arr, previous[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--output", type=Path)
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output = args.output or (args.cache / "state_run" if args.refit else HERE)
    if args.refit:
        output.mkdir(exist_ok=True, parents=True)
    run(args.cache, output, args.refit)

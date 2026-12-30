"""Frozen ProofWriter replay and CPU training of a matched pair, post hoc."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scripts import assoc_fit as old
from scripts.chain_fit import SEEDS, fit, infer
from scripts.chain_holdout import OUT, WEIGHTS, test_inputs
from src.effdl.chain import ChainSelector

from .fit import BASE, HERE

STEPS = 8
FROZEN = OUT / "proof.safetensors"


class NoMatrix(ChainSelector):
    def advance(self, encoded, state, choice, mode):
        return None


def predict(nets, x, mode="full"):
    return np.stack(
        [infer(models, x, STEPS, mode) for models in [[net] for net in nets] + [nets]]
    ).astype("i2")


def transform(sample, norm):
    return old.transform(sample, np.ones(len(sample["rows"]), bool), norm, "cpu")


def setup():
    if hashlib.sha256(FROZEN.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Check original ProofWriter weights")
    stored = load_file(FROZEN)
    norm = old.select_weights(stored, "fold0.norm.")
    log = json.loads((OUT / "proof.training.json").read_text())
    with np.load(".cache/chain_proof_train.npz") as f:
        train = dict(f)
    for k, h in log["input_sha256"]["train"].items():
        if hashlib.sha256(np.ascontiguousarray(train[k])).hexdigest() != h:
            raise ValueError("Training features or labels changed")
    for k, v in old.stats(train, np.ones(len(train["rows"]), bool)).items():
        torch.testing.assert_close(v, norm[k], rtol=0, atol=0)
    test, dropped = test_inputs()
    for k in ("names", "edge_names"):
        np.testing.assert_array_equal(test[k], log[k])
    with np.load(OUT / "proof_test.npz") as f:
        reference = dict(f)
    for k in ("rows", "group", "valid", "gold", "depth"):
        np.testing.assert_array_equal(reference[k], test[k])
    if dropped != int(reference["excluded"]):
        raise ValueError("Changed overlap filters")
    a, b = transform(train, norm), transform(test, norm)
    return stored, a, train["gold"], b, reference


def run(output, refit):
    stored, x, y, z, reference = setup()
    file = output / "proof_cpu.safetensors"
    trained = {} if refit else load_file(file)
    results = {}
    for name in ("frozen", "cold", "full_cpu"):
        nets = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            cls = NoMatrix if name == "cold" else ChainSelector
            net = cls(BASE, x[0].shape[-1], x[1].shape[-1])
            prefix = f"{name}.{seed}."
            if name == "frozen":
                net.load_state_dict(old.select_weights(stored, f"fold0.{BASE}.{seed}."))
            elif refit:
                fit(net, x, y, None, seed, STEPS)
                trained.update({prefix + k: v for k, v in net.state_dict().items()})
            else:
                net.load_state_dict(old.select_weights(trained, prefix))
            nets.append(net.eval())
        results[name] = predict(nets, z)
        if name == "frozen":
            results["off"] = predict(nets, z, "zero")
            np.testing.assert_array_equal(reference[BASE], results["frozen"])
            np.testing.assert_array_equal(reference["zero"], results["off"][-1])
        print(name, "done", flush=True)
    pack = output / "proof_orders.npz"
    if refit:
        save_file(trained, file)
        np.savez_compressed(pack, **results)
    else:
        with np.load(pack) as saved:
            for k, arr in results.items():
                np.testing.assert_array_equal(arr, saved[k])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out = args.output or (Path(".cache/cycle2/multihop/proof_run") if args.refit else HERE)
    if args.refit:
        out.mkdir(exist_ok=True, parents=True)
    run(out, args.refit)

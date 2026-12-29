"""Diagnostic only: compare one action at a time on the full model's held-out prefixes."""

import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_file

from scripts import assoc_fit as old
from scripts.chain_config import CONTROLS, OUT, STEPS
from scripts.chain_fit import BATCH, SEEDS, dataset
from src.effdl.associative import pick
from src.effdl.chain import ChainSelector

MAIN = "graph_contrast"


@torch.inference_mode()
def fixed_prefix(nets, x, edges, valid, reference, mode):
    """Feed the reference *after* observing a hypothetical selection. Never feed labels."""
    steps = reference.size(1)
    latent = [net.prepare(x) for net in nets]
    memory = [(None, None) for _ in nets]
    links = edges.new_zeros((*x.shape[:2], edges.shape[-1]))
    free = valid
    predicted = []
    for t in range(steps):
        parts = [
            net.decide(z, state, links, trace, t / (steps - 1))
            for net, z, (state, trace) in zip(nets, latent, memory, strict=True)
        ]
        scores = (sum(parts) / len(parts)).masked_fill(~free, -1e6)
        predicted.append(scores.argmax(1))
        if t + 1 == steps:
            break
        chosen = reference[:, t]
        free = free.scatter(1, chosen[:, None], False)
        outgoing = pick(edges, chosen)
        links = outgoing if t == 0 else torch.maximum(outgoing, links)
        memory = [
            net.commit(z, state, chosen, outgoing, free, trace, mode)
            for net, z, (state, trace) in zip(nets, latent, memory, strict=True)
        ]
    return torch.stack(predicted, 1)


def predict(task, data, device):
    if task == "proof_test":
        from scripts.chain_holdout import test_inputs

        dev, _ = test_inputs()
        fold = np.zeros(len(dev["rows"]), dtype=int)
    else:
        _, dev, fold = dataset(task)
    ref = data[MAIN][-1]
    result = {mode: np.empty_like(ref) for mode in ("full", *CONTROLS)}
    source = "proof" if task == "proof_test" else task
    weights = load_file(OUT / f"{source}.safetensors")
    if task != "proof_test":
        np.testing.assert_array_equal(fold, data["fold"])
    np.testing.assert_array_equal(dev["rows"], data["rows"])
    for f in np.unique(fold):
        tag = f"fold{f}."
        mask = fold == f
        norm = old.select_weights(weights, tag + "norm.")
        features = old.transform(dev, mask, norm, device)
        nets = []
        for seed in SEEDS:
            net = ChainSelector(MAIN, features[0].size(-1), features[1].size(-1))
            net.load_state_dict(old.select_weights(weights, f"{tag}{MAIN}.{seed}."))
            nets.append(net.eval().to(device))
        index = np.flatnonzero(mask)
        for start in range(0, len(index), BATCH):
            rows = index[start : start + BATCH]
            batch = [a[start : start + BATCH] for a in features]
            chosen = torch.tensor(ref[rows], dtype=torch.long, device=device)
            for mode, value in result.items():
                value[rows] = fixed_prefix(nets, *batch, chosen, mode).cpu().numpy()
    np.testing.assert_array_equal(result.pop("full"), ref)
    np.savez_compressed(OUT / f"{task}.prefix.npz", **result)


def summarize(data, alternatives):
    ref = data[MAIN][-1]
    gold, valid = data["gold"], data["valid"]
    hit = np.take_along_axis(gold, ref, 1)
    remaining = gold.sum(1, keepdims=True) - (hit.cumsum(1) - hit)
    result = {}
    for mode in CONTROLS:
        alt = alternatives[mode]
        if (
            alt.shape != ref.shape
            or (alt < 0).any()
            or (alt >= valid.shape[1]).any()
            or not np.take_along_axis(valid, alt, 1).all()
        ):
            raise ValueError("Invalid alternative")
        if ((ref[:, None, :] == alt[:, :, None]) & np.tri(ref.shape[1], k=-1, dtype=bool)).any():
            raise ValueError("Alternative repeats a selection in the reference prefix")
        # Until the first divergence, free and fixed-prefix rollouts must agree.
        diff = ref != data[mode]
        shared = (diff.cumsum(1) - diff) == 0
        np.testing.assert_array_equal(alt[shared], data[mode][shared])
        np.testing.assert_array_equal(
            ref[:, : 2 if mode == "last" else 1], alt[:, : 2 if mode == "last" else 1]
        )
        other = np.take_along_axis(gold, alt, 1)
        result[mode] = {
            k: v.sum(0).tolist()
            for k, v in {
                "available": remaining > 0,
                "changed": ref != alt,
                "full_correct": hit,
                "alternative_correct": other,
                "helps": hit & ~other,
                "hurts": ~hit & other,
            }.items()
        }
    return result


def run(device, verify):
    report = {}
    for task in (*STEPS, "proof_test"):
        with np.load(OUT / f"{task}.npz") as f:
            data = dict(f)
        if not verify:
            predict(task, data, device)
        with np.load(OUT / f"{task}.prefix.npz") as f:
            report[task] = summarize(data, f)
        for mode, block in report[task].items():
            print(task, mode, "helps", block["helps"], "hurts", block["hurts"])
    path = OUT / "prefix.json"
    text = json.dumps(report, indent=2) + "\n"
    if verify:
        if path.read_text() != text:
            raise ValueError("Prefix statistics differ")
    else:
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", default=old.device_name())
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.device, args.verify)

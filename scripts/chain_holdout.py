"""One locked secondary experiment. No optimizer, fitting or threshold selection."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import requests
import torch
from safetensors.torch import load_file

from scripts import assoc_fit as old
from scripts import chain_proof as proof
from scripts.chain_config import CONTROLS, MODELS, OUT
from scripts.chain_fit import SEEDS, infer
from scripts.chain_scores import MAIN, evaluate
from scripts.pool_bge import correct_pvalues, sign_test
from src.effdl.chain import ChainSelector
from src.experiment.metrics import paired

CACHE = Path(".cache/chain_proof_test.bin")
SIZE = 1952431
SHA = "5e504c1e203a779b46e64d198a4c3246ea48b3dec12f18485502b05f628a01cb"
WEIGHTS = "8b499a599c4da33a759bb5569c9a23d051ee741c08f467900c2fcff1e75a31c1"
FILE = OUT / "proof_test.npz"
RIVALS = ("graph_mlp", "graph_attention", "zero")


def download():
    if CACHE.exists():
        buf = CACHE.read_bytes()
    else:
        end = proof.END + SIZE
        response = requests.get(
            proof.URL, headers={"Range": f"bytes={proof.END}-{end - 1}"}, timeout=90
        )
        response.raise_for_status()
        buf = response.content if response.status_code == 206 else response.content[proof.END : end]
    if hashlib.sha256(buf).hexdigest() != SHA:
        raise ValueError("Invalid ProofWriter test member")
    if not CACHE.exists():
        CACHE.write_bytes(buf)
    return buf


def candidates(records):
    for group, r in enumerate(records):
        by_id = {k: d["text"] for k, d in (r["triples"] | r["rules"]).items()}
        docs = tuple(sorted(set(by_id.values())))
        if 12 <= len(docs) <= proof.CAP:
            for k, q in r["questions"].items():
                ids = proof.support(q)
                if ids:
                    yield group, k, docs, frozenset(by_id[i] for i in ids)


def unseen(records, prior):
    pools, goals = set(), set()
    for seq in prior:
        for _, _, docs, targets in candidates(seq):
            pools.add(docs)
            goals.add(targets)
    excluded = []
    for group, k, docs, targets in candidates(records):
        if docs in pools or targets in goals:
            excluded.append((group, k))
    for group, k in excluded:
        del records[group]["questions"][k]
    return len(excluded)


def test_inputs():
    archive = proof.download()
    test = list(proof.decode(download(), "test"))
    dropped = unseen(test, (proof.theories(archive, split) for split in ("train", "dev")))
    dev, _ = proof.build(test)
    return dev, dropped


def predict(device):
    weights = load_file(OUT / "proof.safetensors")
    dev, dropped = test_inputs()
    log = json.loads((OUT / "proof.training.json").read_text())
    for k in ("names", "edge_names"):
        np.testing.assert_array_equal(dev[k], log[k])
    norm = old.select_weights(weights, "fold0.norm.")
    features = old.transform(dev, np.ones(len(dev["rows"]), bool), norm, device)
    output = {k: dev[k] for k in ("rows", "group", "valid", "gold", "depth")}
    output["excluded"] = np.array(dropped)
    for name in MODELS:
        nets = []
        for seed in SEEDS:
            net = ChainSelector(name, features[0].size(-1), features[1].size(-1))
            net.load_state_dict(old.select_weights(weights, f"fold0.{name}.{seed}."))
            nets.append(net.eval().to(device))
        output[name] = np.stack(
            [*(infer([net], features, 8) for net in nets), infer(nets, features, 8)]
        ).astype(np.int16)
        if name == MAIN:
            for mode in CONTROLS:
                output[mode] = infer(nets, features, 8, mode).astype(np.int16)
    np.savez_compressed(FILE, **output)


def evaluate_test(data):
    np.testing.assert_array_equal(data["group"], data["rows"] // 10000)
    report, _ = evaluate("proof", data)
    for block in report["paired"].values():
        block.pop("p", None)  # fixed-budget differences are descriptive on this split.
    report["excluded"] = int(data["excluded"])
    gold = data["gold"]
    k = gold.sum(1)
    groups = data["group"]
    tight = {}
    for name in (*MODELS, *CONTROLS):
        order = data[name][-1] if name in MODELS else data[name]
        correct = np.take_along_axis(gold, order, 1)
        tight[name] = (correct | (np.arange(8) >= k[:, None])).all(1)
        if tight[name].sum() != report["scores"][name]["tight_all"]:
            raise ValueError("Mismatched strict metric")
    compare = {}
    for name in RIVALS:
        pair = paired(tight[MAIN], tight[name], groups)
        pair["p"] = min(1.0, sign_test(tight[MAIN].astype(int) - tight[name].astype(int), groups))
        compare[name] = pair
    correct_pvalues(list(compare.values()))
    report["strict_comparisons"] = compare
    report["passes"] = all(p["p_holm"] < 0.05 and p["delta"] >= 0.01 for p in compare.values())
    return report


def run(device, verify):
    if hashlib.sha256((OUT / "proof.safetensors").read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("Frozen weights changed")
    if not verify:
        predict(device)
    with np.load(FILE) as f:
        report = evaluate_test(dict(f))
    path = FILE.with_suffix(".json")
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if verify:
        if path.read_text() != text:
            raise ValueError("Test report changed")
    else:
        path.write_text(text)
    print("test", report["n"], report["groups"], report["excluded"], "passes", report["passes"])
    for k, v in report["scores"].items():
        print(k, v["tight_all"], v["all"])
    print(report["strict_comparisons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", default=old.device_name())
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.device, args.verify)

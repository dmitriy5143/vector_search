"""Inference on numeric document features using released selectors, without labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from scripts.assoc_fit import (
    ARCHS,
    OUT,
    SEEDS,
    STEPS,
    TASKS,
    Selector,
    device_name,
    infer,
    select_weights,
    transform,
)


class DocumentSelector:
    """One fold, three seeds. The output refers to positions in the input list."""

    def __init__(self, task, arch, *, variant="online", fold=0, device="cpu"):
        if (
            task not in TASKS
            or arch not in ARCHS
            or variant not in ("primary", "online", "semantic", "no_links")
        ):
            raise ValueError("Invalid selector")
        folder = OUT if variant == "primary" else OUT / variant
        config = json.loads((folder / f"{task}.training.json").read_text())
        self.names = config["names"]
        self.edges = config["edge_names"]
        self.variant = variant
        self.device = device
        prefix = f"fold{fold}."
        weights = load_file(folder / f"{task}.safetensors")
        self.norm = select_weights(weights, prefix + "norm.")
        if not self.norm:
            raise ValueError("No such fold")
        self.models = []
        for seed in SEEDS:
            net = Selector(arch, len(self.names), len(self.edges))
            net.load_state_dict(select_weights(weights, prefix + f"{arch}.{seed}."))
            self.models.append(net.eval().to(device))

    def select(self, x, edges, valid):
        if x.ndim != 3 or x.shape[2] != len(self.names) or not len(x):
            raise ValueError("Invalid node features")
        n, t, _ = x.shape
        if (
            edges.shape != (n, t, t, len(self.edges))
            or valid.shape != (n, t)
            or valid.dtype != bool
        ):
            raise ValueError("Invalid edge features or mask")
        if not np.isfinite(x).all() or not np.isfinite(edges).all() or (valid.sum(1) < STEPS).any():
            raise ValueError("Need finite features and at least five valid candidates")
        data = {
            "x": x.astype(np.float32, copy=False),
            "edges": edges.astype(np.float32, copy=False),
            "valid": valid,
        }
        if self.variant == "no_links":
            data["edges"] = np.zeros_like(data["edges"])
        return infer(self.models, transform(data, slice(None), self.norm, self.device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--arch", choices=ARCHS, default="gdn2")
    parser.add_argument(
        "--variant", choices=("online", "primary", "no_links", "semantic"), default="online"
    )
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--device", default=device_name())
    args = parser.parse_args()
    selector = DocumentSelector(
        args.task, args.arch, variant=args.variant, fold=args.fold, device=args.device
    )
    row = slice(args.row, args.row + 1)
    with np.load(args.features) as f:
        batch = {key: f[key][row] for key in ("x", "edges", "valid")}
        names, edges = f["names"], f["edge_names"]
    if args.extra:
        with np.load(args.extra) as f:
            names = np.concatenate((names, f["names"]))
            edges = np.concatenate((edges, f["edge_names"]))
            for key in ("x", "edges"):
                batch[key] = np.concatenate((batch[key], f[key][row]), -1)
    np.testing.assert_array_equal(names, selector.names)
    np.testing.assert_array_equal(edges, selector.edges)
    print(json.dumps({"positions": selector.select(**batch)[0].tolist()}))

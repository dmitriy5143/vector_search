"""Build the portable frozen selector benchmark from local numeric arrays."""

import argparse
import base64
import hashlib
import io
import lzma
import runpy
from pathlib import Path

import numpy as np

from scripts.chain_fit import OUT, dataset, load_file, old
from scripts.final_graph_bench import METHODS, SEEDS, SPLITS


def package():
    payload = {}
    for task, (n, _) in SPLITS.items():
        _, dev, fold = dataset(task)
        state = load_file(OUT / f"{task}.safetensors")
        norm = old.select_weights(state, "fold0.norm.")
        idx = np.flatnonzero(fold == 0)[:n]
        features = old.transform(dev, idx, norm, "cpu")
        for k, v in zip(("x", "edges", "valid"), features, strict=True):
            payload[task + "." + k] = (
                v.numpy() if k != "edges" else v.numpy().transpose(3, 0, 1, 2).copy()
            )
        with np.load(OUT / f"{task}.npz") as archive:
            for name in METHODS:
                payload[f"{task}.reference.{name}"] = archive[name][-1, idx]
                for seed in SEEDS:
                    prefix = f"{name}.{seed}."
                    for k, v in old.select_weights(state, "fold0." + prefix).items():
                        payload[task + "." + prefix + k] = v.numpy()
    buf = io.BytesIO()
    np.savez(buf, **payload)
    return lzma.compress(buf.getvalue())


def build(payload):
    sources = {
        p.stem: p.read_text()
        for p in (
            Path("src/effdl/associative.py"),
            Path("src/effdl/chain.py"),
            Path("scripts/assoc_triton.py"),
        )
    }
    body = Path("scripts/final_graph_bench.py").read_text()
    digest = hashlib.sha256(payload).hexdigest()
    data = base64.b64encode(payload).decode("ascii")
    return (
        body
        + "\n_SOURCES = "
        + repr(sources)
        + "\n_DIGEST = "
        + repr(digest)
        + '\n_BLOB = """\n'
        + "\n".join(data[i : i + 4096] for i in range(0, len(data), 4096))
        + '\n"""\nif __name__ == "__main__":\n    results = launch(_SOURCES,_BLOB,_DIGEST,check_cpu=globals().get("GRAPH_DRY_RUN",False))\n'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/final_graph_colab.py"))
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    source = build(package())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(source)
    print(args.out, args.out.stat().st_size, flush=True)
    if args.check_cpu:
        import torch

        torch.set_num_threads(2)
        runpy.run_path(str(args.out), run_name="__main__", init_globals={"GRAPH_DRY_RUN": True})


if __name__ == "__main__":
    main()

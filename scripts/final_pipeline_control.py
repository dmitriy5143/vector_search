"""Same questions and call counts. Vary only the text shown in Qwen reranking."""

import argparse
import json
from time import perf_counter as clock

import numpy as np

from scripts import final_pipeline as benchmark
from scripts.effdl_infer import sort_selected
from scripts.final_pipeline_audit import audit, check_rerank, ratio
from src.effdl.features import boundaries

ROOT = benchmark.OUT / "control"


def shorten(row, docs):
    """Use only the indices and pivots already computed by the live GDN route."""
    rows = row["start_rows"]
    pos = np.searchsorted(rows, row["active"])
    np.testing.assert_array_equal(rows[pos], row["active"])
    result = {}
    for i, k in zip(row["active"], pos, strict=True):
        texts = [docs[j] for j in row["start_top"][i, :5]]
        result[i] = [
            text
            if j in row["kept"][k]
            else benchmark.live.crop(text, boundaries(text, 128), row["pivots"][k, j])
            for j, text in enumerate(texts)
        ]
    return result


def compare(block, raw):
    d = raw["compressed"]
    active = d["active"]
    np.testing.assert_array_equal(d["start_top"], raw["standard"]["start_top"])
    pos = np.searchsorted(raw["standard"]["active"], active)
    np.testing.assert_array_equal(raw["standard"]["active"][pos], active)
    record = {"n": len(active)}
    for mode in benchmark.MODES:
        path = ROOT / f"{block}_{mode}.npz"
        with np.load(path) as src:
            np.testing.assert_array_equal(
                src["top"], sort_selected(d["start_top"], active, src["raw"])
            )
            np.testing.assert_array_equal(src["active"], active)
            expected = raw["standard"]["tokens"][pos] if mode == "standard" else d["tokens"]
            np.testing.assert_array_equal(src["tokens"], expected)
            check_rerank(src, active)
            seconds = float(src["wall"])
            if not np.isfinite(seconds) or not seconds >= src["rerank"] > 0:
                raise ValueError("Invalid same-budget run")
            record[mode] = {
                "wall_s": seconds,
                "tokens": int(expected.sum()),
                "top": src["top"][active, 0].tolist(),
            }
    return record


def run(verify):
    # The control inherits its five questions and crop anchors from the main run.
    # Validate that run's sampling, GDN quota and predictions even in standalone use.
    audit(verify=True, with_text=False)
    raw = {}
    for block, mode, _ in benchmark.schedule():
        with np.load(benchmark.OUT / f"{block}_{mode}.npz") as f:
            raw.setdefault(block, {})[mode] = dict(f)
    if not verify:
        ROOT.mkdir(exist_ok=True, parents=True)
        docs = benchmark.sources()[0]
        for block, mode, _ in benchmark.schedule():
            row = raw[block]["compressed"]
            data = {"top": row["start_top"], "idx": row["start_idx"]}
            short = shorten(row, docs) if mode == "compressed" else None
            start = clock()
            output = benchmark.live.rerank(data, row["active"], short)
            output["wall"] = clock() - start
            np.savez_compressed(ROOT / f"{block}_{mode}.npz", **output)
            print(block, mode, len(output["active"]), output["wall"], flush=True)
    records = [compare(i, raw[i]) for i in range(benchmark.BLOCKS)]
    times = {mode: [item[mode]["wall_s"] for item in records] for mode in benchmark.MODES}
    tokens = {mode: sum(item[mode]["tokens"] for item in records) for mode in benchmark.MODES}
    changed = sum(
        int(a != b)
        for item in records
        for a, b in zip(item["standard"]["top"], item["compressed"]["top"], strict=True)
    )
    summary = {
        "blocks": records,
        "n": sum(r["n"] for r in records),
        "seconds": {k: sum(v) for k, v in times.items()},
        "tokens": tokens,
        "changed_top1": changed,
        "speedup": ratio(times["standard"], times["compressed"]),
    }
    path = ROOT / "summary.json"
    if verify:
        np.testing.assert_equal(summary, json.loads(path.read_text()))
    else:
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(run(args.verify))

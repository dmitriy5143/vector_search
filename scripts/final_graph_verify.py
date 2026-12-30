"""Recompute archived paired timings and verify benchmark coverage offline."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

import numpy as np

from scripts.final_graph_bench import METHODS, SEEDS, SPLITS


def times(values, n):
    a = np.asarray(values, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("Malformed paired timings")
    return a


def verify(report, digest=None):
    if report["errors"] or (digest is not None and report["payload_sha256"] != digest):
        raise ValueError("Incomplete report or unexpected weights and inputs")
    sel = report["selection"]
    ker = report["kernel"]
    if (
        sel["device"] != "cuda"
        or ker["device"] != sel["gpu"]
        or tuple(sel["seeds"]) != SEEDS
        or sel["geometry"] != [2, 16, 16]
        or any(sel[k] != ker[k] for k in ("torch", "cuda", "triton", "dtype"))
        or ker["dtype"] != "float32"
        or ker["trials"] != 30
        or ker["updates_per_trial"] != 24
        or ker["warmup"] != 30
        or sel["rounds"] != 20
        or sel["warmup"] != 5
    ):
        raise ValueError("Unexpected device or benchmark settings")
    kernels = {(r["batch"], r["gate_channels"]) for r in ker["rows"]}
    choices = {(r["task"], r["arch"], r["batch"]) for r in sel["rows"]}
    if (
        kernels != set(itertools.product((1, 32, 128), (1, 16)))
        or choices != set(itertools.product(SPLITS, METHODS, (1, 32)))
        or len(ker["rows"]) != len(kernels)
        or len(sel["rows"]) != len(choices)
    ):
        raise ValueError("Incomplete or duplicated measurement conditions")
    for row in ker["rows"]:
        error = row["max_abs_error_5_steps"]
        if not np.isfinite(error) or error < 0:
            raise ValueError("Invalid kernel error")
        for mode in ("eager", "graph"):
            data = row[mode]
            a, b = (times(data[k + "_us"], ker["trials"]) for k in ("torch", "triton"))
            np.testing.assert_allclose(
                [data["torch_median_us"], data["triton_median_us"], data["median_paired_speedup"]],
                [median(a), median(b), median(a / b)],
                rtol=1e-10,
            )
    for row in sel["rows"]:
        count, steps = SPLITS[row["task"]]
        recurrent = row["arch"] != "graph_attention"
        if (
            row["steps"] != steps
            or row["distinct_inputs"] != min(count, row["batch"])
            or row["candidates"] != (50 if row["task"] == "multiq" else 25)
        ):
            raise ValueError("Mismatched candidate geometry")
        if not 0 <= row["changed_vs_mps_archive"] <= row["batch"]:
            raise ValueError("Invalid archive agreement count")
        if recurrent:
            error = row["max_abs_logit_error"]
            if not np.isfinite(error) or error < 0:
                raise ValueError("Invalid logit error")
        for mode in ("eager", "graph"):
            data = row[mode]
            if ("triton" in data) != recurrent or ("paired_speedup" in data) != recurrent:
                raise ValueError("Unexpected Triton results for selector")
            samples = {}
            for name in ("torch", "triton") if recurrent else ("torch",):
                block = data[name]
                samples[name] = a = times(block["samples_ms"], sel["rounds"])
                np.testing.assert_allclose(
                    [block["p50_ms"], block["p95_ms"]],
                    [median(a), np.quantile(a, 0.95)],
                    rtol=1e-10,
                )
            if recurrent:
                np.testing.assert_allclose(
                    data["paired_speedup"], median(samples["torch"] / samples["triton"]), rtol=1e-10
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--check-inputs", action="store_true", help="Rebuild the payload from the local data caches"
    )
    args = parser.parse_args()
    digest = None
    if args.check_inputs:
        from scripts.final_graph_pack import package

        digest = hashlib.sha256(package()).hexdigest()
    verify(json.loads(args.file.read_text()), digest)
    print("Verified 6 kernel and 16 evidence selection conditions, both execution modes.")

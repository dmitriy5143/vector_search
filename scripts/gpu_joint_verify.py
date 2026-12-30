"""Offline cross-checks for the Colab joint latency report."""

import argparse
import json
from pathlib import Path

from scripts.gpu_joint import EXTENDED, NEW_TOKENS, ORDER, REVISIONS, SEED, N, summary


def verify(report):
    rows = report["rows"]
    n = report.get("count", N)
    if (report.get("offset", 0), n) not in ((0, N), (N + 2, EXTENDED)):
        raise ValueError("Unexpected sample")
    if len(rows) != n or len({r["qid"] for r in rows}) != n:
        raise ValueError("Missing or repeated queries")
    if (
        report["index_shape"] != [240, 384]
        or report["models"] != REVISIONS
        or report["seed"] != SEED
    ):
        raise ValueError("Unexpected corpus or model revision")
    if (
        report["gdn_checkpoint"]
        != "fa1c511ed6e6f5625cd726d39ce2e239c8d95c17ae395746d61f43f074df53b1"
    ):
        raise ValueError("Unexpected reader weights")
    if report["qwen_tokens"] != NEW_TOKENS or report["warmup"] != 2:
        raise ValueError("Unexpected generation budget or warm-up")
    for n, r in enumerate(rows):
        if tuple(r["order"]) != ORDER[:: (-1 if n % 2 else 1)]:
            raise ValueError("Mismatched paired order")
        m = r["match"]
        if (
            len(set(m["top5"])) != 5
            or m["doc"] not in m["top5"]
            or not 0 <= m["span"][0] < m["span"][1]
        ):
            raise ValueError("Invalid source or span")
        if (
            m["new_tokens"] != NEW_TOKENS
            or m["tokens"] <= 0
            or not 0 <= r["max_abs_logit_error"] <= 1e-3
        ):
            raise ValueError("Invalid token lengths or score discrepancy")
        for key in ("answer_sha256", "prompt_sha256", "output_sha256"):
            if len(bytes.fromhex(m[key])) != 32:
                raise ValueError("Invalid output digest")
    if report["summary"] != summary(rows):
        raise ValueError("Paired estimates differ from the raw rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    data = json.loads(args.file.read_text())
    verify(data)
    print("Validated", len(data["rows"]), "paired requests.", data["summary"]["total"])

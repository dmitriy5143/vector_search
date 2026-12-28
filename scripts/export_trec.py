"""Portable, ranked TREC runs. Integer scores preserve the final tie-broken order."""

import gzip
from pathlib import Path

import numpy as np

results = Path(__file__).resolve().parents[1] / "results"
data = np.load(results / "rusbeir_top10.npz")
for method in ("expanded", "joint_expanded"):
    with gzip.GzipFile(results / f"{method}.trec.gz", "wb", mtime=0) as file:
        for qid, row in zip(data["qid"], data[method], strict=True):
            for i, doc in enumerate(row):
                file.write(f"{qid} Q0 {doc} {i + 1} {10 - i} {method}\n".encode())

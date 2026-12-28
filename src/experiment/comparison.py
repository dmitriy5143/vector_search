"""Recompute the equal-shortlist benchmark from stored per-pair logits."""

import argparse

import numpy as np

from src.effdl.train import ARCHS, RUN

from . import frontier_rank, harrier, ties
from .evaluate import OUT, write
from .verify import read


def compare():
    data = dict(np.load(OUT / "local_cascade.npz"))
    with np.load(OUT / "yuanbao.npz") as y:
        candidates = {"Yuanbao": y["logits"]}
        rows = y["rows"]
    for arch in ARCHS:
        raw = np.load(RUN / f"routed_{arch}.npy")
        if raw.shape != (3, len(rows), 6) or not np.isfinite(raw).all():
            raise ValueError(f"Incorrect scores for {arch}")
        candidates[arch] = raw.mean(axis=0)
    report = frontier_rank.summarize(data, rows, candidates)
    for name in ARCHS:
        same = read("effdl/document_results.json")[name]
        assert report["methods"][name]["hit1"] == same["all"]
        assert report["methods"][name]["routed_hit1"] == same["routed"]
    base = read("frontier_rank.json")
    for name, result in base["methods"].items():
        assert report["methods"][name] == result
    assert report["adaptive_minus_yuanbao"] == base["adaptive_minus_yuanbao"]
    return report


def verify(with_text=False):
    assert compare() == read("competitive.json")
    with np.load(OUT / "harrier.npz") as data:
        assert harrier.summarize(data) == read("harrier.json")
    if with_text:
        from .ods import compare as reference

        assert reference() == read("ods.json")
        assert ties.summarize() == read("ties.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--with-text", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.with_text)
        print("Comparative runs verified.")
    else:
        write("competitive.json", compare())

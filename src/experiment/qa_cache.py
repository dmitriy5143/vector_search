"""Resumable prediction cache keyed by question, source, model and prompt."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import perf_counter

import numpy as np

from .data import CACHE, SEED, partition
from .reader import SYSTEM, QwenReader

SAMPLE = 512


def sample(n, size=SAMPLE):
    return np.random.default_rng(SEED).permutation(n)[:size]


def predict(question, document, *, dry_run=False):
    reader = QwenReader()
    key = sha256(
        json.dumps([reader.model, SYSTEM, question, document, 64, SEED]).encode()
    ).hexdigest()
    directory = CACHE / "predictions"
    directory.mkdir(exist_ok=True, parents=True)
    file = directory / (key + ".json")
    if not file.exists():
        if dry_run:
            raise FileNotFoundError(file)
        start = perf_counter()
        answer = reader.extract(question, document)
        entry = {"answer": answer, "seconds": perf_counter() - start, "model": reader.model}
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False))
        tmp.replace(file)
    return json.loads(file.read_text())


def run(methods, size, workers):
    from .select_reader import check_model

    check_model(QwenReader())
    docs, examples, gold = partition("validation")
    rankings = {"oracle": gold}
    for method in methods:
        if method != "oracle":
            rankings[method] = np.load(CACHE / f"{method}.npy")[:, 0]
    if any((order[sample(len(gold), size)] < 0).any() for order in rankings.values()):
        raise ValueError("Missing predicted passages")
    pairs = dict.fromkeys(
        (examples[i]["question"], docs[ranking[i]])
        for i in sample(len(gold), size)
        for ranking in rankings.values()
    )
    start = perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        for i, _row in enumerate(pool.map(lambda p: predict(*p), pairs), 1):
            if i % 20 == 0 or i == len(pairs) or i == 1:
                print(f"{i}/{len(pairs)}  {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="*", default=["oracle"])
    parser.add_argument("--size", type=int, default=SAMPLE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.methods, args.size, args.workers)

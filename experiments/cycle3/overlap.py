"""Diagnostic strata only. No training pairs or stratum IDs enter the ranking code."""

import argparse
import csv
import hashlib
from pathlib import Path

import requests

from experiments.cycle2.transfer import evaluate as prev
from experiments.cycle2.transfer.infer import REL

URL = "https://huggingface.co/datasets/kaengreg/" + REL + "train.tsv"
SHA = "a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d"
TARGET = Path(__file__).with_name("shared.txt")


def positives(raw):
    return [
        (x["query-id"], x["corpus-id"])
        for x in csv.DictReader(raw.decode().splitlines(), delimiter="\t")
        if int(x["score"]) > 0
    ]


def common(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected train qrels")
    train = positives(raw)
    test = positives(prev.LABELS.read_bytes())
    common = {d for _, d in train} & {d for _, d in test}
    return "".join(d + "\n" for d in sorted(common, key=int))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.file:
        data = args.file.read_bytes()
    else:
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        data = response.content
    result = common(data)
    if args.write:
        TARGET.write_text(result)
    if result != TARGET.read_text():
        raise ValueError("Changed overlap")
    print("Shared articles", len(result.splitlines()))

"""Pinned data mirrors. Do not retain source text in the prediction archive."""

import hashlib
from pathlib import Path

import requests

CACHE = Path(".cache/cycle2/multihop")
SOURCES = {
    "hotpot": (
        "hotpotqa/hotpot_qa",
        "1908d6afbbead072334abe2965f91bd2709910ab",
        "distractor",
        (
            "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
            "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
            "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
        ),
    ),
    "wiki": (
        "framolfese/2WikiMultihopQA",
        "fe713bfbd1afbca1a65246741a75890405d56a3a",
        "data",
        (
            "954842f2fade23d31438483304b298626adee4767bb467c2ae78cc5ce313d613",
            "7ca68091af5fa159351a36c1479f398b3e7b47d3c85f2d0d691406d301ba41c3",
            "408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59",
        ),
    ),
}


def obtain(task, cache):
    name, commit, subset, checksums = SOURCES[task]
    cache = Path(cache) / task
    cache.mkdir(parents=True, exist_ok=True)
    paths = []
    filenames = [
        "train-00000-of-00002.parquet",
        "train-00001-of-00002.parquet",
        "validation-00000-of-00001.parquet",
    ]
    for file, digest in zip(filenames, checksums, strict=True):
        target = cache / file
        if not target.exists():
            print("Download", name, file, flush=True)
            url = f"https://huggingface.co/datasets/{name}/resolve/{commit}/{subset}/{file}"
            tmp = target.with_suffix(".part")
            with requests.get(url, stream=True, timeout=(15, 100)) as response:
                response.raise_for_status()
                with tmp.open("wb") as stream:
                    for part in response.iter_content(2**20):
                        stream.write(part)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Bad download: {file}")
            tmp.replace(target)
        elif hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Corrupt data: {target}")
        paths.append(target)
    return paths

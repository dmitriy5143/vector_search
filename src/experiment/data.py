"""Pinned inputs, identity-preserving deduplication and leakage checks."""

import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests

CACHE = Path(".cache")
SEED = 2025
SOURCES = {
    "bge": "BAAI/bge-reranker-v2-m3/resolve/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e/",
    "sberquad": "datasets/kuznetsoffandrey/sberquad/resolve/deb870ee29b280657470f2c3851e9b23899fdbc3/sberquad/",
    "e5": "intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/",
}


def download(groups=("e5", "sberquad")):
    for line in Path(__file__).with_name("assets.sha256").read_text().splitlines():
        checksum, rel = line.split()
        group, name = rel.split("/")
        if group not in groups:
            continue
        path = CACHE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            remote = name.replace(".parquet", "-00000-of-00001.parquet")
            tmp = path.with_suffix(".part")
            with (
                requests.get(
                    "https://huggingface.co/" + SOURCES[group] + remote, stream=True, timeout=120
                ) as response,
                tmp.open("wb") as file,
            ):
                response.raise_for_status()
                for block in response.iter_content(2**20):
                    file.write(block)
            tmp.replace(path)
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch: remove {path} before retrying.")


def rows(split):
    return pq.read_table(CACHE / "sberquad" / f"{split}.parquet").to_pylist()


def canonical(text):
    return " ".join(
        re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е"))
    )


def partition(split):
    val = rows("validation")
    if split == "validation":
        examples = val
    elif split == "train":
        contexts = {canonical(x["context"]) for x in val}
        questions = {canonical(x["question"]) for x in val}
        examples = [
            x
            for x in rows("train")
            if canonical(x["context"]) not in contexts and canonical(x["question"]) not in questions
        ]
    else:
        raise ValueError(split)
    # Sorting by text avoids a systematic tie-break in favour of early examples.
    docs = sorted({x["context"] for x in examples})
    lookup = {d: i for i, d in enumerate(docs)}
    if split == "train":
        ids = np.random.default_rng(SEED).choice(len(examples), 15000, replace=False)
        examples = [examples[i] for i in ids]
    return docs, examples, np.array([lookup[x["context"]] for x in examples])


if __name__ == "__main__":
    download()

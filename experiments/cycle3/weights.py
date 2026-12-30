"""Fetch the pinned optional encoder, without executing code from the model repository."""

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "b71168088212f0a13688514e4fc288a86106c4e4"
REPO = "ai-sage/Giga-Embeddings-instruct-3B-0826"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
WEIGHTS = "model.safetensors"
SIZE = 6301256584
CHUNK = 32 * 1024**2
DIGEST = {
    "tokenizer.json": "6fb1280bd7fd529f425929b5df823a5a44485cd7fa9679d1ec1acaac4962e8ca",
    "tokenizer_config.json": "843eeba481465c1485a5b5f24bd24d6c12c4e502c16f093c3ab6a0f058c2c5f2",
    "config.json": "c97518709921dda9a03309fc90cd53b1fa2d837c8e0afd73e8b32a80dd2ebb82",
    WEIGHTS: "de8519bef7ee360043970b0081088c5294e2a9196ad2d0570a33c4f51bb2e134",
}


def verify(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST[path.name]:
            raise ValueError(f"Incorrect bytes for {path.name}")


def fetch(folder, workers=4):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGEST.items():
        path = folder / name
        if path.exists():
            verify(path)
        elif name != WEIGHTS:
            r = requests.get(BASE + name, timeout=80)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != digest:
                raise ValueError(name)
            with path.open("xb") as f:
                f.write(r.content)
    dst = folder / WEIGHTS
    if dst.exists():
        return
    part = folder / (WEIGHTS + ".cycle3.part")
    journal = part.with_suffix(".completed")
    if not part.exists():
        if shutil.disk_usage(folder).free < SIZE + 2**30:
            raise OSError("Insufficient space")
        with part.open("xb") as f:
            f.truncate(SIZE)
        journal.write_text("[]")
    if part.stat().st_size != SIZE:
        raise ValueError("Unexpected partial file size")
    completed = set(json.loads(journal.read_text()))
    chunks = math.ceil(SIZE / CHUNK)
    t0 = time.monotonic()

    def pull(i):
        lo = i * CHUNK
        hi = min(SIZE, lo + CHUNK) - 1
        for retry in range(6):
            try:
                with requests.get(
                    BASE + WEIGHTS,
                    headers={"Range": f"bytes={lo}-{hi}"},
                    stream=True,
                    timeout=(20, 125),
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range") != f"bytes {lo}-{hi}/{SIZE}"
                    ):
                        raise OSError(f"HTTP {r.status_code} or wrong range")
                    data = r.content
                    if len(data) != hi - lo + 1:
                        raise OSError("Truncated chunk")
                with part.open("r+b", buffering=0) as f:
                    if os.pwrite(f.fileno(), data, lo) != len(data):
                        raise OSError("Short write")
                return i
            except (OSError, requests.RequestException):
                if retry == 5:
                    raise
                time.sleep(2**retry)

    with ThreadPoolExecutor(workers) as pool:
        for i in pool.map(pull, sorted(set(range(chunks)) - completed)):
            completed.add(i)
            journal.write_text(json.dumps(sorted(completed)))
            if len(completed) % 5 == 0 or len(completed) in (1, chunks):
                print(
                    len(completed),
                    "/",
                    chunks,
                    "seconds",
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
    with part.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST[WEIGHTS]:
            raise ValueError("Weight digest mismatch")
    if dst.exists():
        raise FileExistsError(dst)
    part.rename(dst)
    journal.unlink()
    print("Verified", REPO, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    fetch(args.folder, args.workers)

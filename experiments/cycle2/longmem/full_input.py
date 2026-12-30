"""Immutable, resumable download and bounded-memory reader for LongMemEval-M."""

import json
import time

from experiments.cycle2.longmem import benchmark as b

SIZE = 2_737_100_077
DIGEST = "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f"
BLOCK = 32 * 2**20


def fetch(part):
    import requests

    target = f"{b.URL}/longmemeval_m_cleaned.json"
    part.parent.mkdir(parents=True, exist_ok=True)
    with part.open("ab") as out:
        attempt = 0
        while (start := out.tell()) < SIZE:
            stop = min(start + BLOCK, SIZE) - 1
            header = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
            try:
                with requests.get(target, stream=True, timeout=90, headers=header) as r:
                    r.raise_for_status()
                    b.require(
                        r.status_code == 206
                        and r.headers["Content-Range"] == f"bytes {start}-{stop}/{SIZE}",
                        "M range was not honored",
                    )
                    for chunk in r.iter_content(2**20):
                        b.require(out.tell() + len(chunk) <= stop + 1, "unexpected size")
                        out.write(chunk)
                    b.require(out.tell() == stop + 1, "short range")
            except requests.RequestException:
                if attempt >= 4:
                    raise
                time.sleep(2**attempt)
                attempt += 1
                continue
            attempt = 0
            print("Downloaded", out.tell(), "of", SIZE, flush=True)


def source(root, download):
    dest = root / "full_m.json"
    part = root / "full_m.part"
    if download and not dest.exists():
        fetch(part)
        b.require(b.sha(part) == DIGEST, "wrong M bytes, remove full_m.part and retry")
        part.replace(dest)
    b.require(dest.stat().st_size == SIZE and b.sha(dest) == DIGEST, "wrong M snapshot")
    return dest


def rows(path):
    # The frozen array uses exactly four spaces to indent entire records.
    with path.open("rb") as f:
        record = bytearray()
        for line in f:
            if line == b"    {\n":
                b.require(not record, "missing record delimiter")
            if line.startswith(b"    }"):
                record.extend(b"}")
                yield json.loads(record)
                record.clear()
            elif record or line == b"    {\n":
                record.extend(line)
        b.require(not record, "truncated record")

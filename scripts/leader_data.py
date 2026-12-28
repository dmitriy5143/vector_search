"""Populate the four pinned text files needed to audit and inspect the XQuAD errors."""

from hashlib import sha256
from pathlib import Path

from scripts.xquad_trec import FILES, QRELS, REPO, fetch
from src.experiment.xquad import SHA, URL


def prepare(root=Path(".cache")):
    targets = {root / "xquad.ru.json": (URL, SHA)}
    for name in ("corpus.jsonl", "queries.jsonl", "dev.tsv"):
        targets[root / "rus-xquad" / name] = (
            QRELS if name == "dev.tsv" else REPO + name,
            FILES[name],
        )
    for path, (url, digest) in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            raw = fetch(url, digest).encode("utf-8")
            with path.open("xb") as out:
                out.write(raw)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data in {path}")
        print(path, digest)


if __name__ == "__main__":
    prepare()

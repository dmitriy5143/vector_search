"""Paired reader comparison on fixed retrieval results, independent of calibration."""

import json

from .evaluate import OUT, QA_METHODS, write
from .metrics import paired
from .verify import read


def compare():
    current, previous = (read(p) for p in ("qa.json", "qwen36/qa.json"))
    if current["model"] == previous["model"]:
        raise ValueError("Both runs have the same reader")
    a, b = (
        [json.loads(s) for s in (folder / "qa_spans.jsonl").read_text().splitlines()]
        for folder in (OUT, OUT / "qwen36")
    )
    assert len(a) == current["n"] == previous["n"] == len(b)
    for x, y in zip(a, b, strict=True):
        if (x["id"], x["doc"]) != (y["id"], y["doc"]):
            raise ValueError("Not the same sample or order")
        if any(x["methods"][k]["doc"] != y["methods"][k]["doc"] for k in QA_METHODS):
            raise ValueError("Retrieval predictions differ. Use exactly the same sources.")
    groups = [row["doc"] for row in a]
    results = {
        "left": current["model"],
        "right": previous["model"],
        "n": len(a),
        "passages": len(set(groups)),
        "left_minus_right": {},
    }
    for method in QA_METHODS:
        results["left_minus_right"][method] = {
            key: paired(
                [row["methods"][method][key] for row in a],
                [row["methods"][method][key] for row in b],
                groups,
            )
            for key in ("em", "f1")
        }
    return results


if __name__ == "__main__":
    report = compare()
    write("reader_delta.json", report)
    print(report)

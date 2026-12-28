"""Operational choice after validation, distinct from the original calibration decision."""

import json

from .evaluate import OUT, write
from .metrics import paired
from .verify import read


def deployment():
    scores = {}
    groups = None
    data = {}
    for folder in (OUT, OUT / "qwen36"):
        result = json.loads((folder / "local_cascade_qa.json").read_text())
        model = result["model"]
        run = result["records"]
        base = [json.loads(line) for line in (folder / "qa_spans.jsonl").read_text().splitlines()]
        ids = [(row["id"], row["doc"]) for row in base]
        if groups is None:
            groups = ids
        if ids != groups or [x["id"] for x in run] != [x[0] for x in groups]:
            raise ValueError("Incompatible validation sets")
        gold = [gid for _, gid in groups]
        scores[model] = result["metrics"].copy()
        scores[model]["adaptive_minus_legacy"] = paired(
            [x["f1"] for x in run], [x["methods"]["legacy"]["f1"] for x in base], gold
        )
        data[model] = run
    if len(data) != 2:
        raise ValueError("Need two distinct readers")
    winner, other = sorted(
        data,
        key=lambda name: (scores[name]["f1"], scores[name]["em"], -scores[name]["abstain"]),
        reverse=True,
    )
    if [x["doc"] for x in data[winner]] != [x["doc"] for x in data[other]]:
        raise ValueError("Inconsistent adaptive sources")
    return {
        "selected": winner,
        "runner_up": other,
        "calibration": read("selection.json")["selected"],
        "retriever": "adaptive",
        "criterion": "validation F1, EM, fewer abstentions",
        "n": len(groups),
        "metrics": scores,
        "selected_minus_f1": paired(
            [x["f1"] for x in data[winner]], [x["f1"] for x in data[other]], gold
        ),
    }


if __name__ == "__main__":
    report = deployment()
    write("deployment.json", report)
    print(report)

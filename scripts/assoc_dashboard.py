"""Generate the self-contained document selection report from released archives."""

import csv
import json
from pathlib import Path

ROOT = Path("results/associative")
TEMPLATE = Path(__file__).with_suffix(".html")
OUTPUT = Path("output/associative_dashboard.html")
MODELS = ("independent", "mlp", "attention", "gdn", "gdn2")


def _audit(path, report):
    """Only numeric fields for the original 251 reachable misses leave the CSV."""
    result = []
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["initial_status"] != "fixable":
                continue
            row = {k: int(record[k]) for k in ("row_0", "group", "fold", "near_substitute")}
            row["gold"] = list(map(int, record["gold_documents"].split()))
            if len(set(row["gold"])) != 2:
                raise ValueError("Both original documents are required for an eligible miss")
            for model in ("initial", *MODELS):
                ids = list(map(int, record[model + "_selected"].split()))
                if len(ids) != 5 or len(set(ids)) != 5:
                    raise ValueError("Expected five unique documents")
                hit = set(row["gold"]).issubset(ids)
                if int(record[model]) != hit or (model == "initial" and hit):
                    raise ValueError("Inconsistent hit flag in CSV")
                row[model] = ids
            result.append(row)
    if len(result) != report["fixable"] or len({r["row_0"] for r in result}) != len(result):
        raise ValueError("Missing or repeated question in audit")
    for key in MODELS:
        if (
            sum(set(r["gold"]).issubset(r[key]) for r in result)
            != report["scores"][key]["recovered"]
        ):
            raise ValueError("Audit and summary disagree")
    return result


def payload():
    out = {}
    for series, path in (
        ("primary", ROOT),
        ("online", ROOT / "online"),
        ("semantic", ROOT / "semantic"),
        ("no_links", ROOT / "no_links"),
    ):
        data = json.loads((path / "scores.json").read_text())
        for report in data.values():
            base = report["scores"]["initial"]["all5"]
            for d in report["scores"].values():
                if (
                    d["all5"] != base + d["recovered"] - d["lost"]
                    or d["all5"] + d["remaining_in_pool"] + report["outside"] != report["n"]
                ):
                    raise ValueError("Inconsistent counts for fixed candidate pools")
        data["multiq"]["audit"] = _audit(path / "multiq_audit.csv", data["multiq"])
        out[series] = data
    return out


def render():
    data = json.dumps(payload(), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text().replace("__ASSOC_DATA__", data)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(render())

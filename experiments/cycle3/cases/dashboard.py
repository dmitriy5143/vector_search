"""Generate a network-free rus-SciFact error browser from three local TSV files."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
DEPTH = {
    "previous": 10,
    "mix50": 50,
    "union": 1,  # Membership only. This field must never enter the ranking metrics.
    "before": 110,
    "after": 110,
    "A": 10,
    "giga_local": 100,
    "B": 10,
    "anchor": 10,
    "agreement": 10,
    "bm25": 100,
    "e5": 100,
    "windows": 100,
    "terms": 100,
}
GROUPS = {"in10": 19, "deep": 10, "cut": 7, "absent": 28, "other": 236}


def read(path, keys):
    with path.open(encoding="utf-8", newline="") as stream:
        index = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            key = tuple(row[name] for name in keys)
            if key in index or not all(x.isdecimal() for x in key):
                raise ValueError(f"{path.name}: duplicate or invalid ID {key}")
            index[key] = row
        return index


def dataset(outcomes):
    notes = read(HERE / "notes.tsv", ["qid"])
    original = read(HERE / "ranks.tsv", ["qid", "did"])
    queries = {}
    seen = set()
    for (q, d), row in read(outcomes, ["qid", "did"]).items():
        group = row["group"]
        item = queries.setdefault(q, {"id": q, "group": group, "docs": []})
        if item["group"] != group:
            raise ValueError(f"{q}: inconsistent group")
        ranks = {k: int(row[k]) if row[k] else None for k in DEPTH}
        for k, rank in ranks.items():
            if rank is not None and not 1 <= rank <= DEPTH[k]:
                raise ValueError(f"{q}/{d}: invalid {k} rank")
            if k != "union" and rank is not None:
                if (q, k, rank) in seen:
                    raise ValueError(f"{q}: duplicate rank in {k}")
                seen.add((q, k, rank))
        before, after = ranks["before"], ranks["after"]
        if bool(before) != bool(after) or bool(before) != bool(ranks["union"]):
            raise ValueError(f"{q}/{d}: inconsistent pool membership")
        if before and max(before, after) > 16 and before != after:
            raise ValueError(f"{q}/{d}: Qwen changed a position outside the first 16")
        for name in ("anchor", "agreement"):
            if bool(ranks[name]) != bool(after and after <= 10):
                raise ValueError(f"{name} must preserve top-ten membership")
        if (
            any((ranks[k] or 101) <= 15 for k in ("bm25", "e5", "windows", "terms"))
            and not ranks["union"]
        ):
            raise ValueError(f"{q}/{d}: extra candidate missing from union")
        if ranks["mix50"] and not ranks["union"]:
            raise ValueError(f"{q}/{d}: initial candidate missing from union")
        if group != "other":
            old = original.pop((q, d))
            if (group, row["previous"], row["mix50"]) != (
                old["group"],
                old["primary_10"],
                old["blend_50"],
            ):
                raise ValueError(f"{q}/{d}: mismatch with the archived case")
            item.update(note=notes[(q,)]["observation"], pool=old["pool"], routed=old["routed"])
            for key in ("bm25_10", "e5_10", "bge"):
                ranks[key] = int(old[key]) if old[key] else None
        item["docs"].append({"id": d, **ranks})
    if (
        original
        or len(notes) != 64
        or Counter(x["group"] for x in queries.values()) != GROUPS
        or sum(len(x["docs"]) for x in queries.values()) != 339
    ):
        raise ValueError("Expected 300 claims, 339 pairs and all 64 archived cases")
    return sorted(queries.values(), key=lambda x: int(x["id"]))


def build(outcomes, output):
    data = json.dumps(dataset(outcomes), ensure_ascii=False, separators=(",", ":"))
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    if template.count("__DATA__") != 1:
        raise ValueError("Missing or repeated dashboard placeholder")
    output.write_text(template.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--outcomes", type=Path, default=HERE.parent / "outcomes.tsv")
    cli.add_argument("--output", type=Path, default=HERE / "index.html")
    args = cli.parse_args()
    build(args.outcomes, args.output)
    print(args.output)

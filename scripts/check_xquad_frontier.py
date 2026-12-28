"""Audit rus-xquad passage leaderboards. No model, predictions or GPU needed."""

import argparse
import csv
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import requests

OUTPUT = Path(__file__).resolve().parents[1] / "results/xquad_frontier.json"
SPACES = {"kaengreg/rusBEIR": "data/", "sergeyzh/rusBEIR-lite": ""}
TASK = "rus-xquad"
REPOS = [f"kaengreg/{TASK}", f"kaengreg/{TASK}-qrels"]
CUTS = (1, 3, 5, 10)
FIELDS = ("model_id", "type", "rerank_top_k", "verified", "source_url", "date")


def fetch(url, hashes):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    hashes[url] = hashlib.sha256(response.content).hexdigest()
    return response.content.decode("utf-8")


def head(kind, name):
    response = requests.get(f"https://huggingface.co/api/{kind}/{name}", timeout=30)
    response.raise_for_status()
    return response.json()["sha"]


def corpus(revisions, hashes):
    base = f"https://huggingface.co/datasets/{REPOS[0]}/resolve/{revisions[REPOS[0]]}/"
    documents, queries = (
        list(map(json.loads, fetch(base + path, hashes).splitlines()))
        for path in ("corpus.jsonl", "queries.jsonl")
    )
    url = f"https://huggingface.co/datasets/{REPOS[1]}/resolve/{revisions[REPOS[1]]}/dev.tsv"
    refs = list(csv.DictReader(fetch(url, hashes).splitlines(), delimiter="\t"))
    ids = {x["_id"] for x in documents}
    valid = (
        len(documents) == len(ids) == 240
        and len(queries) == len(refs) == len({q["query-id"] for q in refs}) == 1190
        and {q["query-id"] for q in refs} == {q["_id"] for q in queries}
        and all(q["corpus-id"] in ids and int(q["score"]) == 1 for q in refs)
    )
    if not valid:
        raise ValueError("Unexpected corpus or qrels. Revisit the single-positive assumption.")
    return {
        "documents": len(ids),
        "queries": len(queries),
        "distinct_queries": len({q["text"] for q in queries}),
        "qrels": len(refs),
    }


def board(name, revision, hashes):
    base = f"https://huggingface.co/spaces/{name}/resolve/{revision}/"
    directory = base + SPACES[name]
    tasks = json.loads(fetch(directory + "datasets.json", hashes))
    (info,) = [item for item in tasks if item["name"] == TASK]
    if [info["hf_repo"], info["qrels_repo"], info["split"]] != REPOS + ["dev"]:
        raise ValueError(f"{name} changed its rus-xquad data source")
    source = fetch(directory + "results.jsonl", hashes)
    rows = [json.loads(line) for line in source.splitlines() if line.strip()]
    if name.endswith("-lite"):
        # The static page bundles a copy. Compare score fields and IDs, not display names.
        page = fetch(base + "index.html", hashes)
        inline, _ = json.JSONDecoder().raw_decode(page.split("const RESULTS = ", 1)[1])

        def scores(items):
            return sorted((r["model_id"], r["scores"]["datasets"].get(TASK)) for r in items)

        if scores(inline) != scores(rows):
            raise ValueError("Lite HTML and results.jsonl disagree on rus-xquad")
    selected = []
    for row in rows:
        scores_raw = row["scores"]["datasets"].get(TASK)
        if scores_raw is None:
            continue
        selected.append(
            {
                **{k: row.get(k) for k in FIELDS},
                **{
                    f"{metric}@{k}": scores_raw[f"{metric}@{k}"]
                    for metric in ("NDCG", "Recall", "MRR")
                    for k in CUTS
                },
            }
        )
    return {
        "all_rows": len(rows),
        "rows": sorted(selected, key=lambda x: (-x["NDCG@10"], x["model_id"])),
    }


def infer_counts(row, n):
    """Infer aggregate rank counts only when the rounded metrics yield a unique solution."""
    one, three, five, ten = [round(row[f"Recall@{k}"] * n) for k in CUTS]
    if five != ten:
        return None  # The small enumeration below only handles empty ranks 6-10.
    solutions = []
    for two in range(three - one + 1):
        for four in range(five - three + 1):
            counts = [one, two, three - one - two, four, five - three - four]

            def score(k, metric, counts=counts):
                return (
                    math.fsum(
                        count / {"Recall": 1, "NDCG": math.log2(rank + 1), "MRR": rank}[metric]
                        for rank, count in enumerate(counts[:k], 1)
                    )
                    / n
                )

            if all(
                round(score(k, m), 5) == row[f"{m}@{k}"]
                for k in CUTS
                for m in ("Recall", "NDCG", "MRR")
            ):
                solutions.append(
                    {
                        "ranks_1_to_5": counts,
                        "outside_10": n - ten,
                        "implied_ndcg_10": score(10, "NDCG"),
                    }
                )
    return solutions[0] if len(solutions) == 1 else None


def summarize(rows, n):
    def leaders(group, metric):
        best = max(r[metric] for r in group)
        return {"score": best, "model_ids": [r["model_id"] for r in group if r[metric] == best]}

    top = leaders(rows, "NDCG@10")
    return {
        "n_rows": len(rows),
        "ndcg_10": top,
        "recall_1": leaders(rows, "Recall@1"),
        "dense_ndcg_10": leaders([r for r in rows if r["type"] == "dense"], "NDCG@10"),
        "inferred_for_ndcg_leaders": {
            r["model_id"]: infer_counts(r, n) for r in rows if r["model_id"] in top["model_ids"]
        },
    }


def snapshot(pinned=None):
    if pinned:
        revisions = pinned["revisions"]
        date = pinned["accessed_utc"]
    else:
        revisions = {name: head("spaces", name) for name in SPACES}
        revisions.update({name: head("datasets", name) for name in REPOS})
        date = datetime.now(UTC).date().isoformat()
    hashes = {}
    dataset = corpus(revisions, hashes)
    boards = {name: board(name, revisions[name], hashes) for name in SPACES}
    for table in boards.values():
        table["summary"] = summarize(table["rows"], dataset["queries"])
    return {
        "accessed_utc": date,
        "task": TASK,
        "split": "dev",
        "revisions": revisions,
        "sha256": hashes,
        "dataset": dataset,
        "boards": boards,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline", action="store_true", help="Recompute summaries from the local extract only"
    )
    mode.add_argument("--live", action="store_true", help="Inspect current heads without writing")
    mode.add_argument(
        "--write", action="store_true", help="Replace the snapshot with the latest public data"
    )
    args = parser.parse_args()
    saved = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else None
    if not saved and not (args.live or args.write):
        parser.error("Missing local snapshot. Run with --write first.")
    if args.offline:
        data = saved
    elif args.live or args.write:
        data = snapshot()
        if saved and saved["sha256"] != data["sha256"]:
            print("Source versions or bytes differ from the saved snapshot.")
        print(data["revisions"])
    else:
        data = snapshot(saved)
        if saved != data:
            raise ValueError("Pinned source hashes or extracted results differ from the snapshot.")
    for name, table in data["boards"].items():
        summary = summarize(table["rows"], data["dataset"]["queries"])
        if table["summary"] != summary:
            raise ValueError(f"Inconsistent summary for {name}")
        print(name, summary["n_rows"], summary["ndcg_10"])
    if args.write:
        OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

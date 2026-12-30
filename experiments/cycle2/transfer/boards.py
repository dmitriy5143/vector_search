"""Audit the two versioned RusBEIR results tables, independent of the model run."""

import hashlib
import json
from pathlib import Path

import requests

SNAPSHOTS = {
    "kaengreg/rusBEIR": ("2d78ee50b9e6b1d4075f18606dd0965686af3d81", "data/"),
    "sergeyzh/rusBEIR-lite": ("a8fb7255285e52ef1eefbecd0399cb4a1517db2e", ""),
}
TASK = "rus-scifact"


def fetch():
    tables = {}
    for repo, (version, folder) in SNAPSHOTS.items():
        base = f"https://huggingface.co/spaces/{repo}/resolve/{version}/{folder}"
        files = {}
        for name in ("datasets.json", "results.jsonl"):
            r = requests.get(base + name, timeout=60)
            r.raise_for_status()
            files[name] = r.content
        (task,) = [r for r in json.loads(files["datasets.json"]) if r["name"] == TASK]
        if (task["hf_repo"], task["qrels_repo"], task["split"]) != (
            "kaengreg/rus-scifact",
            "kaengreg/rus-scifact-qrels",
            "test",
        ):
            raise ValueError("Unexpected benchmark")
        rows = []
        for line in files["results.jsonl"].splitlines():
            if line.strip():
                row = json.loads(line)
                v = row["scores"]["datasets"].get(TASK)
                if v is not None:
                    rows.append(
                        {
                            "model": row["model_id"],
                            "verified": row.get("verified"),
                            "date": row.get("date"),
                            "top_k": row.get("rerank_top_k"),
                            "ndcg10": v["NDCG@10"],
                            "recall10": v["Recall@10"],
                        }
                    )
        rows.sort(key=lambda t: (-t["ndcg10"], t["model"]))
        tables[repo] = {
            "source": base + "results.jsonl",
            "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
            "task": task,
            "rows": rows,
        }
        print(repo, len(rows), rows[:2])
    return tables


if __name__ == "__main__":
    data = fetch()
    path = Path(__file__).with_suffix(".json")
    if path.exists():
        if data != json.loads(path.read_text()):
            raise ValueError("Changed benchmark")
    else:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

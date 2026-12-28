"""Reproduce the two external comparisons without importing model code."""

import json
from pathlib import Path

import requests

TABLES = {
    "rusBEIR": "kaengreg/rusBEIR/resolve/2d78ee50b9e6b1d4075f18606dd0965686af3d81/data/results.jsonl",
    "rusBEIR-lite": "sergeyzh/rusBEIR-lite/resolve/a8fb7255285e52ef1eefbecd0399cb4a1517db2e/results.jsonl",
}
DATASET = "sberquad-retrieval"
ROOT = Path(__file__).resolve().parents[1]
output = {}
for title, path in TABLES.items():
    url = "https://huggingface.co/spaces/" + path
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    rows = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    usable = [x for x in rows if DATASET in x["scores"]["datasets"]]
    result = {"source": url, "records": len(rows), "scored": len(usable)}
    for metric in ("NDCG@10", "Recall@10"):
        best = max(usable, key=lambda x, k=metric: x["scores"]["datasets"][DATASET][k])
        values = best["scores"]["datasets"][DATASET]
        result[metric] = {k: best.get(k) for k in ("model_name", "date", "verified")}
        result[metric].update({k: values[k] for k in ("NDCG@10", "Recall@10", "Recall@1")})
    output[title] = result
(ROOT / "results" / "tables.json").write_text(
    json.dumps(output, indent=2, ensure_ascii=False) + "\n"
)
print(json.dumps(output, indent=2))

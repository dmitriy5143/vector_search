"""Reader selection on held-out training questions with known passages."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from .data import canonical, partition, rows
from .metrics import qa_metrics
from .qa_cache import predict
from .reader import QwenReader


def calibration(n=128):
    # No validation label enters selection. Exclude every training question used by the ranker.
    _, train, _ = partition("train")
    validation = rows("validation")
    questions = {canonical(x["question"]) for x in train + validation}
    contexts = {canonical(x["context"]) for x in validation}
    eligible = [
        r
        for r in rows("train")
        if canonical(r["question"]) not in questions and canonical(r["context"]) not in contexts
    ]
    rng = np.random.default_rng(31415)
    return [eligible[i] for i in rng.choice(len(eligible), size=n, replace=False)]


def check_model(reader):
    models = requests.get(reader.base + "/models", timeout=10).json()["data"]
    if reader.model not in {m["id"] for m in models}:
        raise ValueError(f"{reader.model} not served at {reader.base}")


def evaluate(row):
    record = predict(row["question"], row["context"])
    response = record["answer"]
    start = row["context"].find(response) if response else -1
    em, f1 = qa_metrics(response, row["answers"]["text"])
    return {
        "id": row["id"],
        "start": start,
        "length": len(response),
        "em": em,
        "f1": f1,
        "seconds": record["seconds"],
    }


def main():
    reader = QwenReader()
    check_model(reader)
    cases = calibration()
    records = []
    with ThreadPoolExecutor(4) as pool:
        for i, record in enumerate(pool.map(evaluate, cases), 1):
            records.append(record)
            if i % 16 == 0:
                print(i, flush=True)
    metrics = {k: float(np.mean([x[k] for x in records])) for k in ("em", "f1", "seconds")}
    metrics["abstain"] = sum(x["start"] < 0 for x in records)
    print(metrics, flush=True)
    dest = Path("results") / ("reader_" + reader.model.replace("/", "_") + ".json")
    dest.write_text(
        json.dumps(
            {"model": reader.model, "n": len(cases), "metrics": metrics, "records": records},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

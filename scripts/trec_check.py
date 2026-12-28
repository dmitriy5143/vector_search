"""Optional independent check, pip install pytrec-eval-terrier==0.5.11."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytrec_eval

root = Path(__file__).resolve().parents[1]
with (root / ".cache/rusbeir/validation.tsv").open() as file:
    qrels = {
        r["query-id"]: {r["corpus-id"]: int(r["score"])}
        for r in csv.DictReader(file, delimiter="\t")
    }
rankings = np.load(root / "results/rusbeir_top10.npz")
summary = json.loads((root / "results/rusbeir.json").read_text())
evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
for method, scores in summary["methods"].items():
    run = {
        str(q): {str(d): float(10 - i) for i, d in enumerate(top)}
        for q, top in zip(rankings["qid"], rankings[method], strict=True)
    }
    actual = evaluator.evaluate(run)
    assert len(actual) == len(qrels) == 5036
    value = math.fsum(row["ndcg_cut_10"] for row in actual.values()) / len(qrels)
    print(f"{method:20s} {value:.8f}")
    assert math.isclose(value, scores["ndcg10"], abs_tol=1e-12, rel_tol=0)

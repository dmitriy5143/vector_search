"""Audit TREC rankings against pinned RusBEIR dev data with Python's standard library.

No model code, prediction archives, Google metadata or local evaluation
library are imported. The official files can also be supplied locally.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean
from urllib.request import urlopen

BASE = "https://huggingface.co/datasets/kaengreg/rus-xquad"
REPO = BASE + "/resolve/10e84c49c62a703744e15477894e10e5ecda8035/"
FILES = {
    "dev.tsv": (
        BASE + "-qrels/resolve/78fe3acd94ae4d463d5545755cc5a007c8c71dd8/dev.tsv",
        "2ba01bfb909a4549171d6c086c1afea5a1edc154b67c0dd7bdcc99e8cbe537da",
    ),
    "queries.jsonl": (
        REPO + "queries.jsonl",
        "71287692e0ef160e620ce085e7ba2cad5f626ca9076cfc948fbe7786a9dcbedf",
    ),
    "corpus.jsonl": (
        REPO + "corpus.jsonl",
        "dfad07fa234ade2cf53ed315756ba561250dc752e87178a88005e4edb7482cc5",
    ),
}
OUT = Path("results")
RUNS = {
    "primary": "xquad_primary",
    "forward": "xquad_forward",
    "adaptive": "xquad",
    "wide": "xquad_wide",
    "mini100": "xquad_mini100",
    "primary_full": "xquad_primary_full",
    "forward_full": "xquad_forward_full",
    "wide_full": "xquad_wide_full",
    "mini100_full": "xquad_mini100_full",
    "gdn_mean": "effdl/gated_deltanet_mean",
    "linear_mean": "effdl/linear_attn_mean",
    "linear_live": "effdl/linear_live",
    "gdn_tail": "effdl/gdn_tail",
    "gdn_bge_tail": "effdl/gdn_bge_tail",
    "gdn_reader": "effdl/gdn_reader",
    "gdn_document_tail": "effdl/gdn_document_tail",
    "gdn_risk": "effdl/gdn_risk",
    "gdn_risk_bge_only": "effdl/gdn_risk_bge_only",
    "gdn_compact": "effdl/gdn_compact",
    "gdn_full": "effdl/gdn_full",
    "gdn_joint": "effdl/gdn_joint",
    "gdn_pairs": "effdl/gdn_pairs",
    "bge_pairs": "effdl/bge_pairs",
}
TAGS = {
    "gdn_mean": "gated_deltanet_mean",
    "linear_mean": "linear_attn_mean",
    "linear_live": "effdl_linear",
}
BUDGETS = (93, 166)
LEADER_RULES = ("gdn_check", "bge_gap", "pool2", "gdn_signed")
RESCUE_RULES = ("gdn", "mha")


def leader_tags(budget):
    # rescue_control and pool2 are identical. The bundle builder verifies the full lists.
    return [f"all{budget}_{k}" for k in LEADER_RULES] + [
        f"rescue{budget}_{k}" for k in RESCUE_RULES
    ]


for budget in BUDGETS:
    RUNS.update({tag: f"effdl/{tag}" for tag in leader_tags(budget)})


def lines(name, directory):
    url, digest = FILES[name]
    if directory is not None:
        raw = (directory / name).read_bytes()
    else:
        with urlopen(url, timeout=90) as f:
            raw = f.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Bad digest for {name}")
    return raw.decode("utf8").splitlines()


def rank_file(data, refs, docs, expected_tag=None):
    run = {q: {} for q in refs}
    for line in data.splitlines():
        q, marker, doc, i, v, tag = line.split()
        if marker != "Q0" or (expected_tag is not None and tag != expected_tag):
            raise ValueError(f"Unexpected TREC marker or run tag for {q}")
        if q not in run or doc not in docs or doc in run[q]:
            raise ValueError(f"Unknown or repeated pair for {q}")
        if int(i) != len(run[q]) + 1 or float(v) != 11 - int(i):
            raise ValueError(f"Inconsistent ordering in {q}")
        run[q][doc] = int(i)
    if any(len(x) != 10 for x in run.values()):
        raise ValueError("Expected top ten for every query ID")
    return {q: run[q].get(d, 0) for q, d in refs.items()}


def ndcg(rank):
    return 1 / math.log2(1 + rank) if rank else 0.0


def metrics(ranks):
    """Report each of the public leaderboard cutoffs on the full dev set."""
    row = {}
    n = len(ranks)
    for k in (1, 3, 5, 10):
        found = [r for r in ranks.values() if 1 <= r <= k]
        row[f"NDCG@{k}"] = round(math.fsum(ndcg(r) for r in found) / n, 5)
        row[f"Recall@{k}"] = round(len(found) / n, 5)
        row[f"MRR@{k}"] = round(math.fsum(1 / r for r in found) / n, 5)
        row[f"P@{k}"] = round(len(found) / (k * n), 5)
    return row


def summary(ranks, questions, refs):
    counts = Counter(questions.values())
    distinct = [q for q in refs if counts[questions[q]] == 1]
    topics = {q: doc.rsplit("/", 1)[0] for q, doc in refs.items()}
    articles = sorted(set(topics.values()))
    scores = {q: ndcg(r) for q, r in ranks.items()}
    drop = {t: fmean(scores[q] for q in refs if topics[q] != t) for t in articles}
    macro = fmean(fmean(scores[q] for q in refs if topics[q] == t) for t in articles)
    return {
        "cutoffs": metrics(ranks),
        "ndcg10": fmean(scores.values()),
        "recall1": fmean(r == 1 for r in ranks.values()),
        "recall10": fmean(r != 0 for r in ranks.values()),
        "unique_only_n": len(distinct),
        "unique_only_ndcg10": fmean(scores[q] for q in distinct),
        "macro_article": macro,
        "leave_article_out": drop,
    }


def compare(a, b):
    drop = {t: v - b["leave_article_out"][t] for t, v in a["leave_article_out"].items()}
    return {
        "delta": a["ndcg10"] - b["ndcg10"],
        "without_repeated_questions": a["unique_only_ndcg10"] - b["unique_only_ndcg10"],
        "article_macro_delta": a["macro_article"] - b["macro_article"],
        "leave_one_article_out_delta_min": min(drop.values()),
        "leave_one_article_out_delta_max": max(drop.values()),
        "leave_one_article_out_positive": sum(d > 1e-12 for d in drop.values()),
    }


def paired_change(ranks, table, method, control):
    a, b = ranks[method], ranks[control]
    return {
        "control": control,
        "gains_at_1": [q for q in a if a[q] == 1 and b[q] != 1],
        "losses_at_1": [q for q in a if a[q] != 1 and b[q] == 1],
        "changed_gold_ranks": sum(a[q] != b[q] for q in a),
        **compare(table[method], table[control]),
    }


def audit(directory):
    questions = {r["_id"]: r["text"] for r in map(json.loads, lines("queries.jsonl", directory))}
    docs = {r["_id"] for r in map(json.loads, lines("corpus.jsonl", directory))}
    rows = list(csv.DictReader(lines("dev.tsv", directory), delimiter="\t"))
    refs = {r["query-id"]: r["corpus-id"] for r in rows if r["score"] == "1"}
    if (
        len(refs) != len(rows)
        or len(refs) != 1190
        or refs.keys() != questions.keys()
        or set(refs.values()) != docs
        or len(docs) != 240
    ):
        raise ValueError("Unexpected task")
    table, ranks = {}, {}
    for k, name in RUNS.items():
        data = gzip.decompress((OUT / (name + ".trec.gz")).read_bytes()).decode()
        ranks[k] = rank_file(data, refs, docs, TAGS.get(k, k))
        table[k] = summary(ranks[k], questions, refs)
    controls = {}
    for budget in BUDGETS:
        for rule in ("gdn_check", "gdn_signed"):
            controls[f"all{budget}_{rule}"] = f"all{budget}_bge_gap"
        for rule in RESCUE_RULES:
            controls[f"rescue{budget}_{rule}"] = f"all{budget}_pool2"
    return {
        "run_count": len(table),
        "queries": len(questions),
        "distinct_questions": len(set(questions.values())),
        "articles": len(table["primary"]["leave_article_out"]),
        "primary_minus": {
            k: compare(table["primary"], v) for k, v in table.items() if k != "primary"
        },
        "leader_comparisons": {k: paired_change(ranks, table, k, v) for k, v in controls.items()},
        "budget_166_minus_93": {
            k: paired_change(ranks, table, k, v)
            for k, v in zip(leader_tags(166), leader_tags(93), strict=True)
        },
        "runs": table,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, help="Local directory with pinned qrels and JSONL"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="Save the independent audit")
    action.add_argument(
        "--verify",
        action="store_true",
        help="Compare the complete audit with the saved result, without updating it",
    )
    args = parser.parse_args()
    result = audit(args.directory)
    if args.verify:
        expected = json.loads((OUT / "xquad_audit.json").read_text())
        if result != expected:
            changed = [
                key
                for key in sorted(result.keys() | expected.keys())
                if key not in result or key not in expected or result[key] != expected[key]
            ]
            raise ValueError(f"TREC audit disagrees with xquad_audit.json: {changed}")
    print(f"{result['run_count']} complete rankings, {result['queries']} queries each")
    for k, x in result["runs"].items():
        print(
            f"{k:18s} nDCG@10 {x['ndcg10']:.10f}   Recall@1 {x['recall1']:.10f}   Recall@10 {x['recall10']:.10f}"
        )
    print(json.dumps(result["primary_minus"], indent=2))
    if args.write:
        (OUT / "xquad_audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

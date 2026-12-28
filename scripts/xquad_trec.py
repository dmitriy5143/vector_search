"""Verify Google XQuAD-ru against RusBEIR dev, then export the frozen top ten.

Run from the repository root with python -m scripts.xquad_trec. External files
are pinned by revision and SHA-256. No model is loaded and nothing is uploaded.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter

import numpy as np
import requests

from src.experiment import xquad
from src.experiment.cascade import GAP
from src.experiment.evaluate import OUT
from src.experiment.expand import depths
from src.experiment.local_cascade import rank

BASE = "https://huggingface.co/datasets/kaengreg/rus-xquad"
REPO = BASE + "/resolve/10e84c49c62a703744e15477894e10e5ecda8035/"
QRELS = BASE + "-qrels/resolve/78fe3acd94ae4d463d5545755cc5a007c8c71dd8/dev.tsv"
FILES = {
    "corpus.jsonl": "dfad07fa234ade2cf53ed315756ba561250dc752e87178a88005e4edb7482cc5",
    "queries.jsonl": "71287692e0ef160e620ce085e7ba2cad5f626ca9076cfc948fbe7786a9dcbedf",
    "dev.tsv": "2ba01bfb909a4549171d6c086c1afea5a1edc154b67c0dd7bdcc99e8cbe537da",
}
SPACES = {
    "kaengreg/rusBEIR": (
        "2d78ee50b9e6b1d4075f18606dd0965686af3d81/data/",
        "97c9002f0dde7570525300c8086186b04e6fb639eddf2b91e5b931008f2df2af",
        "9bdcd8f79774a5c29dcf04fa6f019bbde3f55c9d575b94776c68d183bfcf277b",
    ),
    "sergeyzh/rusBEIR-lite": (
        "a8fb7255285e52ef1eefbecd0399cb4a1517db2e/",
        "6bd0de1e4af308132c53b388258e68496657bb851da63179f9a84fcd3421fd02",
        "1fa4a4959170f0b05d970059fc25744708d2723f5d850af4c3c33940e1f12cff",
    ),
}
TARGET = OUT / "xquad.trec.gz"


def fetch(url, digest):
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    raw = response.content
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {url}")
    return raw.decode("utf-8")


def rusbeir_mapping(docs, examples, gold):
    """Match literal text including any whitespace or byte-order mark."""
    corpus = list(map(json.loads, fetch(REPO + "corpus.jsonl", FILES["corpus.jsonl"]).splitlines()))
    queries = list(
        map(json.loads, fetch(REPO + "queries.jsonl", FILES["queries.jsonl"]).splitlines())
    )
    judgments = list(csv.DictReader(fetch(QRELS, FILES["dev.tsv"]).splitlines(), delimiter="\t"))
    if (len(corpus), len(queries), len(judgments)) != (240, 1190, 1190):
        raise ValueError("Unexpected rus-xquad split")
    if any(row["title"] for row in corpus):
        raise ValueError("Unexpected document titles")
    by_text = {x["text"]: x["_id"] for x in corpus}
    if sorted(by_text) != docs or len(set(by_text.values())) != len(corpus):
        raise ValueError("Document set or IDs differ")
    # Question strings can repeat. Match by ID and verify the full string.
    original = {x["id"]: x["question"] for x in examples}
    if len(original) != len(queries) or original != {x["_id"]: x["text"] for x in queries}:
        raise ValueError("Question IDs or texts differ")
    doc_ids = [by_text[text] for text in docs]
    refs = {r["query-id"]: (r["corpus-id"], int(r["score"])) for r in judgments}
    expected = {q["id"]: (doc_ids[i], 1) for q, i in zip(examples, gold, strict=True)}
    if refs != expected:
        raise ValueError("Positive document IDs or relevance scores differ")
    print(
        f"Matched {len(docs)} texts and {len(refs)} qrels for {len(set(original.values()))} distinct questions"
    )
    return doc_ids, refs


def adaptive_run():
    docs, examples, gold = xquad.corpus()
    doc_ids, refs = rusbeir_mapping(docs, examples, gold)
    saved = json.loads((OUT / "xquad.json").read_text())
    with np.load(OUT / "xquad.npz") as data:
        np.testing.assert_array_equal(data["qid"], [r["id"] for r in examples])
        np.testing.assert_array_equal(data["gold"], gold)
        if saved["sha256"] != xquad.SHA or xquad.summarize(data)["methods"] != saved["methods"]:
            raise ValueError("Frozen experiment does not match the recorded scores")
        blend, logits = data["scores"], data["logits"]
        depth = np.where(blend[:, 0] - blend[:, 1] < GAP, depths(logits[:, :6]), 0)
        order = rank(data["ids"], blend, data["learned"], logits, depth)
    lines = []
    for q, hits in zip(examples, order, strict=True):
        for pos, index in enumerate(hits, 1):
            lines.append(f"{q['id']} Q0 {doc_ids[index]} {pos} {11 - pos} adaptive\n")
    return "".join(lines).encode(), refs, saved["methods"]["adaptive"]


def verify_scores(payload, refs, metrics, trec_eval=False):
    """Independently evaluate the TREC rows using the external document IDs."""
    run = {qid: {} for qid in refs}
    for line in payload.decode().splitlines():
        qid, _, doc, position, score, _ = line.split()
        if int(position) != len(run[qid]) + 1 or int(score) != 11 - int(position):
            raise ValueError("Inconsistent TREC ordering")
        run[qid][doc] = int(score)
    if any(len(r) != 10 for r in run.values()):
        raise ValueError("Missing or repeated documents")
    ranks = [11 - run[q].get(doc, 0) for q, (doc, _) in refs.items()]
    ndcg = math.fsum(1 / math.log2(r + 1) for r in ranks if r <= 10) / len(ranks)
    np.testing.assert_allclose(ndcg, metrics["ndcg10"], rtol=0, atol=1e-12)
    print("Gold ranks (11 means missing):", sorted(Counter(ranks).items()))
    print(f"nDCG@10 = {ndcg:.10f}")
    if trec_eval:
        import pytrec_eval

        qrels = {q: {doc: value} for q, (doc, value) in refs.items()}
        scores = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.1,10"}).evaluate(run)
        if scores.keys() != qrels.keys():
            raise ValueError("TREC evaluator omitted some questions")
        for field, key in (("ndcg_cut_10", "ndcg10"), ("recall_1", "hit1"), ("recall_10", "hit10")):
            value = math.fsum(s[field] for s in scores.values()) / len(scores)
            np.testing.assert_allclose(value, metrics[key], rtol=0, atol=1e-12)
            print("pytrec_eval", field, value)


def compare_spaces():
    for name, (rev, schema_hash, scores_hash) in SPACES.items():
        url = f"https://huggingface.co/spaces/{name}/resolve/{rev}"
        entries = json.loads(fetch(url + "datasets.json", schema_hash))
        entry = next(r for r in entries if r["name"] == "rus-xquad")
        if (entry["hf_repo"], entry["qrels_repo"], entry["split"]) != (
            "kaengreg/rus-xquad",
            "kaengreg/rus-xquad-qrels",
            "dev",
        ):
            raise ValueError(f"Unexpected dataset for {name}")
        rows = [
            json.loads(s)
            for s in fetch(url + "results.jsonl", scores_hash).splitlines()
            if s.strip()
        ]
        valid = [
            (r, r["scores"]["datasets"]["rus-xquad"])
            for r in rows
            if "rus-xquad" in r["scores"]["datasets"]
        ]
        print(name, len(valid), "scored of", len(rows))
        for metric in ("NDCG@10", "Recall@1", "Recall@10"):
            best = max(v[metric] for _, v in valid)
            print(metric, best, [r["model_name"] for r, v in valid if v[metric] == best])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check the saved run without writing")
    parser.add_argument("--tables", action="store_true", help="compare two pinned Spaces")
    parser.add_argument("--trec-eval", action="store_true", help="also use pytrec-eval-terrier")
    args = parser.parse_args()
    payload, refs, metrics = adaptive_run()
    if args.verify and gzip.decompress(TARGET.read_bytes()) != payload:
        raise ValueError("Saved ranking differs from the frozen cascade")
    verify_scores(payload, refs, metrics, args.trec_eval)
    if args.tables:
        compare_spaces()
    if not args.verify:
        TARGET.write_bytes(gzip.compress(payload, mtime=0))
    print(TARGET, hashlib.sha256(TARGET.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

"""Recompute US@20 features and inspect M training overlap before fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.cycle2.longmem import benchmark as b
from experiments.cycle2.longmem import full, full_input, full_metrics, oof

PROTOCOL = "65db06130c6c38bf8b81ce1c633f1c14e0f6fb51d23e197b2cf6aad8e25a23f0"
PREDICTIONS = "b47d784be0e11e4384f92710a62ad8839423216b61e8b0a1e249fa0f6e729e08"
COLUMNS = (
    "fold",
    "train",
    "held",
    "shared_distractor_texts",
    "held_gold_in_train_distractors",
    "held_distractors_in_train_gold",
)


def reference():
    file = b.HERE / "full_predictions.json"
    b.require(b.sha(b.HERE / "adapt_protocol.md") == PROTOCOL, "protocol changed")
    b.require(b.sha(file) == PREDICTIONS, "transfer run changed")
    data = json.loads(file.read_text())
    full_metrics.check_pairs(data)
    b.require(len(data["pairs"]) == 470, "missing held examples")
    return data["pairs"]


def overlaps(checks, parts):
    """Count held positives observed as negatives, in full histories and in US@20."""
    audit = oof.audit(checks, parts)
    seen = np.zeros((len(checks), 2), dtype=bool)
    for held in range(5):
        for j, field in enumerate(("other_text", "candidate_negatives")):
            train = set().union(*(checks[i][field] for i in np.flatnonzero(parts != held)))
            for i in np.flatnonzero(parts == held):
                seen[i, j] = bool(checks[i]["gold_text"] & train)
    b.require(not (seen[:, 1] & ~seen[:, 0]).any(), "inconsistent overlap flags")
    return seen, np.asarray([[a[k] for k in COLUMNS] for a in audit], dtype=np.int64)


def build(root, download=False):
    pairs = reference()
    by_index = {q["index"]: q for q in pairs}
    frozen = json.loads((b.HERE / "oof.json").read_text())["predictions"]
    original, train_s = full.reference(b.source(root, "s", download), frozen)
    nodes, edges, targets = [], [], []
    checks = []
    observed = []
    for i, row in enumerate(full_input.rows(full_input.source(root, download))):
        if i not in by_index:
            b.require(row["question_id"].endswith("_abs"), "missing query")
            continue
        r = by_index[i]
        ref = original[row["question_id"]]
        sessions = b.texts(row)
        meta = full.compare(row, ref, sessions, i, train_s[ref["fold"]])
        b.require(
            isinstance(meta, dict) and all(r[k] == v for k, v in meta.items()),
            "question, positive sessions, split or duplicate grouping changed",
        )
        x, e, candidates = oof.features(row["question"], sessions)
        b.require(candidates == r["candidates"], "M US@20 changed")
        observed.append(i)
        nodes.append(x)
        edges.append(e)
        targets.append([j in r["gold"] for j in candidates])
        texts = [oof.doc_hash(s) for s in sessions]
        checks.append(
            {
                "query": {oof.canon(row["question"])},
                "gold_ids": set(row["answer_session_ids"]),
                "gold_text": {texts[j] for j in r["gold"]},
                "other_text": {t for j, t in enumerate(texts) if j not in r["gold"]},
                "candidate_negatives": {texts[j] for j in candidates if j not in r["gold"]},
            }
        )
        if len(observed) % 50 == 0:
            print("Features", len(observed), flush=True)
    b.require(i == 499 and observed == list(by_index), "incomplete M or wrong ordering")
    parts = np.array([r["fold"] for r in pairs])
    seen, audit = overlaps(checks, parts)
    return {
        "x": np.stack(nodes),
        "edges": np.stack(edges),
        "gold": np.asarray(targets),
        "valid": np.ones((len(targets), oof.TOP), dtype=bool),
        "seen": seen,
        "audit": audit,
    }


def digest(data):
    h = hashlib.sha256()
    for key in sorted(data):
        arr = data[key]
        h.update(f"{key} {arr.shape} {arr.dtype}\n".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    values = build(args.data, args.download)
    np.savez_compressed(args.data / "adapt_inputs.npz", **values)
    print("Numeric archive digest", digest(values))
    print("Training exposure (all, shortlist)", values["seen"].sum(0).tolist())
    print(values["audit"])

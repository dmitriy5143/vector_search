"""Paired S / full M evaluation with all lexical scores and frozen S selectors."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.cycle2.longmem import benchmark as b
from experiments.cycle2.longmem import full_input, oof

PROTOCOL = "ef4da8dbd072cfd7ceb3788bd9f360d5f207fed4704137df0f591b2dfc56b0f9"
WEIGHTS = "492827eaf614dbf85ab92ef55186c65ecd5dca5ce165965f098307667a5ca493"
FROZEN = b.HERE / "oof.safetensors"


def evidence(row, keys):
    """Match by ID only for evaluation. Repeated distractor IDs never define hits."""
    ids = row["haystack_session_ids"]
    targets = set(row["answer_session_ids"])
    if (
        len(keys) != len(ids)
        or not targets
        or len(targets) != len(row["answer_session_ids"])
        or any(ids.count(t) != 1 for t in targets)
    ):
        return None
    return {t: keys[j] for j, t in enumerate(ids) if t in targets}


def reference(path, meta):
    """Collect S pairing keys and training exposures, kept separate from scoring."""
    lookup = {r["index"]: r for r in meta}
    by_id = {}
    train = [defaultdict(set) for _ in range(5)]
    for i, row in enumerate(full_input.rows(path)):
        if i not in lookup:
            b.require(row["question_id"].endswith("_abs"), "missing S prediction")
            continue
        r = lookup[i]
        sessions = b.texts(row)
        keys = list(map(b.session_key, sessions))
        gold = evidence(row, keys)
        qid = row["question_id"]
        b.require(gold and qid not in by_id, "missing or repeated S ID")
        by_id[qid] = {
            "index": i,
            "question": row["question"],
            "gold": gold,
            "sessions": Counter(keys),
            "fold": r["fold"],
            "kind": row["question_type"],
        }
        docs = [oof.doc_hash(s) for s in sessions]
        positives = {j for j, k in enumerate(keys) if k in gold.values()}
        b.require(len(positives) == len(gold), "unexpected S evidence duplicates")
        for fold, seen in enumerate(train):
            if r["fold"] == fold:
                continue
            seen["queries"].add(oof.canon(row["question"]))
            seen["gold_ids"].update(gold)
            seen["gold"].update(docs[j] for j in positives)
            seen["other"].update(k for j, k in enumerate(docs) if j not in positives)
            seen["training_candidates"].update(docs[j] for j in r["candidates"])
    b.require(i == 499 and len(by_id) == 470, "incomplete S data")
    return by_id, train


def compare(row, ref, sessions, index, seen):
    keys = list(map(b.session_key, sessions))
    gold = evidence(row, keys)
    if row["question"] != ref["question"]:
        return "question_text"
    if gold is None:
        return "invalid_target_id"
    if gold.keys() != ref["gold"].keys():
        return "target_ids"
    if gold != ref["gold"]:
        return "target_text"
    by_key = defaultdict(list)
    for j, key in enumerate(keys):
        by_key[key].append(j)
    ids = row["haystack_session_ids"]
    positions = [j for j, t in enumerate(ids) if t in gold]
    docs = [oof.doc_hash(s) for s in sessions]
    support = {docs[j] for j in positions}
    other = {t for j, t in enumerate(docs) if j not in positions}
    b.require(
        oof.canon(row["question"]) not in seen["queries"]
        and not (gold.keys() & seen["gold_ids"] or support & seen["gold"]),
        "M support or question in training positives",
    )
    doc_counts = Counter(keys)
    texts_by_id = defaultdict(set)
    for sid, key in zip(ids, keys, strict=True):
        texts_by_id[sid].add(key)
    return {
        "index": index,
        "pair": ref["index"],
        "fold": ref["fold"],
        "n": len(keys),
        "gold": positions,
        "duplicates": [group for group in by_key.values() if len(group) > 1],
        "repeated_ids": len(ids) - len(set(ids)),
        "conflicting_ids": sum(len(values) > 1 for values in texts_by_id.values()),
        "s_sessions_absent_in_m": sum((ref["sessions"] - doc_counts).values()),
        "type_changed": row["question_type"] != ref["kind"],
        "support_in_train_distractors": len(support & seen["other"]),
        "support_in_train_candidates": len(support & seen["training_candidates"]),
        "distractors_in_train_support": len(other & seen["gold"]),
        "distractors_in_train_distractors": len(other & seen["other"]),
    }


def prepare_m(path, by_id, train):
    ids = defaultdict(list)
    exclusions = {}
    skipped = []
    features = {}
    for i, row in enumerate(full_input.rows(path)):
        qid = row["question_id"]
        if qid.endswith("_abs"):
            skipped.append(i)
            continue
        ids[qid].append(i)
        if qid not in by_id:
            exclusions[i] = "unknown_id"
            continue
        ref = by_id[qid]
        sessions = b.texts(row)
        check = compare(row, ref, sessions, i, train[ref["fold"]])
        if isinstance(check, str):
            exclusions[i] = check
            continue
        # Both paths use only question and (role, text). IDs reappear only as offsets.
        x, edges, candidates = oof.features(row["question"], sessions)
        order = sorted(range(len(sessions)), key=lambda j: b.session_key(sessions[j]))
        scores = b.rank(row["question"], [sessions[j] for j in order])
        check["pred"] = {name: [order[j] for j in pred] for name, pred in scores.items()}
        check["candidates"] = candidates
        b.require(candidates[:10] == check["pred"]["US"], "shortlist mismatch")
        features[i] = check, x, edges
        if len(features) % 25 == 0:
            print("M", len(features), flush=True)
    b.require(i == 499, "incomplete M data")
    for group in ids.values():
        if len(group) > 1:
            for i in group:
                features.pop(i, None)
                exclusions[i] = "duplicate_question_id"
    records, nodes, links = zip(*features.values(), strict=True)
    pairs = {r["pair"] for r in records}
    report = {
        "abstentions": skipped,
        "excluded_m": [[i, exclusions[i]] for i in sorted(exclusions)],
        "excluded_s": sorted(r["index"] for r in by_id.values() if r["index"] not in pairs),
        "pairs": list(records),
    }
    inputs = {
        "x": np.stack(nodes),
        "edges": np.stack(links),
        "valid": np.ones((len(records), oof.TOP), dtype=bool),
    }
    return report, inputs


def replay(s_data, s_meta, m_data, m_meta):
    """Apply each S fold's original scaler and ensemble separately to S and M."""
    import torch
    from safetensors.torch import load_file

    from scripts import assoc_fit
    from scripts.chain_fit import infer
    from src.effdl.chain import ChainSelector

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    weights = load_file(FROZEN, device="cpu")
    s_folds = np.array([r["fold"] for r in s_meta])
    m_folds = np.array([r["fold"] for r in m_meta])
    for fold in range(5):
        norm = assoc_fit.stats(s_data, s_folds != fold)
        held = [
            (assoc_fit.transform(data, mask, norm, "cpu"), [meta[j] for j in np.flatnonzero(mask)])
            for data, meta, mask in (
                (s_data, s_meta, s_folds == fold),
                (m_data, m_meta, m_folds == fold),
            )
            if mask.any()
        ]
        for model in oof.NETS:
            nets = []
            for seed in oof.SEEDS:
                tag = f"{fold}.{model}.{seed}."
                net = ChainSelector(model, s_data["x"].shape[-1], s_data["edges"].shape[-1])
                net.load_state_dict(
                    {k.removeprefix(tag): v for k, v in weights.items() if k.startswith(tag)}
                )
                nets.append(net.eval())
            for mode in ("full", "zero") if model == "graph_contrast" else ("full",):
                name = model if mode == "full" else "zero"
                for inputs, rows in held:
                    positions = infer(nets, inputs, oof.STEPS, mode)
                    for r, idx in zip(rows, positions, strict=True):
                        r[name] = [r["candidates"][j] for j in idx]
        print("Replayed fold", fold, flush=True)


def rebuild(root, download):
    raw_m = full_input.source(root, download)
    raw_s = b.source(root, "s", download)
    s_data, meta, audit = oof.build(root)
    frozen = json.loads((b.HERE / "oof.json").read_text())
    b.require(audit == frozen["audit"], "changed S split")
    by_id, seen = reference(raw_s, meta)
    archive, m_data = prepare_m(raw_m, by_id, seen)
    replay(s_data, meta, m_data, archive["pairs"])
    b.require(meta == frozen["predictions"], "S predictions changed")
    return archive


def main():
    from experiments.cycle2.longmem.full_metrics import summarize

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Recompute from S and all of M in this directory")
    p.add_argument("--download", action="store_true", help="Download missing snapshots into --data")
    p.add_argument("--save", action="store_true", help="Replace full archives after recomputation")
    args = p.parse_args()
    if (args.download or args.save) and not args.data:
        p.error("provide --data")
    b.require(b.sha(b.HERE / "full_protocol.md") == PROTOCOL, "protocol changed")
    b.require(b.sha(FROZEN) == WEIGHTS, "unexpected S weights")
    pred = b.HERE / "full_predictions.json"
    summary = b.HERE / "full_summary.json"
    data = rebuild(args.data, args.download) if args.data else json.loads(pred.read_text())
    report = summarize(data)
    if args.save:
        pred.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        summary.write_text(json.dumps(report, indent=2) + "\n")
    else:
        b.require(data == json.loads(pred.read_text()), "M archive changed")
        b.require(report == json.loads(summary.read_text()), "M report changed")
    print("S / M pairs", len(data["pairs"]))
    print("US@20 ceiling", report["all"]["ceiling"])
    print("GDN-2", report["all"]["methods"]["graph_contrast"])


if __name__ == "__main__":
    main()

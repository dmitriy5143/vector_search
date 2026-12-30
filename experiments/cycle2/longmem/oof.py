"""Exploratory grouped training on S after the original lexical comparison."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np

from experiments.cycle2.longmem import benchmark as b

PROTOCOL = "f474e73aa4114efa7a0d3a619267d1b09e0a6e0613e7873a541a58d171fbc1e7"
TOP = 20
STEPS = 5
NETS = ("graph_contrast", "graph_attention", "graph_mlp")
SEEDS = (42, 43, 44)


def canon(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def doc_hash(session):
    return hashlib.sha256(canon(" ".join(t for _, t in session)).encode()).digest()


def words(text):
    return set(map(b.stem, b.TOKEN.findall(text.lower())))


def features(question, sessions):
    """Features from six lexical channels, query coverage and pairwise overlaps."""
    query = words(question)
    scale = max(1, len(query))
    order = sorted(range(len(sessions)), key=lambda i: b.session_key(sessions[i]))
    docs = [sessions[i] for i in order]
    channels = b.channels(question, docs)
    top = sorted(range(len(docs)), key=channels["US"].__getitem__, reverse=True)[:TOP]
    indices = [order[j] for j in top]
    columns = []
    for scores in channels.values():
        peak = max(scores) or 1.0
        columns.extend([[s / peak for s in scores], [11 * x for x in b.reciprocal(scores)]])
    all_tokens = []
    coverage = []
    nodes = []
    for j in top:
        user, assistant = set(), set()
        for role, text in docs[j]:
            (user if role == "user" else assistant).update(words(text))
        full = user | assistant
        all_tokens.append(full)
        coverage.append(query & full)
        nodes.append(
            [v[j] for v in columns] + [len(query & g) / scale for g in (user, assistant, full)]
        )
    edges = np.zeros((TOP, TOP, 6), np.float32)
    for i, first in enumerate(coverage):
        for j, second in enumerate(coverage):
            if i == j:
                continue
            n = len(all_tokens[i] & all_tokens[j])
            edges[i, j] = [
                len(first | second) / scale,
                len(second - first) / scale,
                len(first - second) / scale,
                len(first & second) / scale,
                n / max(1, len(all_tokens[i]) + len(all_tokens[j]) - n),
                n / max(1, len(all_tokens[j])),
            ]
    return np.asarray(nodes, dtype=np.float32), edges, indices


def folds(groups):
    unique = np.unique(groups)
    np.random.default_rng(2025).shuffle(unique)
    by_group = {g: i for i, part in enumerate(np.array_split(unique, 5)) for g in part}
    return np.asarray([by_group[g] for g in groups])


def audit(items, parts):
    result = []
    for held in range(5):
        train = [i for i in range(len(items)) if parts[i] != held]
        test = [i for i in range(len(items)) if parts[i] == held]

        def sets(indices):
            return [
                set().union(*(items[i][key] for i in indices))
                for key in ("query", "gold_ids", "gold_text", "other_text")
            ]

        a, b0, g, d = sets(train)
        aa, bb, gg, dd = sets(test)
        b.require(not (a & aa or b0 & bb or g & gg), "group overlap")
        result.append(
            {
                "fold": held,
                "train": len(train),
                "held": len(test),
                "shared_distractor_texts": len(d & dd),
                "held_gold_in_train_distractors": len(gg & d),
                "held_distractors_in_train_gold": len(dd & g),
            }
        )
    return result


def build(root, download=False):
    s = json.loads((b.HERE / "predictions.json").read_text())["s"]
    reference = {q["index"]: q for q in s}
    features_x = []
    features_e = []
    checks = []
    metadata = []
    links = []
    for index, q in enumerate(b.rows(b.source(root, "s", download))):
        if q["question_id"].endswith("_abs"):
            continue
        sessions = b.texts(q)
        x, edges, candidates = features(q["question"], sessions)
        example = reference[index]
        gold = example["gold"]
        ids = q["haystack_session_ids"]
        b.require(
            gold == [j for j, t in enumerate(ids) if t in q["answer_session_ids"]], "labels changed"
        )
        b.require(candidates[:10] == example["pred"]["US"], "changed shortlist")
        features_x.append(x)
        features_e.append(edges)
        metadata.append({"index": index, "candidates": candidates})
        token = canon(q["question"])
        hashes = [doc_hash(h) for h in sessions]
        gi = {ids[j] for j in gold}
        gh = {hashes[j] for j in gold}
        negatives = {d for j, d in enumerate(hashes) if j not in gold}
        checks.append({"query": {token}, "gold_ids": gi, "gold_text": gh, "other_text": negatives})
        links.append({("q", token)} | {("id", z) for z in gi} | {("text", z) for z in gh})
    grouping = b.components(links)
    parts = folds(grouping)
    for row, g, p in zip(metadata, grouping, parts, strict=True):
        row.update(group=g, fold=int(p))
    x = np.stack(features_x)
    edges = np.stack(features_e)
    masks = np.array(
        [[j in reference[row["index"]]["gold"] for j in row["candidates"]] for row in metadata]
    )
    prepared = {"x": x, "edges": edges, "gold": masks, "valid": np.ones_like(masks)}
    return prepared, metadata, audit(checks, parts)


def train(prepared, meta, initial=None):
    import torch

    from scripts import assoc_fit as old
    from scripts.chain_fit import fit, infer
    from src.effdl.chain import ChainSelector

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    weights = {}
    parts = np.array([r["fold"] for r in meta])
    for fold in range(5):
        mask = parts != fold
        norm = old.stats(prepared, mask)
        train_set = old.transform(prepared, mask, norm, "cpu")
        held_set = old.transform(prepared, ~mask, norm, "cpu")
        for model in NETS:
            nets = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                net = ChainSelector(model, prepared["x"].shape[-1], prepared["edges"].shape[-1])
                prefix = f"{fold}.{model}.{seed}."
                if initial is None:
                    fit(net, train_set, prepared["gold"][mask], None, seed, STEPS)
                else:
                    net.load_state_dict(
                        {
                            k.removeprefix(prefix): v
                            for k, v in initial.items()
                            if k.startswith(prefix)
                        }
                    )
                weights.update({prefix + k: v for k, v in net.state_dict().items()})
                nets.append(net.eval())
            for mode in ("full", "zero") if model == "graph_contrast" else ("full",):
                indices = infer(nets, held_set, STEPS, mode)
                for i, positions in zip(np.flatnonzero(~mask), indices, strict=True):
                    row = meta[i]
                    row[model if mode == "full" else "zero"] = [
                        row["candidates"][j] for j in positions
                    ]
        print("finished fold", fold, flush=True)
    return weights


def summarize(archive):
    labels = json.loads((b.HERE / "predictions.json").read_text())["s"]
    data = archive["predictions"]
    groups = [q["group"] for q in data]
    parts = folds(groups)
    b.require([q["fold"] for q in data] == parts.tolist(), "inconsistent split")
    b.require(len(archive["audit"]) == 5, "invalid audit")
    for a in archive["audit"]:
        b.require(a["held"] == np.sum(parts == a["fold"]) == len(data) - a["train"], "wrong counts")
    for q, r in zip(data, labels, strict=True):
        b.require(q["index"] == r["index"], "index drift")
        pool = q["candidates"]
        b.require(
            len(set(pool)) == len(pool) == TOP and pool[:10] == r["pred"]["US"], "shortlist drift"
        )
        b.require(min(pool) >= 0 and max(pool) < r["n"], "out of range")
        for model in (*NETS, "zero"):
            b.require(
                len(set(q[model])) == len(q[model]) == STEPS and set(q[model]) <= set(pool),
                "bad ranking",
            )
    result = {"clusters": len(set(groups)), "folds": archive["audit"]}
    for name, predicate in (
        ("all", lambda n: n > 0),
        ("single", lambda n: n == 1),
        ("multiple", lambda n: n > 1),
    ):
        rows = [(q, r) for q, r in zip(data, labels, strict=True) if predicate(len(r["gold"]))]
        ceiling = sum(
            len(r["gold"]) <= STEPS and set(r["gold"]) <= set(q["candidates"]) for q, r in rows
        )

        def recalls(m, rows=rows):
            scores = []
            for q, r in rows:
                picked = r["pred"][m][:STEPS] if m in ("US", "USE") else q[m]
                scores.append(len(set(picked) & set(r["gold"])) / len(r["gold"]))
            return np.array(scores)

        primary = recalls("graph_contrast") == 1
        scores = {}
        for m in ("US", "USE", *NETS, "zero"):
            hit = recalls(m)
            complete = hit == 1
            scores[m] = {
                "complete5": int(complete.sum()),
                "all5": round(float(complete.mean()), 7),
                "recall5": round(float(hit.mean()), 7),
                "gdn2_wins": int((primary & ~complete).sum()),
                "gdn2_losses": int((~primary & complete).sum()),
            }
        result[name] = {"n": len(rows), "max_complete5": ceiling, "methods": scores}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Recompute features and verify predictions")
    parser.add_argument("--download", action="store_true", help="Fetch S if needed")
    parser.add_argument("--retrain", action="store_true", help="Train instead of loading weights")
    parser.add_argument(
        "--save", action="store_true", help="Replace frozen artifacts after training"
    )
    args = parser.parse_args()
    if (args.download or args.retrain) and not args.data:
        parser.error("--data is required")
    if args.save and not args.retrain:
        parser.error("rerun all models with --retrain before saving")
    b.require(b.sha(b.HERE / "OOF_PROTOCOL.md") == PROTOCOL, "changed protocol")
    pred = b.HERE / "oof.json"
    weights = b.HERE / "oof.safetensors"
    summary = b.HERE / "oof_summary.json"
    if args.data:
        from safetensors.torch import load_file, save_file

        prepared, meta, audit_data = build(args.data, args.download)
        state = train(prepared, meta, None if args.retrain else load_file(weights))
        archive = {"predictions": meta, "audit": audit_data}
    else:
        archive = json.loads(pred.read_text())
    report = summarize(archive)
    if args.save:
        pred.write_text(json.dumps(archive, separators=(",", ":")) + "\n")
        save_file(state, weights)
        summary.write_text(json.dumps(report, indent=2) + "\n")
    else:
        b.require(archive == json.loads(pred.read_text()), "predictions changed")
        b.require(report == json.loads(summary.read_text()), "metrics changed")
    print("S, OOF All@5:", {k: x["complete5"] for k, x in report["all"]["methods"].items()})


if __name__ == "__main__":
    main()

"""Measure the conditional override and transfer. No tuning with evaluation labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.experiment.metrics import paired, per_question

from . import rescue_sber
from .gdn_eval import export
from .leader import promote
from .leader_eval import delta
from .leader_infer import RUN
from .rescue import all_choices, choose, rankings, write

PROTOCOL = Path("docs/gdn_rescue_protocol.md")


def shuffled(b, q, z, truth, steps=5000):
    """Shuffle whole ensembles among questions. Candidate rank order is preserved."""
    ref = choose(b, q)

    def gain(d):
        return int(np.sum(choose(b, q, d) == truth) - np.sum(ref == truth))

    rng = np.random.default_rng(2025)
    obs = gain(z)
    stats = np.asarray([gain(z[:, rng.permutation(len(q))]) for _ in range(steps)])
    return {
        "delta_hits": obs,
        "steps": steps,
        "at_least_as_many": float(np.mean(stats >= obs)),
        "mean": float(np.mean(stats)),
        "histogram": {str(v): int((stats == v).sum()) for v in np.unique(stats)},
    }


def measure(ranks, gold):
    return {
        k: {
            "correct": int((order[:, 0] == gold).sum()),
            "metrics": {name: float(v.mean()) for name, v in per_question(order, gold).items()},
            "changes_vs_control": int((order[:, 0] != ranks["control"][:, 0]).sum()),
            "same_ranking_as_gdn": bool(np.array_equal(order, ranks["gdn"])),
        }
        for k, order in ranks.items()
        if k != "qid"
    }


def external(extra, verify):
    data = write(extra, verify)
    variants = ["fresh"] if extra else ["fresh", "earlier", "cpu", "reverse", "balanced"]
    generated = {k: rankings(extra, k) for k in variants}
    with np.load(RUN.parent / "xquad.npz") as ref:
        np.testing.assert_array_equal(data["qid"], ref["qid"])
        gold = ref["gold"]
    with np.load(RUN / "gdn_reading_orders.npz") as old:
        prev = old["document_tail"]
    external = json.loads((RUN.parent / "xquad_document_ids.json").read_text())
    article = np.array([external[t].split("/")[0] for t in gold])
    qids = data["qid"]
    comparisons = {}
    for mode, (ranks, (rows, wide, b, q, z, tokens)) in generated.items():
        stats = measure(ranks, gold)
        comparisons[mode] = {
            "methods": stats,
            "calls": len(rows) * (1 + (mode == "balanced")),
            "effect": delta(ranks["gdn"], ranks["control"], gold, article, qids),
            "previous": delta(ranks["gdn"], prev, gold, article, qids),
            "control_vs_previous": delta(ranks["control"], prev, gold, article, qids),
        }
        if mode == "fresh":
            np.testing.assert_equal(ranks, data)
            report = comparisons[mode]
            report["tokens"] = int(tokens.sum())
            with np.load(
                RUN / ("leader_b_orders.npz" if extra else "leader_a_orders.npz")
            ) as baseline:
                np.testing.assert_array_equal(
                    ranks["control"], baseline["all" + str(len(rows)) + "_pool2"]
                )
            scope = "rescue" + str(len(rows))
            export(data, report, {k: scope + "_" + k for k in ("control", "gdn", "mha")}, verify)
            matches = wide[rows, :5] == gold[rows, None]
            truth = np.where(matches.any(1), matches.argmax(1), -1)
            report["shuffle"] = shuffled(b, q, z["gdn"], truth)
            if extra:
                with np.load(RUN / "rescue_orders.npz") as first:
                    report["extra_effect"] = {
                        k: delta(data[k], first[k], gold, article, qids) for k in ("control", "gdn")
                    }
            diff = (
                (data["gdn"][:, 0] != prev[:, 0])
                | (data["control"][:, 0] != prev[:, 0])
                | (prev[:, 0] != gold)
            )
            report["cases"] = []
            for idx in np.flatnonzero(diff):

                def position(row, idx=idx):
                    loc = np.flatnonzero(row == gold[idx])
                    return int(loc[0] + 1) if len(loc) else 11

                report["cases"].append(
                    {
                        "index": int(idx),
                        "qid": str(qids[idx]),
                        "gold": int(gold[idx]),
                        "old": position(prev[idx]),
                        "control": position(data["control"][idx]),
                        "gdn": position(data["gdn"][idx]),
                    }
                )
    return comparisons


def sber():
    idx, ids, b, z = rescue_sber.sample()
    with np.load(rescue_sber.FILE) as pred:
        np.testing.assert_array_equal(idx, pred["idx"])
        np.testing.assert_array_equal(ids, pred["ids"])
        q = pred["scores"]
        tokens = int(pred["tokens"].sum())
        if (
            not (pred["tokens"] > 0).all()
            or not pred["observed"][:, 0].all()
            or not pred["observed"][np.arange(len(q)), q.argmax(1)].all()
        ):
            raise ValueError("Incomplete first-token observations")
    choices = all_choices(b, q, z) | {"bge": np.zeros(len(q), dtype=int), "qwen": q.argmax(1)}
    ranks = {key: promote(ids, np.arange(len(q)), pick) for key, pick in choices.items()}
    with np.load(RUN.parent / "retrieval_top10.npz") as ref:
        gold = ref["gold"][idx]
    matches = ids == gold[:, None]
    truth = np.where(matches.any(1), matches.argmax(1), -1)
    methods = {}
    for name, r in ranks.items():
        m = per_question(r, gold)
        methods[name] = {
            "correct": int(m["hit1"].sum()),
            "ndcg5": float(m["ndcg10"].mean()),
            "changes": int((ranks["control"][:, 0] != r[:, 0]).sum()),
        }
    return {
        "n": len(idx),
        "in_five": int((truth >= 0).sum()),
        "tokens": tokens,
        "methods": methods,
        "effect": paired(
            per_question(ranks["gdn"], gold)["ndcg10"],
            per_question(ranks["control"], gold)["ndcg10"],
            gold,
        ),
        "gains": idx[(ranks["gdn"][:, 0] == gold) & (ranks["control"][:, 0] != gold)].tolist(),
        "losses": idx[(ranks["gdn"][:, 0] != gold) & (ranks["control"][:, 0] == gold)].tolist(),
    }


def run(stage, verify=False):
    path = RUN / ("rescue_" + stage + ".json")
    result = sber() if stage == "sber" else external(stage == "166", verify)
    result["protocol_sha256"] = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    if verify:
        np.testing.assert_equal(json.loads(path.read_text()), result)
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for mode, item in result.items():
        if isinstance(item, dict) and "methods" in item:
            print(mode, {k: d["correct"] for k, d in item["methods"].items()}, item.get("shuffle"))
    if stage == "sber":
        print(result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["93", "166", "sber"])
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))

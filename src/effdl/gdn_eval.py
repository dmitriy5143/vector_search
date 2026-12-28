"""Reproduce the fixed GDN policies from archived logits, then open the judgments."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .gdn_xquad import RULES, _forward, _tail, active, bge_tail, probabilities, rank

OUT = Path("results")
RUN = OUT / "effdl"
COSTS = RUN / "gdn_prompt_costs.json"
PREDICTIONS = RUN / "gdn_orders.npz"
REPORT = RUN / "gdn_xquad.json"


def frozen():
    from src.experiment import xquad_length

    (wide, scores, rows), _, _ = xquad_length.prepare()
    with np.load(OUT / "xquad_stage.npz") as pool:
        qids = pool["qids"]
    with np.load(xquad_length.CALLS) as saved, np.load(RUN / "xquad_route.npz") as heads:
        np.testing.assert_array_equal(rows, saved["rows"])
        np.testing.assert_array_equal(rows, heads["rows"])
        np.testing.assert_array_equal(qids, heads["qid"])
        np.testing.assert_array_equal(wide[rows, :5], heads["ids"])
        return (
            wide,
            scores,
            rows,
            qids,
            saved["raw"][:, 0],
            saved["keys"][::2],
            heads["document_linear_attn"],
            heads["document_gated_deltanet"],
            heads["document_full_attn"],
        )


def predictions():
    """Neither relevance labels nor individual evaluations are accessed here."""
    wide, scores, rows, qids, raw, keys, linear, gdn, mha = frozen()
    gap = scores[rows, 0] - scores[rows, 1]
    result = {"qid": qids, "rows": rows, "keys": keys}
    la = (linear.argmax(-1) != 0).any(0)

    def store(name, used, top=None):
        result[name + "_active"] = used
        if top is None:
            top = _forward(wide, used, raw[np.isin(rows, used)])
        result[name] = top

    def choose(values, budget):
        return rows[np.sort(np.argsort(values, kind="stable")[:budget])]

    store("bge", rows[:0], wide)
    store("forward", rows)
    store("linear", rows[la])
    np.testing.assert_equal(la.sum(), 61)
    budgets = set()
    for prefix, z in (("gdn", gdn), ("mha", mha)):
        for mode in RULES:
            base = None if mode in ("risk", "margin") else linear
            used = active(rows, base, z, mode, scores=scores)
            selected = raw[np.isin(rows, used)]
            top = rank(wide, scores, rows, base, z, selected, mode)
            store(f"{prefix}_{mode}", used, top)
            budgets.add(len(used))
            if mode == "challenge":
                selected = la.copy()
                extra = np.flatnonzero(~la)
                order = np.argsort(gap[extra], kind="stable")
                selected[extra[order[: len(used) - la.sum()]]] = True
                store(f"linear_gap_{len(used)}", rows[selected])
    for n in sorted(budgets):
        store(f"gap_{n}", choose(gap, n))
    b = probabilities(scores[rows, :5])
    store("bge_risk", choose(b[:, 0], 61))
    store("bge_tail", rows[la], _tail(wide, result["linear"], rows, b))
    np.testing.assert_array_equal(result["bge_tail"], bge_tail(wide, rows, linear, raw[la]))
    return result


def prompt_costs(keys):
    """Check all prompt-token counts available in the standalone archives."""
    table = {}
    for filename in (OUT / "xquad_listwise.npz", RUN / "linear_live.npz"):
        with np.load(filename) as saved:
            for key, value in zip(saved["keys"], saved["tokens"], strict=True):
                np.testing.assert_equal(table.setdefault(str(key), int(value)), int(value))
    extras = json.loads(COSTS.read_text())
    np.testing.assert_equal(set(extras), set(keys) - table.keys())
    for key, value in extras.items():
        local = Path(".cache/listwise") / f"{key}.json"
        if local.exists():
            np.testing.assert_equal(json.loads(local.read_text())["tokens"], value)
        table[key] = value
    return np.array([table[key] for key in keys], dtype=int)


def document_contrasts(costs):
    contrasts = {}
    for mode in RULES:
        name = "gdn_" + mode
        n = costs[name]["calls"]
        control = {
            "challenge": f"linear_gap_{n}",
            "confidence": "linear",
            "tail": "bge_tail",
            "risk": "bge_risk",
            "margin": f"gap_{n}",
        }[mode]
        contrasts[name] = ("linear", "forward", "bge", f"gap_{n}", control, "mha_" + mode)
    contrasts["bge_tail"] = ("linear", "forward", "bge", "gap_61", "gdn_tail")
    return contrasts


def summarize(data, contrasts=None):
    from src.experiment.metrics import paired, per_question

    with np.load(OUT / "xquad.npz") as reference:
        np.testing.assert_array_equal(reference["qid"], data["qid"])
        gold = reference["gold"]
    external = json.loads((OUT / "xquad_document_ids.json").read_text())
    article = np.array([external[j].split("/")[0] for j in gold])
    tokens = prompt_costs(data["keys"])
    costs = {}
    ndcg = {}
    rows = data["rows"]
    for key in data:
        if not key.endswith("_active"):
            continue
        name = key.removesuffix("_active")
        used, order = data[key], data[name]
        np.testing.assert_array_equal(used, rows[np.isin(rows, used)])
        untouched = np.ones(len(gold), dtype=bool)
        untouched[rows] = False
        np.testing.assert_array_equal(order[untouched], data["bge"][untouched])
        if order.shape != (len(gold), 10) or (np.diff(np.sort(order, 1)) == 0).any():
            raise ValueError(f"Bad ranking shape or duplicates in {name}")
        np.testing.assert_array_equal(order[:, 5:], data["bge"][:, 5:])
        np.testing.assert_array_equal(
            np.sort(order[:, :5], axis=1), np.sort(data["bge"][:, :5], axis=1)
        )
        m = per_question(order, gold)
        ndcg[name] = m["ndcg10"]
        costs[name] = {
            "calls": len(used),
            "input_tokens": int(tokens[np.isin(rows, used)].sum()),
            "correct": int(m["hit1"].sum()),
            "metrics": {k: float(v.mean()) for k, v in m.items()},
        }
    comparisons = {}
    if contrasts is None:
        contrasts = document_contrasts(costs)
    for name, opponents in contrasts.items():
        results = {}
        for other in dict.fromkeys(opponents):
            diff = ndcg[name] != ndcg[other]
            top, ref = data[name], data[other]
            results[other] = {
                "changed_lists": int(np.any(top != ref, axis=1).sum()),
                "changed_first": int((top[:, 0] != ref[:, 0]).sum()),
                "gain_first": int(((top[:, 0] == gold) & (ref[:, 0] != gold)).sum()),
                "loss_first": int(((top[:, 0] != gold) & (ref[:, 0] == gold)).sum()),
                "changed_gold_rank": data["qid"][diff].tolist(),
                "paragraph": paired(ndcg[name], ndcg[other], gold),
                "article": paired(ndcg[name], ndcg[other], article),
            }
        comparisons[name] = results
    return {
        "questions": len(gold),
        "paragraphs": len(set(gold)),
        "articles": len(set(article)),
        "methods": costs,
        "comparisons": comparisons,
    }


def export(data, report, methods, verify):
    """Cross-check TREC ranks using external document IDs after prediction."""
    from scripts.xquad_infer import trec
    from scripts.xquad_trec import verify_scores

    doc_ids = json.loads((OUT / "xquad_document_ids.json").read_text())
    with np.load(OUT / "xquad.npz") as reference:
        refs = {q: (doc_ids[i], 1) for q, i in zip(data["qid"], reference["gold"], strict=True)}
    for name, tag in methods.items():
        payload = trec(data["qid"], doc_ids, data[name], tag)
        path = RUN / f"{tag}.trec.gz"
        if verify:
            if gzip.decompress(path.read_bytes()) != payload:
                raise ValueError(f"TREC export differs for {tag}")
        else:
            path.write_bytes(gzip.compress(payload, mtime=0))
        verify_scores(payload, refs, report["methods"][name]["metrics"])


def run(verify=False):
    data = predictions()
    if verify:
        with np.load(PREDICTIONS) as old:
            np.testing.assert_equal(set(old.files), set(data))
            for key in old.files:
                np.testing.assert_array_equal(old[key], data[key])
    else:
        np.savez_compressed(PREDICTIONS, **data)
    report = summarize(data)
    export(data, report, {"gdn_tail": "gdn_tail", "bge_tail": "gdn_bge_tail"}, verify)
    if verify:
        np.testing.assert_equal(json.loads(REPORT.read_text()), report)
    else:
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, x in report["methods"].items():
        print(name, x["calls"], x["input_tokens"], x["correct"], f"{x['metrics']['ndcg10']:.12f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)

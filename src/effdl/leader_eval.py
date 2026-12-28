"""Replay leader decisions at fixed budgets, then score against external labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.experiment.metrics import paired, per_question

from .gdn_eval import export
from .gdn_risk import active
from .leader import ARCH, CONTROLS, decisions, packed, promote
from .leader_infer import FILE, RUN, low

PROTOCOL = Path("docs/gdn_leader_protocol.md")


def inputs(extra=False):
    with (
        np.load(RUN / "prefix_1190.npz") as p,
        np.load(RUN / "baseline_1190.npz") as a,
        np.load(RUN / "xquad_route.npz") as models,
    ):
        wide, s, qids = p["top"], p["scores"], p["qids"]
        rows = p["rows"]
        np.testing.assert_array_equal(rows, np.flatnonzero(s[:, 0] - s[:, 1] < 3))
        np.testing.assert_array_equal(rows, a["active"])
        np.testing.assert_array_equal(rows, models["rows"])
        np.testing.assert_array_equal(wide[rows, :5], models["ids"])
        np.testing.assert_array_equal(qids, models["qid"])
        z = {k: models["document_" + name] for k, name in ARCH.items()}
        q, tokens = a["raw"], a["tokens"]
    plans = {
        "all93": rows,
        "linear61": rows[(z["la"].argmax(2) != 0).any(0)],
        "risk61": active(rows, s, None, "bge_only"),
    }
    if extra:
        with np.load(FILE) as new:
            ext = low(s)
            np.testing.assert_array_equal(ext, new["rows"])
            np.testing.assert_array_equal(wide[ext, :5], new["ids"])
            assert new["observed"].shape == (len(ext), 5) and new["observed"][:, 0].all()
            assert new["observed"][np.arange(len(ext)), new["scores"].argmax(1)].all()
            rows = np.concatenate([rows, ext])
            order = rows.argsort()
            rows = rows[order]
            q = np.vstack((q, new["scores"]))[order]
            tokens = np.r_[tokens, new["tokens"]][order]
            z = {
                k: np.concatenate([z[k], new["document_" + name]], 1)[:, order]
                for k, name in ARCH.items()
            }
            plans = {"all166": rows}
    if not (tokens > 0).all() or len(rows) != len(np.unique(rows)):
        raise ValueError("Broken call alignment")
    for seed, values in enumerate(z["gdn"], 42):
        z[f"seed{seed}"] = values[None]
    return wide, s, qids, rows, q, z, tokens, plans


def compute(extra=False):
    wide, s, qids, rows, q, z, tokens, plans = inputs(extra)
    ranks = {"qid": qids, "rows": rows}
    for scope, used in plans.items():
        sub = np.searchsorted(rows, used)
        np.testing.assert_array_equal(rows[sub], used)
        picks = packed(s[used, :5], q[sub], {k: v[:, sub] for k, v in z.items()})
        ranks[scope + "_rows"] = used
        ranks[scope + "_tokens"] = tokens[sub]
        for rule, choice in picks.items():
            ranks[scope + "_" + rule] = promote(wide, used, choice)
    return ranks


def paired_test(delta, groups):
    """Two-sided sign-flip on article totals, exact for up to 17 nonzero articles."""
    _, group = np.unique(groups, return_inverse=True)
    total = np.bincount(group, weights=delta)
    v = total[abs(total) > 1e-14]
    if not len(v):
        return 1.0
    observed = abs(v.sum()) - 1e-12
    if len(v) <= 17:
        sums = np.array([0.0])
        for x in v:
            sums = np.concatenate([sums + x, sums - x])
        return float(np.mean(np.abs(sums) >= observed))
    signs = np.random.default_rng(2025).choice([-1.0, 1.0], size=(20000, len(v)))
    return float((1 + np.sum(abs(signs @ v) >= observed)) / 20001)


def holm(p):
    previous = 0.0
    out = {}
    for i, k in enumerate(sorted(p, key=p.get)):
        previous = max(previous, min(1.0, (len(p) - i) * p[k]))
        out[k] = previous
    return out


def delta(order, control, gold, article, qids):
    a = per_question(order, gold)["ndcg10"]
    b = per_question(control, gold)["ndcg10"]
    pos = (order[:, 0] == gold).astype(int) - (control[:, 0] == gold)
    return {
        "changes": int(np.count_nonzero(order[:, 0] != control[:, 0])),
        "gains": qids[pos > 0].tolist(),
        "losses": qids[pos < 0].tolist(),
        "paragraph": paired(a, b, gold),
        "article": paired(a, b, article),
        "p": paired_test(a - b, article),
    }


def permute(b, q, z, truth, observed, n=2000):
    """Keep ranking shape. Shuffle complete triples across queries, stripping label association."""
    rng = np.random.default_rng(2025)
    counts = {k: [] for k in CONTROLS}
    for _ in range(n):
        picks = decisions(b, q, z[:, rng.permutation(len(q))])
        for k, pos in picks.items():
            counts[k].append(int(np.sum(truth == pos)))
    return {
        k: {
            "wins_observed": observed[k],
            "mean": float(np.mean(v)),
            "at_least_as_many": float(np.mean(np.asarray(v) >= observed[k])),
            "n": n,
        }
        for k, v in counts.items()
    }


def score(data, extra=False):
    wide, s, qids, rows, q, z, _tokens, plans = inputs(extra)
    with np.load(RUN.parent / "xquad.npz") as ref:
        np.testing.assert_array_equal(qids, ref["qid"])
        gold = ref["gold"]
    external = json.loads((RUN.parent / "xquad_document_ids.json").read_text())
    article = np.array([external[t].split("/")[0] for t in gold])
    with np.load(RUN / "gdn_reading_orders.npz") as earlier:
        previous = earlier["document_tail"]
    methods = {}
    audit = {}
    for scope, used in plans.items():
        for key, order in data.items():
            if not key.startswith(scope + "_") or order.ndim != 2:
                continue
            np.testing.assert_array_equal(np.sort(order[:, :5]), np.sort(wide[:, :5]))
            np.testing.assert_array_equal(order[:, 5:], wide[:, 5:])
            mask = ~np.isin(np.arange(len(order)), used)
            np.testing.assert_array_equal(order[mask], wide[mask])
            v = per_question(order, gold)
            methods[key] = {
                "calls": len(used),
                "tokens": int(data[scope + "_tokens"].sum()),
                "correct": int(v["hit1"].sum()),
                "metrics": {m: float(values.mean()) for m, values in v.items()},
            }
        obs = {}
        for rule, base in CONTROLS.items():
            full = scope + "_gdn_" + rule
            ref = scope + "_" + base
            pred = data[full]
            item = {
                "control": ref,
                "effect": delta(pred, data[ref], gold, article, qids),
                "previous": delta(pred, previous, gold, article, qids),
            }
            if extra:
                with np.load(RUN / "leader_a_orders.npz") as earlier:
                    item["extension"] = delta(
                        pred, earlier["all93_gdn_" + rule], gold, article, qids
                    )
            obs[rule] = int(np.sum(pred[used, 0] == gold[used]))
            audit[full] = item
        sub = np.searchsorted(rows, used)
        eq = wide[used, :5] == gold[used, None]
        truth = np.where(eq.any(1), eq.argmax(1), -1)
        perm = permute(s[used, :5], q[sub], z["gdn"][:, sub], truth, obs)
        for k, v in perm.items():
            audit[scope + "_gdn_" + k]["shuffle"] = v
    return {
        "methods": methods,
        "comparisons": audit,
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
    }


def paths(extra):
    prefix = "leader_b" if extra else "leader_a"
    return RUN / (prefix + "_orders.npz"), RUN / (prefix + ".json")


def run(extra, verify):
    orders, dest = paths(extra)
    data = compute(extra)
    if verify:
        with np.load(orders) as prev:
            np.testing.assert_equal(dict(prev), data)
    else:
        np.savez_compressed(orders, **data)
    report = score(data, extra)
    comp = report["comparisons"]
    p = {k: v["effect"]["p"] for k, v in comp.items()}
    if extra:
        earlier = json.loads(paths(False)[1].read_text())
        p.update({k: v["effect"]["p"] for k, v in earlier["comparisons"].items()})
        report["holm_all"] = holm(p)
    scope = "all166" if extra else "all93"
    tags = {
        scope + "_" + name: scope + "_" + name
        for name in [*set(CONTROLS.values()), *["gdn_" + k for k in CONTROLS]]
    }
    export(data, report, tags, verify)
    if verify:
        np.testing.assert_equal(json.loads(dest.read_text()), report)
    else:
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for k, item in comp.items():
        d = item["effect"]
        print(
            k,
            report["methods"][k]["correct"],
            round(report["methods"][k]["metrics"]["ndcg10"], 7),
            "vs",
            report["methods"][item["control"]]["correct"],
            len(d["gains"]),
            len(d["losses"]),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra", action="store_true")
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))

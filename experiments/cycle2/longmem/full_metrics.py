"""Offline evaluation on paired full-M ranks, including ambiguous-text bounds."""

import json
from statistics import mean, median

from experiments.cycle2.longmem import benchmark as b
from experiments.cycle2.longmem import oof

GRAPH = (*oof.NETS, "zero")
PRIMARY = "graph_contrast"
METHODS = (*b.METHODS, *GRAPH)
BOUNDS = ("s", "m_lower", "m_upper")


def bounds(row, picked):
    """Minimum and maximum hits across permutations within identical texts."""
    gold = set(row["gold"])
    selected = set(picked)
    low = high = len(gold & selected)
    for indices in row["duplicates"]:
        group = set(indices)
        g = len(group & gold)
        r = len(group & selected)
        counted = len(group & gold & selected)
        low += max(0, r + g - len(group)) - counted
        high += min(r, g) - counted
    return low, high


def required(row, upper=False):
    """How many slots guarantee (or could suffice for) complete evidence?"""
    gold = set(row["gold"])
    if upper:
        return len(gold)
    necessary = gold.copy()
    for group in row["duplicates"]:
        if gold.intersection(group):
            necessary.update(group)
    return len(necessary)


def outcome(row, upper=False):
    n = len(row["gold"])
    budget = required(row, upper) > oof.STEPS
    all20 = bounds(row, row["candidates"])[upper] == n
    recall = {}
    for method in METHODS:
        top = row[method] if method in GRAPH else row["pred"][method][: oof.STEPS]
        recall[method] = bounds(row, top)[upper] / n
        if method in (*GRAPH, "US"):
            b.require(recall[method] != 1 or (not budget and all20), "invalid ceiling")
    return {
        "budget": budget,
        "all20": all20,
        "missing20": not budget and not all20,
        "possible": not budget and all20,
        "recall": recall,
    }


def check_pairs(data):
    lexical = json.loads((b.HERE / "predictions.json").read_text())
    old = json.loads((b.HERE / "oof.json").read_text())
    frozen = {r["index"]: r for r in lexical["m"]}
    s = {
        row["index"]: {**row, **net, "duplicates": []}
        for row, net in zip(lexical["s"], old["predictions"], strict=True)
        if row["index"] == net["index"]
    }
    b.require(len(s) == 470, "incomplete S reference")
    fresh = set(json.loads((b.HERE / "diagnostics.json").read_text())["fresh_indices"])
    rows = data["pairs"]
    covered_m = (
        [r["index"] for r in rows] + data["abstentions"] + [i for i, _ in data["excluded_m"]]
    )
    covered_s = [r["pair"] for r in rows] + data["excluded_s"]
    b.require(sorted(covered_m) == list(range(500)), "M IDs missing or repeated")
    b.require(sorted(covered_s) == sorted(s), "S IDs missing or repeated")
    b.require(set(frozen) <= {r["index"] for r in rows}, "unmatched pilot ID")
    for row in rows:
        prior = s[row["pair"]]
        b.require(row["fold"] == prior["fold"], "wrong S fold")
        b.require(len(prior["gold"]) == len(row["gold"]), "gold count changed")
        b.require(
            (row["pair"] in fresh) == (row["support_in_train_distractors"] == 0),
            "S training exposure changed",
        )
        b.require(
            0 <= row["support_in_train_candidates"] <= row["support_in_train_distractors"],
            "inconsistent training exposure",
        )
        b.require(
            0 <= row["s_sessions_absent_in_m"] <= prior["n"] - len(row["gold"]),
            "invalid corpus overlap",
        )
        b.require(set(row["pred"]) == set(b.METHODS), "missing lexical system")
        b.require(row["candidates"][:10] == row["pred"]["US"], "inconsistent US order")
        copies = [i for group in row["duplicates"] for i in group]
        b.require(all(len(group) > 1 for group in row["duplicates"]), "invalid duplicate")
        for hits, count in (
            (row["gold"], len(prior["gold"])),
            (copies, len(copies)),
            (row["candidates"], oof.TOP),
            *((row[m], oof.STEPS) for m in GRAPH),
            *((row["pred"][m], 10) for m in b.METHODS),
        ):
            b.require(len(set(hits)) == len(hits) == count, "invalid ranking or groups")
            b.require(all(0 <= j < row["n"] for j in hits), "bad session index")
        for m in GRAPH:
            b.require(set(row[m]) <= set(row["candidates"]), "outside shortlist")
        if row["index"] in frozen:
            pilot = frozen[row["index"]]
            b.require(
                all(row[k] == pilot[k] for k in ("pair", "n", "gold", "pred")),
                "pilot not reproduced",
            )
            b.require(required(row) == len(pilot.get("copies", row["gold"])), "pilot ties changed")
    return [(s[r["pair"]], r) for r in rows]


def change(before, after):
    return {
        "wins": sum(a != 1 and c == 1 for a, c in zip(before, after, strict=True)),
        "losses": sum(a == 1 and c != 1 for a, c in zip(before, after, strict=True)),
    }


def aggregate(pairs, table):
    """Counts for the same pairs. Every failure belongs to exactly one stage."""
    n = len(pairs)
    if not n:
        return {"n": 0}
    out = {"n": n, "sessions": {}, "ceiling": {}, "methods": {}}
    for side, records in zip(("s", "m"), zip(*pairs, strict=True), strict=True):
        lengths = [r["n"] for r in records]
        out["sessions"][side] = [min(lengths), median(lengths), max(lengths)]
    rows = [table[m["index"]] for _, m in pairs]
    for key in BOUNDS:
        counts = {
            field: sum(q[key][field] for q in rows)
            for field in ("all20", "budget", "missing20", "possible")
        }
        b.require(counts["budget"] + counts["missing20"] + counts["possible"] == n, "bad stages")
        out["ceiling"][key] = counts
    out["ceiling"]["s_to_m"] = change(
        [q["s"]["possible"] for q in rows], [q["m_lower"]["possible"] for q in rows]
    )
    for m in METHODS:
        values = {k: [q[k]["recall"][m] for q in rows] for k in BOUNDS}
        result = {}
        for k, v in values.items():
            complete = v.count(1.0)
            result[k] = {
                "complete5": complete,
                "all5": round(complete / n, 7),
                "recall5": round(mean(v), 7),
            }
            if m in (*GRAPH, "US"):
                result[k]["rerank_errors"] = out["ceiling"][k]["possible"] - complete
        result["s_to_m"] = change(values["s"], values["m_lower"])
        result["gdn2_vs_method_m"] = change(
            values["m_lower"], [q["m_lower"]["recall"][PRIMARY] for q in rows]
        )
        if m in (*GRAPH, "US"):
            lost = [q["m_lower"] for q in rows if q["s"]["recall"][m] == 1]
            result["s_to_m"]["budget"] = sum(q["budget"] for q in lost)
            result["s_to_m"]["missing20"] = sum(q["missing20"] for q in lost)
            result["s_to_m"]["rerank"] = sum(q["possible"] and q["recall"][m] < 1 for q in lost)
            d = result["s_to_m"]
            b.require(d["losses"] == d["budget"] + d["missing20"] + d["rerank"], "bad losses")
        out["methods"][m] = result
    return out


def audit(data):
    rows = data["pairs"]
    out = {
        "abstentions": len(data["abstentions"]),
        "excluded_m": data["excluded_m"],
        "excluded_s": data["excluded_s"],
        "folds": [sum(r["fold"] == k for r in rows) for k in range(5)],
        "m_changed_type": sum(r["type_changed"] for r in rows),
        "repeated_ids": sum(r["repeated_ids"] for r in rows),
        "conflicting_ids": sum(r["conflicting_ids"] for r in rows),
        "with_repeated_ids": sum(r["repeated_ids"] > 0 for r in rows),
        "duplicate_sessions": sum(len(g) - 1 for r in rows for g in r["duplicates"]),
        "with_duplicates": sum(bool(r["duplicates"]) for r in rows),
        "ambiguous": [r["index"] for r in rows if required(r) > len(r["gold"])],
        "nested": sum(r["s_sessions_absent_in_m"] == 0 for r in rows),
        "median_absent": median(r["s_sessions_absent_in_m"] for r in rows),
        "changed_ordered_m": sum(r[PRIMARY] != r["zero"] for r in rows),
        "changed_set_m": sum(set(r[PRIMARY]) != set(r["zero"]) for r in rows),
        "changed_first_m": sum(r[PRIMARY][0] != r["zero"][0] for r in rows),
    }
    for key in (
        "support_in_train_distractors",
        "support_in_train_candidates",
        "distractors_in_train_support",
        "distractors_in_train_distractors",
    ):
        out[key] = sum(r[key] > 0 for r in rows)
    return out


def summarize(data):
    pairs = check_pairs(data)
    scores = {
        m["index"]: {"s": outcome(s), "m_lower": outcome(m), "m_upper": outcome(m, True)}
        for s, m in pairs
    }
    out = {"audit": audit(data), "all": aggregate(pairs, scores)}
    recalls = [q["m_lower"]["recall"] for q in scores.values()]
    out["audit"]["changed_recall_m"] = sum(r[PRIMARY] != r["zero"] for r in recalls)
    out["audit"]["changed_complete_m"] = sum((r[PRIMARY] == 1) != (r["zero"] == 1) for r in recalls)
    groups = {
        "single": lambda s, r: len(r["gold"]) == 1,
        "multiple": lambda s, r: len(r["gold"]) > 1,
        "below_9_5": lambda s, r: r["n"] / s["n"] < 9.5,
        "9_5_to_10_5": lambda s, r: 9.5 <= r["n"] / s["n"] <= 10.5,
        "above_10_5": lambda s, r: r["n"] / s["n"] > 10.5,
        "after_pilot": lambda s, r: r["index"] >= 34,
        "ambiguous": lambda s, r: required(r) > len(r["gold"]),
        "unambiguous": lambda s, r: required(r) == len(r["gold"]),
        "fresh": lambda s, r: not r["support_in_train_distractors"],
        "fresh_unambiguous": lambda s, r: (
            not r["support_in_train_distractors"] and required(r) == len(r["gold"])
        ),
    }
    for name, check in groups.items():
        subset = [(s, r) for s, r in pairs if check(s, r)]
        out[name] = aggregate(subset, scores)
    return out

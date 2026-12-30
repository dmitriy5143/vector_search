"""Post-hoc sensitivity checks for shared texts and zero-memory ranking changes."""

import argparse
import json
from pathlib import Path

from experiments.cycle2.longmem import benchmark as b
from experiments.cycle2.longmem import oof


def fresh_mask(root, archive):
    by_index = {q["index"]: q for q in archive}
    docs = {}
    for i, r in enumerate(b.rows(b.source(root, "s", False))):
        if i in by_index:
            docs[i] = [oof.doc_hash(s) for s in b.texts(r)]
    mask = []
    for hold in range(5):
        history = {t for i, x in docs.items() if by_index[i]["fold"] != hold for t in x}
        for q in archive:
            i = q["index"]
            if q["fold"] == hold and not any(docs[i][j] in history for j in q["gold"]):
                mask.append(i)
    return sorted(mask)


def diagnostics(labels, outputs, mask):
    fresh = set(mask)
    b.require(len(fresh) == len(mask) and fresh <= {q["index"] for q in labels}, "bad mask")
    out = {"fresh_indices": mask}
    pairs = list(zip(labels, outputs, strict=True))
    for label, flag in (("all", None), ("fresh", True), ("seen", False)):
        subset = [(a, b0) for a, b0 in pairs if flag is None or (a["index"] in fresh) == flag]
        scores = {}
        for name in ("US", "USE", *oof.NETS, "zero"):
            success = 0
            for q, row in subset:
                chosen = row[name] if name in row else q["pred"][name][:5]
                success += int(set(q["gold"]) <= set(chosen))
            scores[name] = success
        rows = [(set(a["gold"]), r["graph_contrast"], r["zero"]) for a, r in subset]
        out[label] = {
            "n": len(rows),
            "complete5": scores,
            "changed_ordered": sum(x != y for _, x, y in rows),
            "changed_set": sum(set(x) != set(y) for _, x, y in rows),
            "changed_first": sum(x[0] != y[0] for _, x, y in rows),
            "changed_recall": sum(
                len(g.intersection(x)) != len(g.intersection(y)) for g, x, y in rows
            ),
            "changed_complete": sum((g <= set(x)) != (g <= set(y)) for g, x, y in rows),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to S to recompute overlap flag")
    parser.add_argument(
        "--save", action="store_true", help="Replace diagnostics after overlap check"
    )
    args = parser.parse_args()
    if args.save and not args.data:
        parser.error("--save requires --data")
    dest = b.HERE / "diagnostics.json"
    labels = json.loads((b.HERE / "predictions.json").read_text())["s"]
    outputs = json.loads((b.HERE / "oof.json").read_text())["predictions"]
    for row, q in zip(outputs, labels, strict=True):
        b.require(row["index"] == q["index"], "unaligned")
    mask = (
        fresh_mask(
            args.data, [{**x, "gold": q["gold"]} for x, q in zip(outputs, labels, strict=True)]
        )
        if args.data
        else json.loads(dest.read_text())["fresh_indices"]
    )
    report = diagnostics(labels, outputs, mask)
    if args.save:
        dest.write_text(json.dumps(report, indent=2) + "\n")
    else:
        b.require(report == json.loads(dest.read_text()), "failed overlap or recall audit")
    print(report["fresh"], report["all"])


if __name__ == "__main__":
    main()

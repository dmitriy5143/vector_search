"""Generate the private, offline XQuAD error review from frozen rankings and local texts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_suffix(".html")
DEFAULT = ROOT.parent / "15 ошибок XQuAD.html"
SOURCE_HASH = "208d5b1aa154c52b1b5c5eda16281e455e8fd198cdb9af3f469f0d6037d973bf"
CORPUS_HASH = "dfad07fa234ade2cf53ed315756ba561250dc752e87178a88005e4edb7482cc5"
MODELS = {"gdn": "gated_deltanet", "mha": "full_attn", "linear": "linear_attn"}
NEW = ("control", *MODELS)


def read_pinned(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected XQuAD input: {path.name}")
    return raw.decode("utf8")


def sources(root):
    """Read pinned local files only. Both the text and the external IDs must agree."""
    source = json.loads(read_pinned(root / ".cache/xquad.ru.json", SOURCE_HASH))
    corpus = read_pinned(root / ".cache/rus-xquad/corpus.jsonl", CORPUS_HASH)
    lookup = {v["_id"]: v["text"] for v in map(json.loads, corpus.splitlines())}
    ids = json.loads((root / "results/xquad_document_ids.json").read_text())
    docs = [{"name": i, "text": lookup[i]} for i in ids]
    paragraphs = [p for a in source["data"] for p in a["paragraphs"]]
    if [d["text"] for d in docs] != sorted({p["context"] for p in paragraphs}):
        raise ValueError("Text or document order mismatch")
    index = {d["text"]: j for j, d in enumerate(docs)}
    questions = []
    for p in paragraphs:
        for q in p["qas"]:
            answers = list(dict.fromkeys(a["text"] for a in q["answers"] if a["text"]))
            if not answers:
                raise ValueError("Missing answer")
            questions.append((q["id"], q["question"], answers, index[p["context"]]))
    return docs, questions


def matches(text, answers):
    """Literal, case-sensitive hits, merged and expressed in browser UTF-16 offsets."""
    found = []
    for value in answers:
        if not value:
            continue
        i = text.find(value)
        while i >= 0:
            found.append((i, i + len(value)))
            i = text.find(value, i + 1)
    merged = []
    for a, b in sorted(found):
        if merged and a < merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return [[len(text[:i].encode("utf-16-le")) // 2 for i in pair] for pair in merged]


def relative(wide, order):
    """Encode the predicted document sequence as 0-based positions in the BGE top ten."""
    if wide.shape != order.shape or wide.shape[1] != 10:
        raise ValueError("Expected top ten of the same size")
    equal = order[:, :, None] == wide[:, None, :]
    if not ((equal.sum(1) == 1).all() and (equal.sum(2) == 1).all()):
        raise ValueError("Ranking does not permute the same ten candidates")
    return equal.argmax(2)


def stats(order, gold):
    present = order == gold[:, None]
    if not (present.sum(1) == 1).all():
        raise ValueError("This review expects one gold document in each top ten")
    ranks = present.argmax(1) + 1
    return {"correct": int((ranks == 1).sum()), "ndcg": float(np.mean(1 / np.log2(1 + ranks)))}


def softmax(z):
    x = np.exp(z.astype(np.float64) - z.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def decisions(bge, qwen, heads):
    """Reconstruct the control and the unanimous overrides independently of relevance."""
    pool = softmax(bge) + softmax(qwen)
    summed = pool.argmax(1)
    proposed = qwen.argmax(1)
    selected = {"control": summed}
    votes = {}
    for key, z in heads.items():
        if z.shape != (3, len(bge), 5) or not np.isfinite(z).all():
            raise ValueError("Expected three classifiers per question")
        votes[key] = (z[:, np.arange(len(bge)), proposed] > z[:, :, 0]).sum(0)
        override = (summed == 0) & (proposed != 0) & (votes[key] == 3)
        selected[key] = np.where(override, proposed, summed)
    return pool, selected, votes


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def collect(root=ROOT):
    out = root / "results"
    run = out / "effdl"
    docs, source = sources(root)
    if (len(docs), len(source), len({q[0] for q in source})) != (240, 1190, 1190):
        raise ValueError("Unexpected split")
    qids, _, _, gold = zip(*source, strict=True)
    gold = np.array(gold)
    with np.load(out / "xquad.npz") as ref:
        np.testing.assert_array_equal(qids, ref["qid"])
        np.testing.assert_array_equal(gold, ref["gold"])

    prefix = load(run / "prefix_1190.npz")
    old = load(run / "gdn_reading_orders.npz")
    old_heads = load(run / "gdn_reading.npz")
    old_llm = load(out / "xquad_length_llm.npz")
    fresh = load(run / "baseline_1190.npz")
    z = load(run / "xquad_route.npz")
    rescue = load(run / "rescue_orders.npz")
    wide, scores, rows = prefix["top"], prefix["scores"], prefix["rows"]
    if wide.shape != (1190, 10) or (wide < 0).any() or (wide >= len(docs)).any():
        raise ValueError("Invalid BGE pool")
    np.testing.assert_array_equal(rows, np.flatnonzero(scores[:, 0] - scores[:, 1] < 3))
    np.testing.assert_array_equal(prefix["qids"], qids)
    np.testing.assert_array_equal(old["bge"], wide)
    for data in (old, old_heads, z, rescue):
        np.testing.assert_array_equal(qids, data["qid"])
    for data in (old, old_heads, z, old_llm):
        np.testing.assert_array_equal(rows, data["rows"])
    for data in (old_heads, z):
        np.testing.assert_array_equal(wide[rows, :5], data["ids"])
    np.testing.assert_array_equal(rows, fresh["active"])
    active = old["document_tail_active"]
    heads = {key: z[f"document_{arch}"] for key, arch in MODELS.items()}
    np.testing.assert_array_equal(active, rows[(heads["linear"].argmax(2) != 0).any(0)])
    if len(rows) != 93 or len(active) != 61:
        raise ValueError("Unexpected Qwen budget")
    methods = {"base": old["document_tail"], **{k: rescue[k] for k in NEW}}
    indices = {k: relative(wide, m) for k, m in methods.items()}
    total = {k: stats(m, gold) for k, m in methods.items()}
    if total["base"]["correct"] != 1175:
        raise ValueError("Expected 15 errors in document_tail")
    outside = ~np.isin(np.arange(len(source)), rows)
    for m in methods.values():
        np.testing.assert_array_equal(m[outside], wide[outside])
        np.testing.assert_array_equal(m[:, 5:], wide[:, 5:])

    b, raw = scores[rows, :5], fresh["raw"]
    pool, expected, votes = decisions(b, raw, heads)
    for key, pred in expected.items():
        np.testing.assert_array_equal(indices[key][rows, 0], pred)
        # All nonwinning documents retain the relative BGE order.
        if (np.diff(indices[key][:, 1:], axis=1) < 0).any():
            raise ValueError(f"Inconsistent secondary order for {key}")
    used = np.isin(rows, active)
    earlier = old_llm["raw"][:, 0]
    old_first = np.where(used, earlier.argmax(1), 0)
    old_mean = old_heads["document"].mean(0, dtype=np.float64)
    secondary = b + old_mean
    secondary[np.arange(len(rows)), old_first] = np.inf
    np.testing.assert_array_equal(
        indices["base"][rows, :5], np.argsort(-secondary, axis=1, kind="stable")
    )
    signals = {
        int(i): {
            "oldQ": earlier[j].tolist() if used[j] else None,
            "oldG": old_mean[j].tolist(),
            "q": raw[j].tolist(),
            "pool": pool[j].tolist(),
            "votes": {k: int(v[j]) for k, v in votes.items()},
            "heads": {k: values[:, j].T.tolist() for k, values in heads.items()},
        }
        for j, i in enumerate(rows)
    }
    questions = []
    for i, (qid, question, answers, target) in enumerate(source):
        questions.append(
            {
                "qid": qid,
                "question": question,
                "answers": answers,
                "gold": int(np.where(wide[i] == target)[0][0]),
                "docs": wide[i].tolist(),
                "marks": [matches(docs[d]["text"], answers) for d in wide[i]],
                "bge": scores[i].tolist(),
                "order": {k: order[i].tolist() for k, order in indices.items()},
                "signal": signals.get(i),
            }
        )
    return {"docs": docs, "questions": questions, "total": total}


def render(data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    safe = raw.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return TEMPLATE.read_text(encoding="utf-8").replace("__REVIEW_DATA__", safe)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args(argv)
    path = args.output.resolve()
    if path.is_relative_to(ROOT) or path.suffix.lower() != ".html":
        parser.error("Choose an HTML file outside the repository. It includes local source texts.")
    data = collect()
    path.write_text(render(data), encoding="utf-8")
    print(path, data["total"])


if __name__ == "__main__":
    main()

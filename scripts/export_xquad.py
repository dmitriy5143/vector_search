"""Export an offline, locally stored explorer of completed XQuAD passage rankings."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.experiment import xquad
from src.experiment import xquad_listwise as vote
from src.experiment.xquad_uncertainty import ranking

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("xquad_review.html")
VIEWS = ("wide", "forward", "reverse", "balanced", "primary")


def check_top(name, top, n, size):
    a = np.asarray(top)
    if (
        a.shape != (n, 10)
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a >= size).any()
        or (np.diff(np.sort(a, axis=1), axis=1) == 0).any()
    ):
        raise ValueError(f"{name}: expected ten distinct paragraph IDs per question")
    return a


def reference(doc, example):
    """Preserve exactly the first gold answer. Highlight only verbatim matches."""
    answers = example.get("answers", {})
    text = next(iter(answers.get("text", [])), "")
    offset = int(next(iter(answers.get("answer_start", [])), -1))
    if not text:
        return "", -1
    if offset < 0 or not doc.startswith(text, offset):
        offset = doc.find(text)
    return text, offset


def package(corpus, base, run, stage, lite=None):
    docs, examples, gold = corpus
    n = len(examples)
    qids = [str(x["id"]) for x in examples]
    if not n or len(set(qids)) != n or len(set(docs)) != len(docs):
        raise ValueError("Empty corpus or repeated IDs or passages")
    if (
        not np.array_equal(base["qid"], qids)
        or not np.array_equal(base["gold"], gold)
        or np.shape(gold) != (n,)
        or np.asarray(gold).dtype.kind not in "iu"
        or not np.all((0 <= np.asarray(gold)) & (np.asarray(gold) < len(docs)))
    ):
        raise ValueError("Question IDs or gold passages do not match XQuAD")
    methods = {"adaptive": ranking(base, "adaptive"), **{key: run[key] for key in VIEWS}}
    if lite is not None:
        methods["mini100"] = lite["top"]
    for key, a in methods.items():
        check_top(key, a, n, len(docs))
    for other in (run, stage, lite):
        if other is None:
            continue
        for key in ("qid", "qids", "gold"):
            expected = gold if key == "gold" else qids
            if key in other and not np.array_equal(other[key], expected):
                raise ValueError(f"Different {key} order in the ranking archives")

    routed = run["rows"]
    if (
        routed.ndim != 1
        or routed.dtype.kind not in "iu"
        or len(np.unique(routed)) != len(routed)
        or not np.all((routed >= 0) & (routed < n))
    ):
        raise ValueError("Invalid routed question indices")
    raw = run["raw"]
    if raw.shape != (len(routed), 2, vote.K) or not np.isfinite(raw).all():
        raise ValueError("Invalid Qwen scores")
    observed = run.get("observed", None)
    if observed is not None and (observed.shape != raw.shape or observed.dtype.kind != "b"):
        raise ValueError("Invalid Qwen token mask")
    wide = methods["wide"]
    ids, logits = stage["ids"], stage["logits"]
    if "ids" in base and not np.array_equal(ids, base["ids"]):
        raise ValueError("Candidate IDs differ between the BGE and adaptive rankings")
    if ids.shape != (n, 50) or logits.shape != ids.shape:
        raise ValueError("Expected 50 candidate slots per question")
    finite = np.isfinite(logits)
    depth = finite.sum(axis=1)
    if not np.isin(depth, (20, 50)).all() or not np.array_equal(
        finite, np.arange(50) < depth[:, None]
    ):
        raise ValueError("Expected 20 or 50 BGE scores for each question")
    order = np.argsort(-np.where(finite, logits, -np.inf), axis=1, kind="stable")[:, :10]
    scores = np.take_along_axis(logits, order, 1)
    rows = np.flatnonzero(scores[:, 0] - scores[:, 1] < vote.MARGIN)
    if not np.array_equal(np.take_along_axis(ids, order, 1), wide) or not np.array_equal(
        rows, routed
    ):
        raise ValueError("Saved BGE scores disagree with the listwise input")
    replay = vote.rerank(wide, scores, routed, raw)
    for key in VIEWS[1:]:
        if not np.array_equal(replay[key], methods[key]):
            raise ValueError(f"Cannot reproduce {key} ranking")

    labels = []
    for i, example in enumerate(examples):
        doc = int(gold[i])
        if docs[doc] != example["context"]:
            raise ValueError(f"Wrong source passage for question {qids[i]}")
        answer, offset = reference(docs[doc], example)
        label = {
            "id": qids[i],
            "question": example["question"],
            "gold": doc,
            "answer": answer,
            "offset": offset,
            "bge": scores[i, : vote.K].tolist(),
            "depth": int(depth[i]),
        }
        labels.append(label)
    for j, i in enumerate(routed):
        # Align the second prompt to BGE's original order, including its missing-token flags.
        pair = np.stack((raw[j, 0], raw[j, 1, ::-1]))
        relative = np.maximum(pair - pair.max(axis=1, keepdims=True), -vote.CLIP)
        detail = {"logp": pair.tolist(), "joint": relative.mean(axis=0).tolist()}
        if observed is not None:
            detail["seen"] = [observed[j, 0].tolist(), observed[j, 1, ::-1].tolist()]
        labels[i]["vote"] = detail
    return {
        "docs": docs,
        "questions": labels,
        "runs": {k: v.tolist() for k, v in methods.items()},
        "settings": {
            "model": vote.MODEL,
            "margin": vote.MARGIN,
            "weight": vote.WEIGHT,
            "clip": vote.CLIP,
            "k": vote.K,
        },
    }


def collect(folder=ROOT / "results"):
    def read(name):
        with np.load(folder / f"xquad{name}.npz", allow_pickle=False) as archive:
            return dict(archive)

    base = read("")
    run = read("_listwise")
    lite = read("_lite") if (folder / "xquad_lite.npz").is_file() else None
    corpus = xquad.corpus()
    stage = read("_stage")
    result = package(corpus, base, run, stage, lite)
    if (
        folder.resolve() == (ROOT / "results").resolve()
        and (folder / "xquad_length_llm.npz").is_file()
    ):
        from src.experiment import xquad_length as full

        data, _ = full.extended_pools()
        stage["logits"] = logits = data["wide"][1]
        top, scores, rows = vote.prepare(stage["ids"], logits[:, :20], logits)
        calls = read("_length_llm")
        np.testing.assert_array_equal(rows, calls["rows"])
        raw = calls["raw"]
        methods = vote.rerank(top, scores, rows, raw)
        expanded = package(
            corpus, base, dict(calls, **methods), stage, {"top": full.mini.sort(*data["mini100"])}
        )
        live = folder / "effdl/linear_live.npz"
        if live.is_file():
            from scripts.effdl_infer import unanimous
            from src.effdl.route_controls import policy

            with np.load(live) as extra, np.load(folder / "effdl/xquad_route.npz") as original:
                np.testing.assert_array_equal(extra["qids"], base["qid"])
                np.testing.assert_array_equal(extra["wide"], top)
                np.testing.assert_array_equal(extra["rows"], rows)
                np.testing.assert_array_equal(extra["active"], rows[unanimous(extra["z"])])
                for k, arch in [("gdn_mean", "gated_deltanet"), ("linear_mean", "linear_attn")]:
                    ranking_, active = policy(
                        top, methods["forward"], rows, original["document_" + arch], "mean"
                    )
                    expanded["runs"][k] = ranking_.tolist()
                    for i in rows:
                        expanded["questions"][i][k] = bool(i in active)
                expanded["runs"]["linear_live"] = check_top(
                    "linear_live", extra["top"], len(top), len(corpus[0])
                ).tolist()
                for j, i in enumerate(rows):
                    expanded["questions"][i]["linear_live"] = bool(i in extra["active"])
                    expanded["questions"][i]["vote_ids"] = top[
                        i, extra["z"][:, j].argmax(1)
                    ].tolist()
        result["long"] = {"questions": expanded["questions"], "runs": expanded["runs"]}
    return result


def render(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Prevent any passage, question or ID from closing the application/json element.
    return TEMPLATE.read_text(encoding="utf-8").replace(
        "__XQUAD_DATA__", payload.replace("<", "\\u003c")
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../Разбор поиска XQuAD.html"))
    target = parser.parse_args(argv).output.resolve()
    if target.is_relative_to(ROOT) or target.suffix.lower() not in {".htm", ".html"}:
        parser.error("Choose an HTML path outside this repository. It includes local passages.")
    data = collect()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(data), encoding="utf-8")
    print(target)
    print(len(data["questions"]), "questions,", len(data["docs"]), "passages,", *data["runs"])


if __name__ == "__main__":
    main()

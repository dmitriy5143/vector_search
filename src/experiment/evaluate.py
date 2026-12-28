"""Generate compact, independently checkable artifacts, without copying the corpus."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import CACHE, canonical, partition, rows
from .metrics import normalize, paired, per_question, qa_metrics
from .qa_cache import SAMPLE, predict, sample
from .reader import QwenReader

METHODS = [
    "legacy",
    "legacy_ce",
    "raw",
    "stem",
    "e5",
    "rrf",
    "blend",
    "no_attention",
    "softmax",
    "linear",
]
QA_METHODS = ["legacy", "stem", "linear", "oracle"]
OUT = Path("results")


def write(path, obj):
    (OUT / path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def audit():
    partitions = {key: rows(key) for key in ["train", "validation", "test"]}
    info = {}
    for key, split in partitions.items():
        docs = {x["context"] for x in split}
        info[key] = {
            "rows": len(split),
            "docs": len(docs),
            "unique_questions": len({x["question"] for x in split}),
            "empty": sum(not x["answers"]["text"][0] for x in split),
            "median_words": float(np.median([len(x.split()) for x in docs])),
            "median_question": float(np.median([len(x["question"].split()) for x in split])),
        }
    val = partitions["validation"]
    train = partitions["train"]
    v_docs = {x["context"] for x in val}
    v_norm = {canonical(x) for x in v_docs}
    v_questions = {canonical(x["question"]) for x in val}
    retained = [
        x
        for x in train
        if canonical(x["context"]) not in v_norm and canonical(x["question"]) not in v_questions
    ]
    info["audit"] = {
        "train_val_shared_contexts": len(v_docs & {x["context"] for x in train}),
        "train_val_shared_questions": len(
            {x["question"] for x in val} & {x["question"] for x in train}
        ),
        "eligible_train": len(retained),
        "eligible_docs": len({x["context"] for x in retained}),
        "exact_answer": sum(x["answers"]["text"][0] in x["context"] for x in val),
        "casefold_answer": sum(
            x["answers"]["text"][0].casefold() in x["context"].casefold() for x in val
        ),
        "normalized_answer": sum(
            normalize(x["answers"]["text"][0]) in normalize(x["context"]) for x in val
        ),
        "exact_offset": sum(
            x["context"][x["answers"]["answer_start"][0] :].startswith(x["answers"]["text"][0])
            for x in val
        ),
    }
    write("dataset.json", info)


def retrieval():
    _, examples, gold = partition("validation")
    rankings = {name: np.load(CACHE / (name + ".npy")) for name in METHODS}
    for name, ids in rankings.items():
        if ids.shape != (len(gold), 10) or (ids < 0).any() or (ids > max(gold)).any():
            raise ValueError(f"{name}: incomplete or invalid ranking")
    scores = {name: per_question(ids, gold) for name, ids in rankings.items()}
    nq = np.array([len(x["question"].split()) for x in examples])
    out = {}
    for name, subset in [
        ("all", nq >= 0),
        ("short", nq <= 6),
        ("medium", (nq > 6) & (nq <= 10)),
        ("long", nq > 10),
        ("qa_sample", sample(len(gold))),
    ]:
        out[name] = {
            m: {k: float(a[subset].mean()) for k, a in s.items()} for m, s in scores.items()
        }
        out[name]["n"] = len(nq[subset])
    out["linear_minus"] = {
        k: paired(scores["linear"]["hit1"], s["hit1"], gold)
        for k, s in scores.items()
        if k != "linear"
    }
    write("retrieval.json", out)
    np.savez_compressed(
        OUT / "retrieval_top10.npz",
        gold=gold,
        qid=[x["id"] for x in examples],
        **{k: v.astype(np.int16) for k, v in rankings.items()},
    )


def qa():
    docs, examples, gold = partition("validation")
    ids = sample(len(gold), SAMPLE)
    top = {k: gold if k == "oracle" else np.load(CACHE / (k + ".npy"))[:, 0] for k in QA_METHODS}
    forecasts = []
    for i in ids:
        x = examples[i]
        out = {"id": x["id"], "doc": int(gold[i]), "methods": {}}
        for name, ordering in top.items():
            source_id = int(ordering[i])
            if source_id < 0:
                raise ValueError(f"Missing prediction: {name}, {i}")
            context = docs[source_id]
            entry = predict(x["question"], context, dry_run=True)
            answer = entry["answer"]
            if answer and answer not in context:
                raise ValueError("Unverified citation")
            em, f1 = qa_metrics(answer, x["answers"]["text"])
            out["methods"][name] = {
                "doc": source_id,
                "start": context.index(answer) if answer else -1,
                "length": len(answer),
                "seconds": entry["seconds"],
                "em": em,
                "f1": f1,
            }
        forecasts.append(out)
    metrics = {}
    for name in top:
        entries = [r["methods"][name] for r in forecasts]
        values = {k: float(np.mean([r[k] for r in entries])) for k in ("em", "f1")}
        matched = top[name][ids] == gold[ids]
        covered = np.array([r["length"] > 0 for r in entries])
        metrics[name] = dict(
            **values,
            hit1=float(matched.mean()),
            abstentions=int(sum(~covered)),
            nonempty_wrong_doc=int(sum(~matched & covered)),
            median_seconds=float(np.median([r["seconds"] for r in entries])),
        )
    diffs = {}
    for ref in top:
        if ref != "linear":
            diffs[ref] = {
                k: paired(
                    [r["methods"]["linear"][k] for r in forecasts],
                    [r["methods"][ref][k] for r in forecasts],
                    gold[ids],
                )
                for k in ("em", "f1")
            }
    write(
        "qa.json",
        {"model": QwenReader().model, "n": len(ids), "methods": metrics, "linear_minus": diffs},
    )
    with (OUT / "qa_spans.jsonl").open("w") as f:
        for record in forecasts:
            print(json.dumps(record, ensure_ascii=False), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "tasks",
        nargs="*",
        metavar="TASK",
        help="audit, retrieval, qa",
        default=["audit", "retrieval", "qa"],
    )
    for task in parser.parse_args().tasks:
        {"audit": audit, "retrieval": retrieval, "qa": qa}[task]()

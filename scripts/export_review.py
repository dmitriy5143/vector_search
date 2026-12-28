"""Package local span predictions as one offline HTML file. No model initialization."""

import argparse
import json
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import fmean

from src.experiment.data import partition
from src.experiment.metrics import qa_metrics

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("review.html")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def citation(docs, entry):
    doc, start, length = (entry[key] for key in ("doc", "start", "length"))
    if not 0 <= doc < len(docs):
        raise ValueError(f"Unknown paragraph {doc}")
    if start == -1 and length == 0:
        return ""
    if not 0 <= start < start + length <= len(docs[doc]):
        raise ValueError(f"Invalid span {start}+{length} for paragraph {doc}")
    return docs[doc][start : start + length]


def verify_run(docs, labels, records, summary):
    """Check all spans, per-example metrics and aggregates before embedding them."""
    if len(labels) != summary["n"] or len(labels) != len(records) or not labels:
        raise ValueError("Mismatched or empty QA sample")
    result = []
    for label, record in zip(labels, records, strict=True):
        if record["methods"].keys() != summary["methods"].keys():
            raise ValueError(f"Incomplete predictions for question {label['id']}")
        methods = {}
        for name, entry in record["methods"].items():
            answer = citation(docs, entry)
            em, f1 = qa_metrics(answer, label["answers"])
            if entry["em"] != em or not isclose(f1, entry["f1"], abs_tol=1e-10):
                raise ValueError(f"Metric mismatch for {name} on question {label['id']}")
            methods[name] = {key: entry[key] for key in ("doc", "start", "length", "f1", "em")}
        result.append(methods)
    for name, expected in summary["methods"].items():
        values = {k: fmean(row[name][k] for row in result) for k in ("em", "f1")}
        values["hit1"] = fmean(
            row[name]["doc"] == label["doc"] for row, label in zip(result, labels, strict=True)
        )
        for metric, actual in values.items():
            if not isclose(actual, expected[metric], abs_tol=1e-10):
                raise ValueError(f"Aggregate mismatch for {name}/{metric}")
    return result


def standard(docs, examples, gold, folder):
    lookup = {row["id"]: (row, int(doc)) for row, doc in zip(examples, gold, strict=True)}
    runs = {}
    labels = []
    for directory in (folder, folder / "qwen36"):
        if not (directory / "qa.json").is_file():
            continue
        summary = read(directory / "qa.json")
        model = summary["model"]
        records = lines(directory / "qa_spans.jsonl")
        extra = directory / "local_cascade_qa.json"
        if extra.exists():
            cascade = read(extra)
            if cascade["model"] != model or [x["id"] for x in cascade["records"]] != [
                x["id"] for x in records
            ]:
                raise ValueError("The adaptive run uses a different model or sample")
            summary["methods"]["adaptive"] = cascade["metrics"]
            for row, entry in zip(records, cascade["records"], strict=True):
                row["methods"]["adaptive"] = entry
        questions = []
        for record in records:
            row, doc = lookup[record["id"]]
            if record["doc"] != doc or record["methods"]["oracle"]["doc"] != doc:
                raise ValueError(f"Mismatched reference document for {row['id']}")
            answers = row["answers"]["text"]
            start = row["answers"]["answer_start"][0]
            text, ref = docs[doc], answers[0]
            if start < 0 or not text.startswith(ref, start):
                start = text.find(ref)
            questions.append(
                {
                    "id": row["id"],
                    "doc": doc,
                    "question": row["question"],
                    "answers": answers,
                    "start": start,
                }
            )
        if len({q["id"] for q in questions}) != len(questions):
            raise ValueError("Repeated question IDs in validation sample")
        if labels and questions != labels:
            raise ValueError("Qwen runs use different validation samples or ordering")
        labels = questions
        predictions = verify_run(docs, labels, records, summary)
        if model in runs and runs[model] != predictions:
            raise ValueError(f"Conflicting QA runs with the same model name: {model}")
        runs[model] = predictions
    if not runs:
        raise FileNotFoundError("No validation QA results found")
    return {"title": "SberQuAD", "labels": labels, "runs": runs}


def diagnostic(docs, path, source):
    experiment = read(path)
    if experiment["labels_sha256"] != sha256(source.read_bytes()).hexdigest():
        raise ValueError("Questions do not match the recorded diagnostic run")
    labels = []
    for number, row in enumerate(lines(source), start=1):
        ref = citation(docs, row)
        if not ref or row["sha256"] != sha256(docs[row["doc"]].encode()).hexdigest():
            raise ValueError(f"Invalid diagnostic reference {number}")
        labels.append(
            {
                "id": f"D{number:02d}",
                "doc": row["doc"],
                "question": row["question"],
                "answers": [ref],
                "start": row["start"],
            }
        )
    run = verify_run(docs, labels, experiment["records"], experiment["summary"])
    return {"title": "Новые вопросы", "labels": labels, "runs": {experiment["model"]: run}}


def collect():
    docs, examples, gold = partition("validation")
    folder = ROOT / "results"
    sets = [standard(docs, examples, gold, folder)]
    path = folder / "questions64.json"
    if path.exists():
        sets.append(diagnostic(docs, path, ROOT / "data" / "questions64.jsonl"))
    used = set()
    for dataset in sets:
        used.update(label["doc"] for label in dataset["labels"])
        for run in dataset["runs"].values():
            used.update(entry["doc"] for row in run for entry in row.values())
    decision = folder / "deployment.json"
    selected = read(decision)["selected"] if decision.is_file() else None
    return {"docs": {i: docs[i] for i in sorted(used)}, "sets": sets, "selected": selected}


def render(data):
    # Embedded text can contain HTML, including a literal closing script tag.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return TEMPLATE.read_text(encoding="utf-8").replace(
        "__REVIEW_DATA__", payload.replace("<", "\\u003c")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../Разбор ответов.html"))
    target = parser.parse_args().output.resolve()
    if target.is_relative_to(ROOT):
        parser.error("Choose a path outside the repository. This HTML includes local passages.")
    data = collect()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(data), encoding="utf-8")
    print(target)
    for dataset in data["sets"]:
        print(dataset["title"], len(dataset["labels"]), ", ".join(dataset["runs"]))


if __name__ == "__main__":
    main()

"""Select a concrete GGUF on the calibration sample and report paired uncertainty."""

from .evaluate import OUT, write
from .metrics import paired
from .verify import read


def summarize():
    readers = {x["model"]: x for x in (read(p.name) for p in sorted(OUT.glob("reader_qwen*.json")))}
    winner = max(
        readers.values(),
        key=lambda x: (x["metrics"]["f1"], x["metrics"]["em"], -x["metrics"]["abstain"]),
    )
    ids = [row["id"] for row in winner["records"]]
    comparison = {}
    for key, result in readers.items():
        if [x["id"] for x in result["records"]] != ids:
            raise ValueError(f"Different question sample for {key}")
        comparison[key] = paired(
            [x["f1"] for x in winner["records"]], [x["f1"] for x in result["records"]], ids
        )
    report = {
        "selected": winner["model"],
        "n": len(ids),
        "unit": "question",
        "selected_minus_f1": comparison,
    }
    return report


def check_selected(model):
    selected = read("selection.json")["selected"]
    if selected != model:
        raise ValueError(
            f"Expected {selected}, got {model}. Check QWEN_MODEL and the server alias."
        )


if __name__ == "__main__":
    report = summarize()
    write("selection.json", report)
    print(report)

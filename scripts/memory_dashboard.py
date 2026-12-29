"""Build the standalone comparison page from the saved numerical reports."""

import json
from pathlib import Path

TEMPLATE = Path(__file__).with_suffix(".html")
OUTPUT = Path("output/memory_dashboard.html")


def load(name):
    return json.loads((Path("results") / (name + ".json")).read_text())


def payload():
    out = {}
    base = load("effdl/multiq_rank")["results"]
    pairs = load("effdl/multiq_pairs")["results"]
    out["multi"] = {}
    for k in (5, 2):
        evidence = pairs[f"both_at_{k}"]
        out["multi"][str(k)] = {
            "all": {
                "n": base["n"],
                "both_available": base["both_in_pool"],
                "counts": evidence["counts"],
            },
            **evidence["diagnostic"],
        }
    second = load("effdl/second_pass")["results"]
    out["second"] = {
        "all": {
            "n": second["n"],
            "both_at_5": second["both_at_5"],
            "both_at_50": {k: v["both"] for k, v in second["coverage"].items()},
        },
        **second["diagnostic"],
    }
    out["sber"] = load("effdl/pool_bge")["methods"]
    out["sberN"] = load("effdl/pool_bge")["n"]
    out["reader"] = {}
    for label, filename in (("XQuAD.ru", "memory_probe"), ("SberQuAD", "memory_sber")):
        data = load("effdl/" + filename)
        out["reader"][label] = {
            "n": data["n"],
            "visible": data["reachable"],
            "full": data["reachable_all_words"],
            "scores": {k: v["f1"] for k, v in data["scores"].items()},
        }
    bridge = load("bridge_pilot_confirmation")
    out["bridge"] = {
        k: {
            "n": bridge[k]["n"],
            "counts": {
                m: round(v["all@5"] * bridge[k]["n"]) for m, v in bridge[k]["means"].items()
            },
        }
        for k in ("all", "two", "three_plus")
    }
    out["gate"] = {str(i): load("effdl/memory_ceiling")[f"xquad{i}"] for i in (93, 166)}
    return out


def render():
    data = json.dumps(payload(), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text().replace("__MEMORY_DATA__", data)


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(render())

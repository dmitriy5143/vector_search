"""Export the standalone comparison of rus-XQuAD, GDN and optional device benchmarks."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_suffix(".html")


def read(path):
    return json.loads(path.read_bytes())


def same(a, b):
    if not math.isclose(a, b, abs_tol=1e-12):
        raise ValueError(f"Inconsistent measurements {a} versus {b}")


def route(data):
    """Check all paired comparisons, dropping individual identifiers."""
    methods = data["methods"]
    if (data["questions"], data["paragraphs"], data["articles"]) != (1190, 240, 48):
        raise ValueError("Unexpected XQuAD split")
    for key, m in methods.items():
        same(m["metrics"]["hit1"] * data["questions"], m["correct"])
        if not (
            0 <= m["calls"] <= 93 and m["input_tokens"] >= 0 and 0 <= m["metrics"]["ndcg10"] <= 1
        ):
            raise ValueError(f"Invalid cost or quality for {key}")
    pairs = {}
    for key, refs in data["comparisons"].items():
        model = methods[key]
        pairs[key] = {}
        for ref, detail in refs.items():
            baseline = methods[ref]
            delta = model["metrics"]["ndcg10"] - baseline["metrics"]["ndcg10"]
            same(
                model["correct"] - baseline["correct"], detail["gain_first"] - detail["loss_first"]
            )
            for group in ("paragraph", "article"):
                stats = detail[group]
                same(delta, stats["delta"])
                if stats["wins"] + stats["losses"] != len(detail["changed_gold_rank"]):
                    raise ValueError("Inconsistent number of changed gold ranks")
            pairs[key][ref] = {k: v for k, v in detail.items() if k != "changed_gold_rank"}
    return {"methods": methods, "comparisons": pairs}


def cuda_series(data, trained):
    """Re-estimate paired ratios from the original CUDA events, not from rounded summaries."""
    meta = data["meta"]
    if meta["device"] != "cuda" or not meta.get("gpu"):
        raise ValueError("Expected a CUDA timing archive")
    if ("checkpoint_sha256" in meta) != trained:
        raise ValueError("Unexpected type of model in CUDA archive")
    n = meta["samples"]
    draws = np.random.default_rng(2025).integers(n, size=(2000, n))
    scopes = ("prepare", "mixer", "reader") if trained else ("prepare", "reader")
    rows = []
    for row in data["rows"]:
        if "error" in row:
            continue
        out = {k: row[k] for k in ("dtype", "batch", "length")}
        for scope in scopes:
            rec = row[scope]
            samples = rec["us"]
            timings = {}
            for name, times in samples.items():
                if len(times) != n or not all(t > 0 and math.isfinite(t) for t in times):
                    raise ValueError("Missing or nonpositive CUDA event times")
                timings[name] = median(times)
                same(timings[name], rec["median_us"][name])
            ratios = {}
            for base in ("torch", "v1"):
                relative = np.asarray(samples[base]) / samples["v2"]
                ci = np.quantile(np.median(relative[draws], axis=1), [0.025, 0.975])
                ratios[base] = [float(np.median(relative)), *map(float, ci)]
                for a, b in zip(ratios[base], rec["paired_over_v2_median_ci95"][base], strict=True):
                    same(a, b)
            err = max(rec["max_abs"]["v2"])
            if err > rec["atol"]:
                raise ValueError("Unverified v2 output")
            out[scope] = {
                "median": timings,
                "ratios": ratios,
                "error": err,
                "tol": rec["atol"],
                "inner": rec["inner"],
            }
        rows.append(out)
    if not rows:
        raise ValueError("No complete CUDA measurements")
    return {"gpu": meta["gpu"], "n": n, "rows": rows, "failed": len(data["rows"]) - len(rows)}


def scan_series(data):
    """Use the benchmark verifier for source, weight, paired timing and parity checks."""
    from scripts.colab_verify import verify_scan

    verify_scan(data)
    meta = data["meta"]
    rows = []
    for row in data["rows"]:
        out = {
            "mode": row["mode"],
            "batch": row["batch"],
            "length": meta["T"],
            "dtype": meta["dtype"],
        }
        for scope in ("reader", "mixer"):
            point = row[scope]
            mx, rel = point["errors"]["scan"]
            out[scope] = {
                "median": point["median_us"],
                "ratios": point["over_scan"],
                "error": mx,
                "relative": rel,
                "tol": 1e-3,
                "inner": meta["inner"],
            }
        rows.append(out)
    return {"gpu": meta["gpu"], "n": meta["samples"], "rows": rows, "failed": 0}


def pipeline_series(data):
    """Keep the two budgets separate and never embed input texts or model answers."""
    out = {}
    for scope, methods, keys in (
        (
            "retrieval",
            ("standard", "compressed"),
            ("seconds", "ndcg10", "tokens", "calls", "correct"),
        ),
        ("answers", ("standard", "compressed", "memory"), ("seconds", "em", "f1")),
    ):
        out[scope] = {}
        for method in methods:
            row = {k: data[scope][method][k] for k in keys}
            if any(not math.isfinite(v) or v < 0 for v in row.values()) or row["seconds"] <= 0:
                raise ValueError(f"Invalid pipeline record {scope}/{method}")
            if (
                any(row.get(k, 0) > 1 for k in ("ndcg10", "em", "f1"))
                or row.get("correct", 0) > 1190
            ):
                raise ValueError(f"Expected fractions in {scope}/{method}")
            out[scope][method] = row
    return out


def collect(results=ROOT / "results", *, cuda=None, qa=None, scan=None, pipeline=None):
    control = read(results / "representation_controls.json")
    if (control["n"], control["documents"]) != (1190, 240):
        raise ValueError("Unexpected controls")
    for row in control["methods"].values():
        ref = control["methods"][row["ref"]]
        same(row["ndcg10"] - ref["ndcg10"], row["ndcg10_minus_ref"]["delta"])
    docs = route(read(results / "effdl/gdn_xquad.json"))
    reading = route(read(results / "effdl/gdn_reading.json"))
    for name in ("bge", "linear", "forward", "gap_61"):
        if docs["methods"][name] != reading["methods"][name]:
            raise ValueError(f"Different control in {name}")
    data = {"search": control["methods"], "docs": docs, "reading": reading, "cuda": {}}
    for path, trained, key, filename in (
        (cuda, False, "bench", "gdn_colab_raw.json"),
        (qa, True, "qa", "gdn_qa_raw.json"),
    ):
        default = results / "colab" / filename
        if path is not None or default.is_file():
            data["cuda"][key] = cuda_series(read(path or default), trained)
    default = results / "colab/gdn_scan_raw.json"
    if scan is not None or default.is_file():
        archive = read(scan or default)
        if "qa" in data["cuda"]:
            previous = read(qa or results / "colab/gdn_qa_raw.json")["meta"]
            for key in ("input_sha256", "checkpoint_sha256", "gpu", "pairs"):
                if previous[key] != archive["meta"][key]:
                    raise ValueError(f"Different QA timing conditions for {key}")
        data["cuda"]["scan"] = scan_series(archive)
    default = results / "effdl/pipeline.json"
    if pipeline is not None or default.is_file():
        data["pipeline"] = pipeline_series(read(pipeline or default))
    return data


def render(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload.replace("<", "\\u003c"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../Поиск и GDN.html"))
    parser.add_argument("--cuda", type=Path, help="Raw benchmark.py CUDA measurements")
    parser.add_argument("--qa", type=Path, help="Raw qa_gpu.py CUDA measurements")
    parser.add_argument("--scan", type=Path, help="Raw trained gdn_scan.py CUDA measurements")
    parser.add_argument("--pipeline", type=Path, help="End-to-end timing report")
    args = parser.parse_args(argv)
    path = args.output.resolve()
    if path.suffix.lower() not in {".htm", ".html"} or path == TEMPLATE:
        parser.error("Choose another HTML file")
    data = collect(cuda=args.cuda, qa=args.qa, scan=args.scan, pipeline=args.pipeline)
    page = render(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    print(path, len(page.encode()), "bytes")


if __name__ == "__main__":
    main()

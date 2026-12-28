"""Generate one self-contained offline HTML file from the EffDL audit and transfer results."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from scripts import effdl_evidence as audit

ROOT = audit.ROOT
TEMPLATE = Path(__file__).with_suffix(".html")


def benchmark(files):
    """Same fastest successful implementation per mode as in the audit, at all lengths."""
    data = audit.summarize(files)
    groups = defaultdict(list)
    for name, raw in files.items():
        if not name.endswith(".jsonl"):
            continue
        for line in raw.splitlines():
            r = json.loads(line)
            if r.get("sweep") == "seq_len" and r["status"] == "ok":
                groups[r["layer"], r["value"], r["mode"]].append(r)

    def winner(name, length, mode):
        return min(groups[name, length, mode], key=lambda x: (x["latency_ms_median"], x["impl"]))

    lengths = sorted({length for _, length, _ in groups})
    out = {}
    for key, m in data["models"].items():
        if m["layer"] is None:
            continue
        name = m["layer"]["forward"]["layer"]
        points = {}
        for length in lengths:
            f = winner(name, length, "forward")
            p = winner(name, length, "prefill")
            t = winner(name, length, "train")
            points[str(length)] = {
                "forward": f["latency_ms_median"],
                "impl": f["impl"],
                "state": p["state_bytes_per_sample"],
                "train": t["latency_ms_median"],
                "peak": t["peak_vram_bytes"],
                "p90": f["latency_ms_p90"],
            }
        out[key] = {
            "name": m["label"],
            "mqar": m["mqar"]["final_acc"] if m["mqar"] else None,
            "copy": m["selective_copy"]["final_acc"],
            "params": m["selective_copy"]["non_embedding_params"],
            "lr": m["selective_copy"]["lr"],
            "points": points,
        }
    return out


def triton(folder):
    upstream = json.loads((folder / "upstream.json").read_bytes())
    results = {}
    for mode in ("graph", "eager"):
        for run in (1, 2):
            path = folder / f"paired_{mode}_run{run}.jsonl.gz"
            content = gzip.decompress(path.read_bytes())
            if audit.sha(content) != upstream["sha256_uncompressed"][path.stem]:
                raise ValueError(f"Wrong SHA-256 for {path.name}")
            meta, *rows = map(json.loads, content.splitlines())
            if (
                meta["graph"] != (mode == "graph")
                or meta["samples"] != 200
                or meta["warmup_pairs"] != 30
            ):
                raise ValueError(f"Unexpected protocol in {path.name}")
            for row in rows:
                p = row["params"]
                key = f"B{p['batch_size']} · {p['seq_len']} · {p['heads']}×{p['head_dim']}"
                entry = results.setdefault(key, {}).setdefault(mode, {}).setdefault(row["mode"], [])
                if row["status"] != "ok" or len(entry) != run - 1:
                    raise ValueError("Missing or repeated timing")
                values = {}
                for impl, src in row["implementations"].items():
                    samples = src["samples_ms"]
                    value = median(samples)
                    if len(samples) != 200 or value != src["p50_ms"] or value <= 0:
                        raise ValueError("Incorrect Triton timings")
                    values[impl] = value
                source = row["implementations"]
                values["paired"] = {
                    impl: median(
                        a / b
                        for a, b in zip(
                            source["fla"]["samples_ms"], source[impl]["samples_ms"], strict=True
                        )
                    )
                    for impl in ("fused_prep", "fused_strided")
                }
                entry.append(values)
    return results


def collect(results=ROOT / "results"):
    x = json.loads((results / "effdl/xquad_route.json").read_bytes())
    controls = json.loads((results / "effdl/route_controls.json").read_bytes())
    native = json.loads((results / "effdl/native_bench.json").read_bytes())
    policies = {
        label: {k: m[k] for k in ("calls", "metrics", "gap_only", "vs_gap", "vs_forward")}
        for label, m in controls["controls"].items()
    }
    for k, v in policies["linear_attn_unanimous"]["metrics"].items():
        if controls["live"][k] != v:
            raise ValueError("Inconsistent live run")
    for arch, method in x["documents"].items():
        if policies[arch + "_mean"]["metrics"] != method["early"]:
            raise ValueError("Inconsistent mean rule")
        if method["calls"] + method["saved_calls"] != x["routed"] or (
            x["forward"]["correct"] + method["gained_top1"] - method["lost_top1"]
            != method["early"]["correct"]
        ):
            raise ValueError("Inconsistent routing data")
    return {
        "models": benchmark(audit.read(results / "effdl_evidence")),
        "xquad": {
            k: x[k]
            for k in (
                "n",
                "routed",
                "pairs",
                "seeds",
                "wide",
                "forward",
                "documents",
                "reading",
                "gdn_f1_minus",
            )
        },
        "policies": policies,
        "native": {dev: results["stats"] for dev, results in native["devices"].items()},
        "kernels": triton(results / "gdn_prep"),
    }


def render(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload.replace("<", "\\u003c"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../Бенчмарк EffDL.html"))
    target = parser.parse_args(argv).output.resolve()
    if target.suffix.lower() not in {".htm", ".html"} or target == TEMPLATE:
        parser.error("Choose an HTML file other than the source template")
    page = render(collect())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()

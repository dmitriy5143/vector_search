"""Recompute the EffDL tables offline, without loading model code or running CUDA."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/effdl_evidence"
DOC = ROOT / "docs/effdl_evidence.md"
REV = "a4d30c0de965e82f933afe4046013d19b8398b64"
PIN = "00025364e7669841ef10bcac9389ee5269f6f9610e085a9e940cce0eb1080e47"
PATTERNS = (
    "results/layers/rtx4090_bf16/raw/*.jsonl",
    "results/layers/rtx4090_bf16/bench_config.yaml",
    "results/synth/*/runs/*.json",
    "results/synth/*/synth_config.yaml",
)
# Keys are synth_v2 run names. One-head RNNs have no equivalent layer measurements.
MODELS = {
    "full_attn": ("MHA", "full_attn-mha"),
    "full_attn_gqa": ("GQA", "full_attn-gqa4"),
    "full_attn_mqa": ("MQA", "full_attn-mqa"),
    "mla": ("MLA", "mla"),
    "swa": ("SWA", "swa"),
    "nsa": ("NSA", "nsa"),
    "linear_attn": ("Linear Attention", "linear_attn"),
    "gla": ("GLA", "gla"),
    "mamba2": ("Mamba-2", "mamba2"),
    "gated_deltanet": ("Gated DeltaNet", "gated_deltanet"),
    "kda": ("KDA", "kda"),
    "flashrnn": ("FlashRNN", "flashrnn"),
    "flashrnn_1h": ("FlashRNN 1h", None),
    "pararnn": ("ParaRNN", "pararnn"),
    "pararnn_1h": ("ParaRNN 1h", None),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(files):
    """Pin the ordered list of paths AND each unmodified source file (independent of ZIP)."""
    manifest = "".join(f"{sha(files[name])}  {name}\n" for name in sorted(files)).encode()
    if sha(manifest) != PIN:
        raise ValueError(f"SHA-256 mismatch. Expected the original EffDL results at {REV}")
    return manifest


def pack(source, out):
    files = {
        p.relative_to(source).as_posix(): p.read_bytes() for g in PATTERNS for p in source.glob(g)
    }
    manifest = verify(files)
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(out / "raw.zip", "w") as archive:
        for name in sorted(files):
            archive.writestr(
                ZipInfo(name), files[name], compress_type=ZIP_DEFLATED, compresslevel=9
            )
    (out / "SHA256SUMS").write_bytes(manifest)


def read(out=OUT):
    with ZipFile(out / "raw.zip") as archive:
        files = {p.filename: archive.read(p) for p in archive.infolist()}
        if len(files) != len(archive.infolist()):
            raise ValueError("Duplicate archive entry")
    if verify(files) != (out / "SHA256SUMS").read_bytes():
        raise ValueError("SHA256SUMS differs from the verified manifest")
    return files


def layers(files):
    points, metadata = [], []
    for name, raw in files.items():
        if not name.endswith(".jsonl"):
            continue
        meta, *rows, done = map(json.loads, raw.splitlines())
        if meta["kind"] != "meta" or done["kind"] != "done":
            raise ValueError(f"Incomplete layer log {name}")
        metadata.append(meta)
        for i, row in enumerate(rows, 2):
            if row["kind"] != "point" or (row["layer"], row["impl"]) != (
                meta["layer"],
                meta["impl"],
            ):
                raise ValueError(f"Mislabelled row in {name}")
            row["source"] = f"{name}#L{i}"
            points.append(row)
    keys = ("gpu", "torch", "python", "dtype", "vram_cap_bytes")
    hardware = {key: metadata[0][key] for key in keys}
    if any(any(m[k] != hardware[k] for k in keys) for m in metadata):
        raise ValueError("Mixed hardware or runtime")
    groups = defaultdict(list)
    for r in points:
        if r["status"] != "ok":
            continue
        p = r["params"]
        tokens = p["batch_size"] * (1 if r["mode"] == "decode" else p["seq_len"])
        if (
            r["timer"] != "cuda_events"
            or r["baseline_vram_bytes"] + r["peak_delta_bytes"] != r["peak_vram_bytes"]
            or not math.isclose(r["tokens_per_s"], tokens * 1000 / r["latency_ms_median"])
        ):
            raise ValueError(f"Inconsistent measurements at {r['source']}")
        groups[r["layer"], r["sweep"], r["value"], r["mode"]].append(r)

    def winner(layer, mode, length=65536, batch=1):
        axis, value = ("seq_len", length) if batch == 1 else ("batch_size", batch)
        rows = groups[layer, axis, value, mode]
        for r in rows:
            p = r["params"]
            if (p["batch_size"], p["seq_len"], p["heads"], p["head_dim"], p["d_model"]) != (
                batch,
                length,
                16,
                64,
                1024,
            ):
                raise ValueError(f"Unexpected shape at {r['source']}")
        best = min(rows, key=lambda x: (x["latency_ms_median"], x["impl"]))
        return {
            k: v
            for k, v in best.items()
            if k not in ("kind", "status", "arch", "variant", "axis", "value", "sweep")
        }

    by_layer = {
        layer: {
            **{mode: winner(layer, mode) for mode in ("forward", "train", "prefill", "decode")},
            "forward_512": winner(layer, "forward", 512),
            "forward_8192": winner(layer, "forward", 8192),
            "decode_64x4096": winner(layer, "decode", 4096, 64),
        }
        for layer in sorted({m["layer"] for m in metadata})
    }
    stats = {
        **hardware,
        "layer_count": len(by_layer),
        "implementations": len(metadata),
        "points": len(points),
        "statuses": dict(Counter(r["status"] for r in points)),
        "measured_iters": sum(r["iters"] for r in points if r["status"] == "ok"),
    }
    return stats, by_layer


def select_lr(rows):
    """train_synth.py sweep_key, with the original ascending LR grid for exact ties."""

    def key(r):
        return round(r["val_loss"], 2), -round(r["val_acc"], 2), abs(math.log10(r["lr"]) + 3)

    valid = [r for r in rows if r["status"] == "ok" and math.isfinite(r["val_loss"])]
    return min(sorted(valid, key=lambda r: r["lr"]), key=key)


def compact(r):
    return {
        k: r[k]
        for k in (
            "source",
            "arch",
            "impl",
            "params",
            "lr",
            "steps_done",
            "stop_reason",
            "non_embedding_params",
            "total_params",
            "state_bytes_per_sample",
            "val_loss",
            "val_acc",
            "final_acc",
        )
    }


def summarize(files):
    verify(files)
    hardware, by_layer = layers(files)
    if set(by_layer) != {layer for _, layer in MODELS.values() if layer}:
        raise ValueError("Unmapped layer architecture")
    seeds = {}
    groups = defaultdict(list)
    for name, raw in sorted(files.items()):
        group = name.split("/")[2]
        if name.endswith("/synth_config.yaml"):
            seeds[group] = int(re.search(rb"^seed: (\d+)$", raw, re.MULTILINE)[1])
        if not name.endswith(".json"):
            continue
        r = json.loads(raw)
        if (
            r["status"] != "ok"
            or r["regime"] != "params"
            or r["gpu"] != hardware["gpu"]
            or r["torch"] != hardware["torch"]
            or r["curve"][-1]["step"] != r["steps_done"]
            or r["curve"][-1]["eval_loss"] != r["val_loss"]
            or r["curve"][-1]["eval_acc"] != r["val_acc"]
        ):
            raise ValueError(f"Incomplete or inconsistent training record {name}")
        cfg, task = r["train_cfg"], r["task_cfg"]
        targets = task.get("num_queries", task.get("num_tokens"))
        n = cfg["batch_size"] * cfg["eval_batches"] * targets
        for length in task["eval_lens"]:
            acc = r["final_acc"][str(length)]
            if not (0 <= acc <= 1 and (acc * n).is_integer()):
                raise ValueError(f"Invalid test accuracy in {name}")
        groups[group].append(r | {"source": name})

    runs = groups.pop("synth_v2")
    cfg = runs[0]["train_cfg"]
    tasks = {r["task"]: r["task_cfg"] for r in runs}
    target = runs[0]["target_params"]
    if any(
        r["train_cfg"] != cfg or r["task_cfg"] != tasks[r["task"]] or r["target_params"] != target
        for r in runs
    ):
        raise ValueError("Disagreement on synthesis budget")
    mqar = defaultdict(list)
    copying = {}
    for r in runs:
        if r["task"] == "mqar":
            mqar[r["arch"]].append(r)
        elif r["task"] == "selective_copy" and r["arch"] not in copying:
            copying[r["arch"]] = r
        else:
            raise ValueError(f"Unexpected training record {r['source']}")
    if set(copying) != set(MODELS) or set(mqar) != set(MODELS) - {"full_attn_mqa", "full_attn_gqa"}:
        raise ValueError("Unexpected coverage of synth_v2")
    if any(sorted(r["lr"] for r in rows) != cfg["lr_grid"] for rows in mqar.values()):
        raise ValueError("Incomplete LR search")
    chosen = {name: select_lr(rows) for name, rows in mqar.items()}
    models = {}
    for arch, (label, layer) in MODELS.items():
        parent = arch if arch in chosen else "full_attn"
        if copying[arch]["lr"] != chosen[parent]["lr"]:
            raise ValueError(f"Wrong learning rate in selective copying for {arch}")
        if arch in chosen and any(
            chosen[arch][key] != copying[arch][key]
            for key in ("params", "non_embedding_params", "state_bytes_per_sample")
        ):
            raise ValueError(f"Different LM configurations in MQAR and copying for {arch}")
        models[arch] = {
            "label": label,
            "layer": by_layer.get(layer),
            "lr_from": parent,
            "mqar": compact(chosen[arch]) if arch in chosen else None,
            "selective_copy": compact(copying[arch]),
        }
    return {
        "revision": REV,
        "manifest_sha256": PIN,
        "layers": hardware,
        "synth_v2": {
            "seed": seeds["synth_v2"],
            "runs": len(runs),
            "stages": dict(Counter(r["stage"] for r in runs)),
            "train_cfg": cfg,
            "tasks": tasks,
            "target_params": target,
            "steps": sum(r["steps_done"] for r in runs),
            "input_positions": sum(
                r["steps_done"] * cfg["batch_size"] * r["task_cfg"]["seq_len"] for r in runs
            ),
            "clock_inversions": sum(r["train_time_s"] > r["wall_time_s"] for r in runs),
            "sweep": {
                k: [
                    {key: r[key] for key in ("lr", "steps_done", "val_loss", "val_acc")}
                    for r in sorted(v, key=lambda x: x["lr"])
                ]
                for k, v in mqar.items()
            },
        },
        "models": models,
        "diagnostics": {
            g: {"seed": seeds[g], "runs": [compact(r) for r in rows]} for g, rows in groups.items()
        },
    }


def fmt(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",")


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join(
        [line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *map(line, rows)]
    )


def tables(data):
    joint, costs, quality, diagnostic = [], [], [], []
    for model in data["models"].values():
        label = model["label"]
        lm = model["mqar"]
        cp = model["selective_copy"]
        layer = model["layer"]
        if layer:
            cost = [fmt(layer[key]["latency_ms_median"]) for key in ("forward", "train")]
            cost += [
                fmt(layer["train"]["peak_vram_bytes"] / 2**30),
                fmt(layer["prefill"]["state_bytes_per_sample"] / 1024, 0),
            ]
            costs.append(
                [label, layer["forward"]["impl"], str(layer["forward"]["num_params"])]
                + [
                    fmt(layer[k]["latency_ms_median"])
                    for k in ("forward_512", "forward_8192", "prefill", "decode")
                ]
                + [layer["decode_64x4096"]["impl"], fmt(layer["decode_64x4096"]["tokens_per_s"], 0)]
            )
        else:
            cost = ["—"] * 4
        joint.append(
            [
                label,
                *cost,
                str(cp["non_embedding_params"]),
                fmt(lm["final_acc"]["2048"], 4) if lm else "—",
                fmt(cp["final_acc"]["2048"], 4),
            ]
        )
        shape = cp["params"]

        def accs(task):
            return (
                " / ".join(fmt(task["final_acc"][str(n)], 4) for n in (256, 512, 1024, 2048))
                if task
                else "—"
            )

        steps = f"{lm['steps_done'] if lm else '—'} / {cp['steps_done']}"
        quality.append(
            [
                label,
                str(shape["d_model"]),
                f"{shape['heads']} × {shape['head_dim']}",
                fmt(cp["state_bytes_per_sample"] / 1024, 2),
                f"{cp['lr']:.0e}",
                steps,
                accs(lm),
                accs(cp),
            ]
        )

    for g in data["diagnostics"].values():
        for r in g["runs"]:
            diagnostic.append(
                [
                    r["arch"],
                    str(g["seed"]),
                    str(r["steps_done"]),
                    str(r["non_embedding_params"]),
                    fmt(r["final_acc"]["256"], 4),
                    fmt(r["final_acc"]["2048"], 4),
                ]
            )
    return {
        "joint": table(
            [
                "Механизм",
                "F, мс",
                "F+B, мс",
                "Пик, ГиБ",
                "Состояние, КиБ",
                "Парам. LM",
                "MQAR 2048",
                "Copy 2048",
            ],
            joint,
        ),
        "costs": table(
            [
                "Слой",
                "Ядро F",
                "Парам. слоя",
                "F 512",
                "F 8K",
                "Prefill 64K",
                "Decode 64K",
                "Ядро B64",
                "ток/с B64",
            ],
            costs,
        ),
        "quality": table(
            ["LM", "Ширина", "Головы × d", "КиБ", "LR", "Шаги M / C", "MQAR", "Copy"], quality
        ),
        "diagnostic": table(
            ["Вариант", "Seed", "Шаги", "Парам. LM", "MQAR 256", "MQAR 2048"], diagnostic
        ),
    }


def render(doc, data):
    for name, content in tables(data).items():
        start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
        if doc.count(start) != 1 or doc.count(end) != 1:
            raise ValueError(f"Expected a single {name} table")
        before, tail = doc.split(start)
        after = tail.split(end)[1]
        doc = f"{before}{start}\n{content}\n{end}{after}"
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--source", type=Path, help="Repack the pinned files from an EffDL checkout first"
    )
    mode.add_argument(
        "--check", action="store_true", help="Verify all inputs and outputs without writing"
    )
    args = parser.parse_args(argv)
    if args.source:
        pack(args.source, OUT)
    result = summarize(read(OUT))
    generated = {
        OUT / "summary.json": json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n",
        DOC: render(DOC.read_text(encoding="utf-8"), result),
    }
    for path, content in generated.items():
        if args.check:
            if content != path.read_text(encoding="utf-8"):
                raise ValueError(f"Stale generated output {path}")
        else:
            path.write_text(content, encoding="utf-8")
    print(
        f"EffDL {REV[:7]} · {result['layers']['points']} points · {result['synth_v2']['runs']} synth_v2 runs"
    )


if __name__ == "__main__":
    main()

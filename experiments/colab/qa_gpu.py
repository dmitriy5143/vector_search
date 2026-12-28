"""Latency and numerical parity for the frozen SberQuAD GDN on five rus-XQuAD pairs.

Run the cell produced by scripts.colab_qa_pack. This process never fetches a
dataset, label, model, tokenizer or external module. The input archive contains
word features, FP32 tensors and IDs only. Neither quality nor E5 cost is measured.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.effdl import kernel_bridge as bridge
from src.effdl.model import build_model

from . import benchmark as bench

SCOPES = (("prepare", 20), ("mixer", 5), ("reader", 2))


def load_payload(path):
    with np.load(path, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays["manifest"]))
        x = arrays["inputs"]
        state = {k[2:]: torch.from_numpy(arrays[k]) for k in arrays.files if k.startswith("w.")}
    if x.shape != (5, 128, 392) or x.dtype != np.float16 or not np.isfinite(x).all():
        raise ValueError("Invalid E5 feature tensor")
    if hashlib.sha256(x.tobytes()).hexdigest() != metadata["input_sha256"]:
        raise ValueError("Feature checksum mismatch")
    if not all(t.dtype == torch.float32 and t.isfinite().all() for t in state.values()):
        raise ValueError("Expected finite FP32 checkpoint tensors")
    model = build_model("gated_deltanet", 392).eval()
    model.load_state_dict(state, strict=True)
    return model, torch.from_numpy(x), metadata


def readers(model, device, dtype):
    ref = bridge.set_prep(copy.deepcopy(model).to(device=device, dtype=dtype), "reference")
    result = {"torch": ref}
    if device == "cuda":
        result["v1"] = bridge._other_model(ref, bridge._contiguous())
        result["v2"] = bridge.set_prep(copy.deepcopy(ref), "triton")
    return result


def short_row(row):
    head = [row["dtype"], row["batch"]]
    if "error" in row:
        return head + [row["error"][:160]]
    for scope, _ in SCOPES:
        timing = row[scope]
        head.extend(round(timing["median_us"][key], 2) for key in bench.PREP)
        head.extend(round(x, 4) for x in timing["paired_over_v2_median_ci95"]["torch"])
        head.append(float(f"{max(timing['max_abs']['v2']):.5g}"))
    return head


@torch.inference_mode()
def run(payload, target, cpu_check=False):
    if not cpu_check and not torch.cuda.is_available():
        raise RuntimeError("Enable an NVIDIA GPU in Colab")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model, inputs, metadata = load_payload(payload)
    device = "cpu" if cpu_check else "cuda"
    metadata.update(
        device=device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        samples=bench.SAMPLES,
        scope="forward only, no E5, no QA quality",
        warmup=5,
        payload_sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),
    )
    if not cpu_check:
        import triton

        metadata.update(
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            triton=triton.__version__,
            capability=torch.cuda.get_device_capability(),
        )
    print("GDN_QA_START", device, metadata.get("gpu"), metadata["checkpoint_sha256"], flush=True)
    rows = []
    for half in (False, True):
        dtype = torch.float16 if half else torch.float32
        layers = readers(model, device, dtype)
        for size in (1, 5):
            row = {"dtype": "fp16_amp" if half else "fp32", "batch": size, "length": 128}
            try:
                x = inputs[:size].to(device=device, dtype=dtype)
                with torch.autocast(device, dtype=torch.float16, enabled=half):
                    ops, row["stride"] = bench.operations(layers, x)
                    first = layers["torch"]
                    hidden = first.blocks[0].norm1(first.embedding(x))
                    ops["mixer"] = {
                        name: (lambda m=m, h=hidden: m.blocks[0].mixer.inner(h))
                        for name, m in layers.items()
                    }
                    for scope, inner in SCOPES:
                        row[scope] = bench.check(ops[scope], scope, half)
                        if not cpu_check:
                            row[scope].update(bench.timings(ops[scope], inner))
                    logits = layers["torch"](x)
                    if logits.shape != (size, 128, 2):
                        raise AssertionError("Unexpected reader output")
                    row["reference_l2"] = float(logits.float().norm())
                    if not half:
                        native = copy.deepcopy(model).to(device)(x)
                        row["native_vs_reference_max_abs"] = float((native - logits).abs().max())
            except (
                RuntimeError,
                ValueError,
                TypeError,
                AssertionError,
                ArithmeticError,
                ImportError,
            ) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                print("GDN_QA_ERROR", row["dtype"], size, row["error"][:350], flush=True)
            rows.append(row)
            target.write_text(json.dumps({"meta": metadata, "rows": rows}, allow_nan=False))
            print("GDN_QA_GROUP", row["dtype"], size, flush=True)
    failed = sum("error" in row for row in rows)
    print("GDN_QA_RAW", target, hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)
    if not cpu_check:
        summary = {
            "gpu": metadata["gpu"],
            "cuda": metadata["cuda"],
            "torch": metadata["torch"],
            "triton": metadata["triton"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "input_sha256": metadata["input_sha256"],
            "seed": 42,
            "T": 128,
            "failed": failed,
            "columns": "dtype B then for prepare,mixer,reader: median_us(torch,v1,v2), torch_over_v2(median,lo,hi), max_abs_v2",
            "rows": [short_row(r) for r in rows],
        }
        print(
            "GDN_QA_JSON " + json.dumps(summary, separators=(",", ":"), allow_nan=False), flush=True
        )
    if failed:
        raise RuntimeError(f"{failed}/4 checks failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--payload", type=Path, default=Path(__file__).with_name("payload.npz"))
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    run(args.payload, args.out, args.cpu_check)

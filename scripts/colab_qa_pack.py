"""Create a one-cell CUDA test with the trained reader and real CPU E5 inputs."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from experiments.colab.benchmark import FILES, REVISION, download
from experiments.colab.qa_gpu import load_payload
from scripts.colab_pack import PYTHON, ROOT, sources
from src.effdl.features import inputs
from src.experiment.data import SOURCES
from src.experiment.encoder import Encoder

TREC = ROOT / "results/xquad_primary_full.trec.gz"
WEIGHTS = ROOT / "results/effdl/gated_deltanet_42.safetensors"
QA_SOURCE = "experiments/colab/qa_gpu.py"


def texts(name, fetch=False):
    path = ROOT / f".cache/rus-xquad/{name}.jsonl"
    if fetch and not path.exists():
        return download(name)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name][0]:
        raise ValueError(f"{name} checksum mismatch")
    return {r["_id"]: r["text"] for r in map(json.loads, raw.splitlines())}


def select(lines, corpus):
    pairs = []
    seen = set()
    for line in lines:
        query, _, document, rank, _, _ = line.split()
        if rank != "1" or document in seen or len(corpus[document].split()) < 128:
            continue
        seen.add(document)
        pairs.append((query, document))
        if len(pairs) == 5:
            break
    if len({q for q, _ in pairs}) != 5:
        raise ValueError("Five distinct top-one results required")
    return pairs


def payload(fetch=False):
    torch.set_num_threads(2)
    corpus, questions = texts("corpus", fetch), texts("queries", fetch)
    with gzip.open(TREC, "rt", encoding="utf-8") as lines:
        pairs = select(lines, corpus)
    x, bounds = inputs(
        Encoder("cpu"), [questions[q] for q, _ in pairs], [corpus[d] for _, d in pairs], 128
    )
    state = load_file(str(WEIGHTS), device="cpu")
    manifest = {
        "trained": True,
        "checkpoint": WEIGHTS.name,
        "seed": 42,
        "checkpoint_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "run": TREC.name,
        "run_sha256": hashlib.sha256(TREC.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "input_shape": x.shape,
        "valid_words": (bounds[..., 1] > 0).sum(1).tolist(),
        "pairs": pairs,
        "revision": REVISION,
        "e5": SOURCES["e5"],
        "e5_device": "cpu",
        "source_sha256": {
            k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest()
            for k in (*PYTHON, QA_SOURCE, "src/effdl/features.py")
        },
    }
    out = io.BytesIO()
    np.savez(
        out,
        inputs=x,
        manifest=json.dumps(manifest, sort_keys=True),
        **{"w." + k: v.numpy() for k, v in state.items()},
    )
    out.seek(0)
    model, restored, _ = load_payload(out)
    np.testing.assert_array_equal(x, restored.numpy())
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, state[name])
    print(json.dumps(manifest, ensure_ascii=False))
    return out.getvalue()


CELL = '''"""GPU only. Trained SberQuAD GDN and frozen E5 features on five rus-XQuAD pairs."""
import base64
import hashlib
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

BUNDLE = """
__DATA__
"""


def launch_qa_gpu(cpu_check=False):
    raw = base64.b64decode(BUNDLE)
    if hashlib.sha256(raw).hexdigest() != "__SHA__":
        raise ValueError("Incomplete cell. Check the clipboard.")
    filename = "gdn_qa_cpu.json" if cpu_check else "gdn_qa_raw.json"
    dest = Path.cwd() / filename
    with tempfile.TemporaryDirectory(prefix="qa_gdn_") as folder:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            archive.extractall(folder)
        args = [sys.executable, "-B", "-u", "-m", "experiments.colab.qa_gpu", "--out", str(dest)]
        if cpu_check:
            args.append("--cpu-check")
        with subprocess.Popen(
            args, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError("See GDN_QA_ERROR or the diagnostic above.")


launch_qa_gpu()
'''


def pack(data):
    raw = io.BytesIO()
    files = sources()
    files[QA_SOURCE] = (ROOT / QA_SOURCE).read_text()
    with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        for name, source in files.items():
            archive.writestr(zipfile.ZipInfo(name), source, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(
            zipfile.ZipInfo("experiments/colab/payload.npz"),
            data,
            compress_type=zipfile.ZIP_DEFLATED,
        )
    blob = base64.b64encode(raw.getvalue()).decode()
    wrapped = "\n".join(blob[i : i + 1000] for i in range(0, len(blob), 1000))
    return CELL.replace("__SHA__", hashlib.sha256(raw.getvalue()).hexdigest()).replace(
        "__DATA__", wrapped
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--fetch-text",
        action="store_true",
        help="Fetch missing corpus and queries only. E5 must already be present.",
    )
    args = parser.parse_args()
    if ROOT in args.out.resolve().parents:
        parser.error("Use a location outside the repository for the weight-bearing cell")
    cell = pack(payload(args.fetch_text))
    args.out.write_text(cell, encoding="utf-8")
    print(args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

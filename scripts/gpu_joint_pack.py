"""Generate one short follow-up cell. The two existing Colab bundles must be loaded."""

import argparse
import ast
import base64
import gzip
import hashlib
import inspect
import io
import json
import zipfile
from pathlib import Path

from src.effdl.features import WIDTH, boundaries, inputs
from src.effdl.train import SPAN, select
from src.experiment.metrics import normalize

ARCHIVED_QA = "ce43dd0f78033d4ecaab0fc668634f3542e41cbcc48b49c7e19e35500932d944"

CELL = '''"""E5 + trained GDN + Qwen3-0.6B, single warm queries. Downloads two public models."""
import base64, gzip, hashlib, io, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

def run_gpu_joint(bundle, sources):
    if not bundle or not sources:
        raise RuntimeError("Run trained QA and scan cells first")
    raw=base64.b64decode(bundle)
    scan=gzip.decompress(base64.b64decode(sources))
    if hashlib.sha256(raw).hexdigest()!="__QA_DIGEST__":
        raise RuntimeError("BUNDLE must be the trained QA cell")
    if hashlib.sha256(scan).hexdigest()!="8f4942d8dbe7e32ed7295b33ee21be7d0670ad8b40a7d6a0a81df60d8e3cbc5a":
        raise RuntimeError("Unexpected SCAN_SOURCES")
    with tempfile.TemporaryDirectory(prefix="joint_") as folder:
        root=Path(folder)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            archive.extractall(root)
        for name,source in json.loads(scan).items():
            (root/name).write_text(source)
        extra=gzip.decompress(base64.b64decode("""__CODE__"""))
        for name,source in json.loads(extra).items():
            (root/"experiments/colab"/name).write_text(source)
        subprocess.run([sys.executable,"-u","-B","-m","experiments.colab.joint","/content/gpu_joint.json"],
                       cwd=folder,check=True)
run_gpu_joint(globals().get("BUNDLE"),globals().get("SCAN_SOURCES"))
'''


def source():
    head = f"import re, unicodedata, numpy as np, torch\nWIDTH={WIDTH}\nSPAN={SPAN}\n"
    return head + "\n\n".join(
        inspect.getsource(fn) for fn in (normalize, boundaries, inputs, select)
    )


def rebuilt_digest(qa):
    """Bind the cell to the locally recreated archive, which can vary across CPUs."""
    from safetensors.torch import load_file

    from scripts import colab_qa_pack

    raw = base64.b64decode(
        next(
            ast.literal_eval(node.value)
            for node in ast.parse(qa).body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "BUNDLE"
        )
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        data = archive.read("experiments/colab/payload.npz")
    if colab_qa_pack.pack(data) != qa:
        raise ValueError("Unexpected QA sources or checksum")
    model, _, manifest = colab_qa_pack.load_payload(io.BytesIO(data))
    path = colab_qa_pack.WEIGHTS
    weights = load_file(path)
    if manifest["checkpoint_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest() or any(
        not weights[key].equal(value) for key, value in model.state_dict().items()
    ):
        raise ValueError("Unexpected QA weights")
    return hashlib.sha256(raw).hexdigest()


def cell(qa=None):
    files = {
        "joint_features.py": source(),
        "joint.py": Path(__file__).with_name("gpu_joint.py").read_text(),
    }
    data = base64.b64encode(gzip.compress(json.dumps(files).encode(), mtime=0)).decode()
    digest = ARCHIVED_QA if qa is None else rebuilt_digest(qa)
    return CELL.replace("__QA_DIGEST__", digest).replace(
        "__CODE__", "\n".join(data[i : i + 1000] for i in range(0, len(data), 1000))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qa", type=Path, help="Local cell built by scripts.colab_qa_pack")
    args = parser.parse_args()
    args.out.write_text(cell(args.qa.read_text() if args.qa else None))
    print(args.out, args.out.stat().st_size)

"""Generate one short follow-up cell. The two existing Colab bundles must be loaded."""

import argparse
import base64
import gzip
import inspect
import json
from pathlib import Path

from src.effdl.features import WIDTH, boundaries, inputs
from src.effdl.train import SPAN, select
from src.experiment.metrics import normalize

CELL = '''"""E5 + trained GDN + Qwen3-0.6B, single warm queries. Downloads two public models."""
import base64, gzip, hashlib, io, json, subprocess, sys, tempfile, zipfile
from pathlib import Path

def run_gpu_joint(bundle, sources):
    if not bundle or not sources:
        raise RuntimeError("Run trained QA and scan cells first")
    raw=base64.b64decode(bundle)
    scan=gzip.decompress(base64.b64decode(sources))
    if hashlib.sha256(raw).hexdigest()!="ce43dd0f78033d4ecaab0fc668634f3542e41cbcc48b49c7e19e35500932d944":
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


def cell():
    files = {
        "joint_features.py": source(),
        "joint.py": Path(__file__).with_name("gpu_joint.py").read_text(),
    }
    data = base64.b64encode(gzip.compress(json.dumps(files).encode(), mtime=0)).decode()
    return CELL.replace(
        "__CODE__", "\n".join(data[i : i + 1000] for i in range(0, len(data), 1000))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(cell())
    print(args.out, args.out.stat().st_size)

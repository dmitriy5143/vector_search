"""Generate a small follow-up cell. The trained reader stays in the preceding cell."""

import base64
import gzip
import hashlib
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/colab/scan_cell.py"
FILES = ("experiments/colab/gdn_scan.py", "experiments/colab/scan_kernel.py")
CELL = '''"""Run after the trained QA cell. BUNDLE is the preceding cell's existing variable."""

import base64
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SCAN_SOURCES = """
__DATA__
"""


def launch_scan(bundle, cpu_check=False):
    if not bundle:
        raise RuntimeError("Run the trained qa_gpu_cell.py cell first")
    archive_data = base64.b64decode(bundle)
    if not zipfile.is_zipfile(io.BytesIO(archive_data)):
        raise ValueError("BUNDLE must come from the trained QA cell, not the shape sweep")
    src = gzip.decompress(base64.b64decode(SCAN_SOURCES))
    if (
        hashlib.sha256(src).hexdigest()
        != "__SHA__"
    ):
        raise ValueError("Incomplete scan cell")
    filename = "gdn_scan_cpu.json" if cpu_check else "gdn_scan_raw.json"
    target = Path.cwd() / filename
    with tempfile.TemporaryDirectory(prefix="gdn_scan_") as folder:
        root = Path(folder)
        with zipfile.ZipFile(io.BytesIO(archive_data)) as z:
            if "experiments/colab/payload.npz" not in z.namelist():
                raise RuntimeError("No frozen QA payload found in BUNDLE")
            z.extractall(root)
        for name, source in json.loads(src).items():
            (root / name).write_bytes(source.encode("utf-8"))
        args = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "experiments.colab.gdn_scan",
            "--out",
            str(target),
        ]
        if cpu_check:
            args.append("--cpu-check")
        with subprocess.Popen(
            args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError("Scan failed. See the diagnostic above.")


launch_scan(globals().get("BUNDLE"))
'''


def generate():
    data = json.dumps({k: (ROOT / k).read_text() for k in FILES}, sort_keys=True).encode()
    encoded = base64.b64encode(gzip.compress(data, mtime=0)).decode()
    return CELL.replace("__SHA__", hashlib.sha256(data).hexdigest()).replace(
        "__DATA__", textwrap.fill(encoded, 96)
    )


if __name__ == "__main__":
    OUT.write_text(generate())
    print(OUT, OUT.stat().st_size)

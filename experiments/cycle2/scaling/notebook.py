"""Generate a self-contained Colab GPU run or import its final JSON reply."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from .run import ROOT, digest, save_json, summarize

MEMORY = ROOT.parents[2] / "src/effdl/associative.py"
MARKER = "SCALING_CUDA="


def notebook():
    cells = []

    def add(source, markdown=False):
        cell = {
            "id": f"scaling{len(cells)}",
            "cell_type": "markdown" if markdown else "code",
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if not markdown:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        "# Как меняется стоимость чтения и записи при росте истории\n\n"
        "Измеряем PyTorch в режиме eager на GPU. Используем 16–1 024 пары ключей и значений, "
        "две головы ширины 16, FP32 и пакет из одного потока. Для каждого метода сравниваем "
        "логиты с CPU. Код и обученные веса включены. Вся работа идёт во временной папке. "
        "Последняя ячейка выводит JSON семи замеров после двух прогревов.",
        True,
    )
    add("""import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

assert torch.cuda.is_available(), "Требуется ускоритель GPU"
workdir = Path(tempfile.mkdtemp(prefix="ods_scaling_"))
os.chdir(workdir)
(workdir / "src/effdl").mkdir(parents=True)
for path in ("src/__init__.py", "src/effdl/__init__.py"):
    Path(path).touch()
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)""")
    for path in (MEMORY, ROOT / "run.py"):
        target = "src/effdl/associative.py" if path == MEMORY else "run.py"
        add(f"%%writefile {target}\n" + path.read_text())
    encoded = base64.b64encode((ROOT / "weights.npz").read_bytes()).decode()
    expected = {
        "src/effdl/associative.py": digest(MEMORY),
        "run.py": digest(ROOT / "run.py"),
        "weights.npz": digest(ROOT / "weights.npz"),
    }
    add(
        'Path("weights.npz").write_bytes(\n    base64.b64decode(\n'
        + "".join(f'        "{encoded[i : i + 100]}"\n' for i in range(0, len(encoded), 100))
        + "    )\n)\nchecks = {\n"
        + "".join(f'    "{name}": "{value}",\n' for name, value in expected.items())
        + "}\n"
        + """for path, expected in checks.items():
    raw = Path(path).read_bytes()
    if path.endswith(".py"):
        raw = raw.rstrip(b"\\r\\n") + b"\\n"
        Path(path).write_bytes(raw)
    assert hashlib.sha256(raw).hexdigest() == expected, path
print("Исходники и веса проверены")"""
    )
    add("""subprocess.run([sys.executable, "-u", "run.py", "--timing-only", "--device", "cuda"], check=True)
result = json.loads(Path("cuda.json").read_text())
print("SCALING_CUDA=" + json.dumps(result, separators=(",", ":"), allow_nan=False))""")
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
        },
        "cells": cells,
    }


def extract(path):
    raw = path.read_text()
    if path.suffix == ".ipynb":
        outputs = json.loads(raw)["cells"][-1]["outputs"]
        raw = "".join("".join(o.get("text", [])) for o in outputs)
    if MARKER in raw:
        raw = raw.rsplit(MARKER, 1)[-1]
    result = json.JSONDecoder().raw_decode(raw.strip())[0]
    for key, source in (
        ("algorithm_sha256", ROOT / "run.py"),
        ("delta_sha256", MEMORY),
        ("weights_sha256", ROOT / "weights.npz"),
    ):
        if result[key] != digest(source):
            raise ValueError(f"{key} mismatch")
    if result["device"] != "cuda" or not result["cuda"]:
        raise ValueError("Expected a GPU log")
    summary = summarize(result)
    save_json(ROOT / "cuda.json", result)
    save_json(ROOT / "cuda_summary.json", summary)
    return len(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    opt = parser.parse_args()
    if opt.extract:
        print(extract(opt.extract), "GPU cases imported")
    else:
        dest = ROOT / "scaling_gpu.ipynb"
        dest.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n")
        print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())

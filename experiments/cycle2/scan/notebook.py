"""Generate the portable CUDA notebook or validate and extract the executed copy."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

from . import measure

ROOT = measure.HERE
REPO = ROOT.parents[2]
NB = ROOT / "GDN2_scan.ipynb"
MARK = "GDN2_SCAN="


def notebook():
    sources = []

    def add(text, kind="code"):
        cell = {
            "id": f"scan{len(sources)}",
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        sources.append(cell)

    add(
        "# GDN-2. Последовательность известных записей на Tesla T4\n\n"
        "Проверяем совпадение матриц и решений. Измеряем сканирование и полный проход от готовых ключей и значений до чтения 16 запросов. "
        "Используйте среду с GPU. Веса и исходники уже включены, код работает во временном каталоге.",
        "markdown",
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

assert torch.cuda.is_available(), "Для эксперимента нужна среда с GPU"
os.chdir(tempfile.mkdtemp(prefix="gdn2_scan_"))
for folder in (
    "src",
    "src/effdl",
    "experiments",
    "experiments/cycle2",
    "experiments/cycle2/scaling",
    "experiments/cycle2/scan",
):
    Path(folder).mkdir()
    (Path(folder) / "__init__.py").touch()
print(torch.cuda.get_device_name(), torch.__version__)""")
    files = [
        REPO / "src/effdl/associative.py",
        measure.base.ROOT / "run.py",
        ROOT / "measure.py",
        measure.base.ROOT / "weights.npz",
    ]
    checks = {}
    for path in files:
        dest = path.relative_to(REPO).as_posix()
        checks[dest] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix == ".py":
            add(f"%%writefile {dest}\n" + path.read_text())
    weights = base64.b64encode(files[-1].read_bytes()).decode()
    add(
        "weights = base64.b64decode(\n"
        + "".join(f'    "{weights[i : i + 100]}"\n' for i in range(0, len(weights), 100))
        + ')\nPath("experiments/cycle2/scaling/weights.npz").write_bytes(weights)\nchecks = '
        + json.dumps(checks, indent=4).replace("\n}", ",\n}")
        + """
for filename, expected in checks.items():
    path = Path(filename)
    data = path.read_bytes()
    if path.suffix == ".py":
        data = data.rstrip(b"\\r\\n") + b"\\n"
        path.write_bytes(data)
    assert hashlib.sha256(data).hexdigest() == expected, filename
print("Исходники и веса проверены")"""
    )
    add("""subprocess.run(
    [sys.executable, "-u", "-m", "experiments.cycle2.scan.measure", "--device", "cuda"],
    check=True,
)
result = json.loads(Path("experiments/cycle2/scan/cuda.json").read_text())
print("GDN2_SCAN=" + json.dumps(result, separators=(",", ":"), allow_nan=False))""")
    return {
        "cells": sources,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def check(data):
    if data["sha256"] != measure.hashes():
        raise ValueError("Source or weights changed")
    if (
        data["environment"]["device"] != "cuda"
        or data["repetitions"] != measure.REPEATS
        or data["inner"] != dict(zip(measure.NAMES, measure.INNER, strict=True))
    ):
        raise ValueError("Protocol changed")
    cpu = json.loads((ROOT / "cpu.json").read_text())
    if cpu["sha256"] != data["sha256"] or cpu["environment"]["device"] != "cpu":
        raise ValueError("CPU sources")
    result = measure.summary(data["rows"])
    for row, ref in zip(result, cpu["rows"], strict=True):
        if any(row[k] != ref[k] for k in ("batch", "mode", "length")):
            raise ValueError("CPU verification grid")
        for r in (row, ref):
            c = r["check"]
            if c["flips"] != 0 or not all(
                math.isfinite(c[k]) and 0 <= c[k] <= 1e-4 for k in ("state_max", "logits_max")
            ):
                raise ValueError("State or decision mismatch")
        a, b, v = row["check"]["correct"]
        if a != b or not all(0 <= x <= row["check"]["queries"] for x in (a, b, v)):
            raise ValueError("Invalid accuracy")
        peaks = row["peak_extra_bytes"]
        if set(peaks) != set(measure.NAMES) or not all(
            type(v) is int and v >= 0 for v in peaks.values()
        ):
            raise ValueError("Invalid memory measurements")
    return result


def extract(path):
    nb = json.loads(path.read_text())
    code = nb["cells"][-1]
    text = "".join("".join(o.get("text", [])) for o in code["outputs"])
    if MARK not in text:
        raise ValueError("No complete output")
    data = json.JSONDecoder().raw_decode(text.rsplit(MARK, 1)[-1].strip())[0]
    table = check(data)
    for name, value in (("cuda.json", data), ("summary.json", table)):
        (ROOT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(data["environment"], len(table), "configurations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path)
    p.add_argument("--build", action="store_true")
    args = p.parse_args()
    if args.build:
        NB.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n")
    elif args.extract:
        extract(args.extract)
    else:
        if json.loads(NB.read_text()) != notebook():
            raise ValueError("Notebook does not match local sources")
        data = json.loads((ROOT / "cuda.json").read_text())
        if check(data) != json.loads((ROOT / "summary.json").read_text()):
            raise ValueError("Check summary")
        print("CUDA notebook, weights, measurements and summary match")

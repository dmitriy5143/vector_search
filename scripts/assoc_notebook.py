"""Build a self-contained selector benchmark. No pickle, source documents or network."""

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from scripts.assoc_fit import ARCHS, OUT, dataset, select_weights, transform

BOOK = Path("output/associative_gpu.ipynb")


def pack_rows():
    payload = {}
    for task in ("multiq", "musique"):
        _, dev, fold = dataset(task, "online")
        root = OUT / "online"
        state = load_file(root / f"{task}.safetensors")
        norm = select_weights(state, "fold0.norm.")
        idx = np.flatnonzero(fold == 0)[:32]
        for key, a in zip(("x", "edges", "valid"), transform(dev, idx, norm, "cpu"), strict=True):
            payload[task + "." + key] = a.numpy()
        for key, v in select_weights(state, "fold0.").items():
            if not key.startswith("norm."):
                payload[task + "." + key] = v.numpy()
        with np.load(root / f"{task}.npz") as archive:
            for arch in ARCHS:
                payload[f"{task}.reference.{arch}"] = archive[arch][-1, idx]
    f = io.BytesIO()
    np.savez_compressed(f, **payload)
    return f.getvalue()


def notebook():
    payload = pack_rows()
    cells = []

    def add(text, kind="code", hidden=False):
        meta = {"jupyter": {"source_hidden": True}, "collapsed": True} if hidden else {}
        cell = {
            "cell_type": kind,
            "id": "evidence-" + str(len(cells)),
            "source": text.strip().splitlines(True),
            "metadata": meta,
        }
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add(
        """# Ассоциативная память · GDN и GDN-2
Выберите среду с NVIDIA в Jupyter или Colab и выполните ячейки сверху вниз. Нужны PyTorch, NumPy и Triton. Доступ к сети и облачному диску не требуется. На CPU и Apple Silicon выполняется только проверка PyTorch и замер отбора.

**Две разные величины.** Сначала измеряется запись в матрицу FP32 из двух голов по 16 × 16. Затем измеряется весь выбор пяти документов с общими решениями трёх моделей. Поиск кандидатов, E5, BGE и Qwen в замер не входят.

Использованы первые 32 примера нулевой отложенной части MultiQ и первые 32 примера MuSiQue из проверочной выборки. Веса соответствуют обучению на собственных историях с общим набором признаков. Встроены только числовые признаки, маски допустимых документов, эталонные для сверки ранги моделей и веса. Исходных статей и ответов нет. Данные не отправляются за пределы среды выполнения.""",
        "markdown",
    )
    add("""from pathlib import Path
import base64, hashlib, io, json, tempfile, importlib.util, sys
import numpy as np
import torch

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.set_num_threads(4)
work = Path(tempfile.mkdtemp(prefix="assoc_run_"))

def module(name, source):
    name = "evidence_" + name
    file = work / (name + ".py")
    file.write_text(source)
    spec = importlib.util.spec_from_file_location(name, file)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj

print(device, torch.__version__)""")
    for name, path in (
        ("selector", "src/effdl/associative.py"),
        ("step", "scripts/assoc_triton.py"),
        ("bench", "scripts/assoc_speed.py"),
    ):
        add(f"{name} = module(\"{name}\", r'''\n" + Path(path).read_text() + "\n''')", hidden=True)
    add("### Проверка архива\nЧисловые массивы NPZ загружаются с отключённым pickle.", "markdown")
    add(
        'blob = base64.b64decode("""\n'
        + base64.encodebytes(payload).decode()
        + '""")\n'
        + f'assert hashlib.sha256(blob).hexdigest() == "{hashlib.sha256(payload).hexdigest()}"\n'
        + 'with np.load(io.BytesIO(blob), allow_pickle=False) as archive:\n    pack = dict(archive)\nprint(pack["multiq.x"].shape, pack["musique.x"].shape)',
        hidden=True,
    )
    add(
        """### 1. Обновление матрицы
Входные коэффициенты уже вычислены. Для обычного GDN используется один канал коэффициентов на голову, для GDN-2 — 16. Перед измерениями выполняется проверка пяти последовательных обновлений. Время CUDA Events показано в микросекундах на запись. Прогрев и компиляция исключены, порядок вариантов чередуется.""",
        "markdown",
    )
    add("""results = {"kernel": None}
if device == "cuda":
    results["kernel"] = step.run_kernel_benchmark()
    for r in results["kernel"]["rows"]:
        print(r["batch"], r["gate_channels"], *(round(r[m]["median_paired_speedup"],3) for m in ("eager","graph")))
else:
    print("Ядро Triton пропущено. Требуется NVIDIA CUDA.")""")
    add(
        """### 2. Отбор из 50 и 20 кандидатов
Замер охватывает кодирование числовых признаков, чтение состояния, графовые признаки, четыре обновления и пять решений. На CUDA отдельно проверяются совпадение всех выбираемых документов и близость логитов PyTorch и Triton. Интервалы в миллисекундах включают синхронизацию устройства. Отдельно показано число расхождений с исходным запуском на MPS. Компиляция и создание CUDA Graph не входят в интервалы.""",
        "markdown",
    )
    add("""if device == "cuda":
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        results["selection"] = bench.run(selector,step,pack,device)
else:
    results["selection"] = bench.run(selector,step,pack,device)

for row in results["selection"]["rows"]:
    if "triton" in row["eager"]:
        print(row["task"],row["arch"],row["batch"],"eager / graph",*(round(row[mode]["paired_speedup"],3) for mode in ("eager","graph")))""")
    add(
        """### 3. Сохранение измерений
Файл JSON содержит исходные времена, медианы, 95-е процентили и информацию об устройстве. Для повторного запуска используйте новый каталог или другое имя файла.""",
        "markdown",
    )
    add("""destination = Path("assoc_benchmark_" + device + ".json")
destination.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\\n")
print(destination.resolve())""")
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


if __name__ == "__main__":
    BOOK.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n")

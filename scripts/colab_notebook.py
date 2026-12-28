"""Create a stand-alone GPU notebook from the self-contained experiment cells."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = """# Gated DeltaNet на коротких последовательностях
**rus-XQuAD · ODS NLP · Дмитрий Станиславчук-Абовский**

Исследуем, сколько даёт слияние нормировки Q, K и вычисления β. Сравниваем обычные операции PyTorch, Triton v1 с копированием и Triton v2 с прямым чтением срезов. Для запуска выберите GPU и выполните все ячейки. Подключать Google Drive к виртуальной машине не нужно.

- Данные — [rus-XQuAD](https://huggingface.co/datasets/kaengreg/rus-xquad). Скрипт проверяет контрольные суммы двух файлов без меток.
- [Исходное ядро](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/experiments/gdn_prep/kernel.py) входит в ноутбук. Установка сторонних ядер не требуется.
- Пять прогревов, 30 парных измерений CUDA Events, чередование порядка. Каждая точка усредняет 20 вызовов для подготовки и 2 для читателя. Интервал — 2 000 бутстрэп-выборок по повторам.
- Отношение PyTorch к Triton выше единицы означает ускорение. Небольшой выигрыш одного ядра может исчезнуть в полном прямом проходе. В измерениях нет генерации Qwen и вычисления E5."""
ENV = """import torch, triton
assert torch.cuda.is_available(), 'Выберите GPU в меню «Среда выполнения»'
print(torch.cuda.get_device_name(), '· PyTorch', torch.__version__, '· CUDA',torch.version.cuda, '· Triton', triton.__version__)"""
GRID = """## 1. Влияние длины и размера пакета

Сравниваем одинаковые формы входов при длине 32, 64, 128 и 256. Берём текст вопроса и пяти абзацев. Для этого опыта признаки моделируются детерминированно по токенам, веса случайные. Проверяется время и численная погрешность. Задачи поиска и извлечения цитат требуют отдельной оценки с обученными весами."""
TABLE = """import json, pandas as pd
from pathlib import Path
run = json.loads(Path("gdn_colab_raw.json").read_text())
rows = []
for r in run["rows"]:
    if "error" in r:
        print(r["error"])
        continue
    for part in ["prepare", "reader"]:
        d = r[part]
        ratios = d["paired_over_v2_median_ci95"]["torch"]
        rows.append({"Этап":part,"Точность":r["dtype"],"B":r["batch"],"T":r["length"],
                     **d["median_us"],"Ускорение":ratios[0],"ДИ низ":ratios[1],"ДИ верх":ratios[2]})
df = pd.DataFrame(rows)
print("Медианы в микросекундах. Сопоставляйте варианты в пределах одной строки.")
for stage in ("prepare","reader"):
    display(df[df["Этап"]==stage].dropna(axis=1).round(3).reset_index(drop=True))"""
QA = """## 2. Обученный читатель на настоящих признаках E5

Один читатель SberQuAD с инициализацией 42 получает готовые признаки пяти пар из rus-XQuAD. В ячейку упакованы данные и веса. Компиляция и создание входов исключены из замера. Расхождение в логитах проверяется до измерений. По этим пяти примерам нельзя судить о качестве поиска на всей выборке."""
ARCHIVE = """# Сохраняем исходные ряды для независимой проверки вместе с выходом ноутбука.
import gzip, base64, json, hashlib
from pathlib import Path
from IPython.display import display, HTML
for p in sorted(Path(".").glob("gdn*json")):
    if p.name not in ("gdn_colab_raw.json","gdn_qa_raw.json","gdn_colab_qa.json","gdn_qa_gpu.json"):
        continue
    raw=p.read_bytes()
    payload=base64.b64encode(gzip.compress(raw,mtime=0)).decode()
    display(HTML(f"<details><summary>{p.name} · SHA-256 {hashlib.sha256(raw).hexdigest()}</summary><pre>{payload}</pre></details>"))"""


SCAN = """## 3. Обновление памяти в одном ядре Triton

Проверяем ещё одну оптимизацию на тех же весах и пяти парах. Вариант native использует исходный PyTorch. Packed объединяет проекции. Scan дополнительно вычисляет свёртку, нормировку и обновление состояния внутри одного ядра для FP32 и длины 128. Сравнение проводится отдельно для обычного исполнения и CUDA Graph. Для этой ячейки нужна переменная BUNDLE из раздела 2."""
SCAN_CODE = """
import pandas as pd
from IPython.display import display, HTML
import gzip, hashlib, base64
p=Path('gdn_scan_raw.json')
raw=p.read_bytes()
payload=base64.b64encode(gzip.compress(raw,mtime=0)).decode()
display(HTML(f"<details><summary>{p.name} · SHA-256 {hashlib.sha256(raw).hexdigest()}</summary><pre>{payload}</pre></details>"))
rows=[{'Режим':r['mode'],'B':r['batch'],'Этап':key,**r[key]["median_us"]} for r in json.loads(raw)["rows"] for key in ("reader","mixer") if key in r]
print("Медианы в микросекундах. Сопоставляйте варианты в пределах одной строки.")
display(pd.DataFrame(rows).round(2))
"""


def scan_cells():
    code = (ROOT / "experiments/colab/scan_cell.py").read_text()
    return [
        cell("scan-notes", SCAN),
        cell(
            "kernel-scan",
            "#@title Измерить скорость обработки 128 слов в FP32\n" + code + "\n" + SCAN_CODE,
            True,
            True,
        ),
    ]


def cell(name, text, code=False, hide=False):
    meta = {"id": name}
    item = {
        "cell_type": "code" if code else "markdown",
        "metadata": meta,
        "source": text.strip().splitlines(True),
    }
    if code:
        item.update(outputs=[], execution_count=None)
        if hide:
            meta["cellView"] = "form"
    return item


def notebook(extra=None):
    raw = (ROOT / "experiments/colab/colab_cell.py").read_text()
    cells = [
        cell("intro", HEADER),
        cell("runtime", ENV, True),
        cell("grid-notes", GRID),
        cell("bench", "#@title Запустить все 16 конфигураций на GPU\n" + raw, True, True),
        cell("results", TABLE, True),
    ]
    if extra:
        cells.extend(
            [
                cell("qa-notes", QA),
                cell(
                    "qa",
                    "#@title Сравнить реализации обученного читателя GDN\n" + extra.read_text(),
                    True,
                    True,
                ),
            ]
        )
    cells.append(cell("samples", ARCHIVE, True))
    if extra:
        cells.extend(scan_cells())
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), c["metadata"]["id"], "exec")
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--qa", type=Path)
    p.add_argument("--output", type=Path, default=Path("output/gdn_colab.ipynb"))
    a = p.parse_args()
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(notebook(a.qa), ensure_ascii=False, indent=1) + "\n")

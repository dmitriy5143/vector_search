"""Build the Colab experiments and verify their embedded raw timing archives."""

import argparse
import base64
import gzip
import hashlib
import json
import re
from pathlib import Path

from scripts.colab_notebook import cell

NOTES = """## 4. Обучаемая матрица и графовое управление GDN-2

Здесь модели последовательно выбирают документы. Вначале измеряем одну запись в матрицу, затем весь выбор пяти документов MultiQ или восьми посылок ProofWriter. Сравниваем одинаковые веса и входы. Измеряем отдельно обычный запуск и повтор CUDA Graph. Входы и веса встроены, исходные тексты отсутствуют. Для MultiQ первые 16 вопросов блока 0 повторяются дважды при B=32. Для ProofWriter используем 32 вопроса dev. Для каждого выбора усредняем оценки трёх инициализаций до принятия решения. В базовом внимании нет обновления GDN, для него приведено время PyTorch.

Сверяем каждое выбранное положение и все логиты. Печатаются микросекунды на обновление или миллисекунды на весь пакет и парное ускорение. Время подготовки признаков и вызовы языковой модели сюда не входят. Сырые значения сохранены в свёрнутых блоках со ссылкой на контрольную сумму."""
SAVE = """
from IPython.display import HTML, display
def archive_measurement(file):
    raw=Path(file).read_bytes()
    payload=base64.b64encode(gzip.compress(raw,mtime=0)).decode()
    display(HTML(f"<details><summary>{Path(file).name} · SHA-256 {hashlib.sha256(raw).hexdigest()}</summary><pre>{payload}</pre></details>"))
archive_measurement('/content/final_graph.json')
"""


OVERVIEW = """# Что ускоряет Triton в поиске ответа
**ODS NLP · Дмитрий Станиславчук-Абовский · rus-XQuAD, MultiQ и ProofWriter**

В разделах 1–3 сравниваем подготовку входов и полную рекурсию Gated DeltaNet. В разделе 4 заменяем обновление памяти в обученном селекторе GDN-2. В разделе 5 запускаем E5, GDN и Qwen3-0.6B на одной T4. В каждой паре меняется только реализация вычислений. Значение выше единицы означает ускорение.

### Результаты сохранённого запуска 30 декабря 2026 г.

| Уровень | Условия | Медиана парных ускорений |
|:--|:--|--:|
| Читатель GDN на готовых входах | 5 пар по 128 слов, eager | 5,689× |
| Тот же читатель | CUDA Graph | 2,303× |
| Обновление матрицы GDN-2 | 1 вопрос, CUDA Graph | 10,260× |
| Весь графовый селектор GDN-2 | MultiQ, 5 из 50, CUDA Graph, 1 вопрос | 1,105× |
| Весь графовый селектор GDN-2 | ProofWriter, 8 из 25 позиций с маской, CUDA Graph, 1 вопрос | 1,183× |
| Читатель внутри запроса | 128 новых вопросов, синхронизация CUDA | 4,690× |
| **Весь запрос от E5 до Qwen3-0.6B** | **128 пар, 12 токенов ответа** | **1,013× [0,998, 1,028]** |

Цитаты, запросы к Qwen и сгенерированные ответы совпали во всех 128 парах. На генерацию пришлось 91,5% суммарного времени исходной реализации. Для всего запроса интервал включает единицу. Сравнение большого каскада с BGE и Qwen3.6-27B выполнено отдельно на Mac.

### Повторение
Выберите среду Python с GPU и выполняйте ячейки сверху вниз в одном сеансе. Подключать Google Drive к виртуальной машине не нужно. Раздел 5 загружает две открытые модели во временное хранилище Colab. Сводка выше описывает сохранённый запуск. При повторении смотрите текущие результаты под ячейками.

"""


def prepare_delivery(nb):
    """Keep the original code and outputs. Remove session metadata from the shared copy."""
    intro = nb["cells"][0]
    if nb["cells"][-1]["metadata"]["id"] != "long-joint":
        raise ValueError("Missing complete paired experiment")
    references = [s for s in intro["source"] if s.startswith(("- Данные", "- [Исходное ядро]"))]
    intro["source"] = OVERVIEW.splitlines(keepends=True) + references
    for c in nb["cells"]:
        for key in ("executionInfo", "outputId", "colab"):
            c["metadata"].pop(key, None)
        for out in c.get("outputs", []):
            if "metadata" in out:
                out["metadata"] = {}
    nb["metadata"]["colab"].pop("provenance", None)
    return nb


def extend(nb, script):
    ids = [c["metadata"]["id"] for c in nb["cells"]]
    if ids != [
        "intro",
        "runtime",
        "grid-notes",
        "bench",
        "results",
        "qa-notes",
        "qa",
        "samples",
        "scan-notes",
        "kernel-scan",
    ]:
        raise ValueError(ids)
    head = nb["cells"][0]
    head["source"][0] = "# Поиск и ассоциативная память · Gated DeltaNet и GDN-2 на GPU\n"
    nb["cells"][2]["metadata"]["heading_collapsed"] = True
    nb["cells"][4]["metadata"]["collapsed"] = True
    if not nb["cells"][9].get("outputs"):
        nb["cells"][9]["outputs"] = []
        nb["cells"][9]["metadata"] = {"id": "kernel-scan", "cellView": "form"}
    graph = "#@title Сравнить запись матрицы и выбор документов на GPU\n" + script + "\n" + SAVE
    nb["cells"] += [cell("selector-note", NOTES), cell("selector-final", graph, True, True)]
    return nb


JOINT = """## 5. Какую часть времени всего запроса экономит одно ядро

Диагностический маршрут на T4. Требуются ячейки разделов 2 и 3. Загрузка публичных весов multilingual-e5-small и Qwen3-0.6B выполняется во временную файловую систему Colab. Индекс 240 абзацев строится один раз. После двух прогревов выполняются 16 пар AB/BA. Каждая ветвь заново кодирует запрос и пять пар, выбирает фрагмент с помощью обученного GDN и генерирует ровно 12 токенов. Меняем только реализацию GDN. Проверяем совпадение источников, границ фрагментов, входов модели и результатов генерации.

Этот контроль изолирует влияние ядра. Основной каскад с BGE и Qwen3.6-27B измерен отдельно на Mac. Результаты для двух маршрутов напрямую сравнивать нельзя."""


def joint(nb, script):
    if len(nb["cells"]) != 12 or nb["cells"][-1]["metadata"]["id"] != "selector-final":
        raise ValueError("Unexpected notebook version")
    code = (
        "#@title Измерить E5 + GDN + Qwen3-0.6B на T4\n"
        + script
        + "\nimport hashlib, gzip, base64\nfrom pathlib import Path\n"
        + SAVE.replace("final_graph.json", "gpu_joint.json")
    )
    nb["cells"] += [cell("joint-notes", JOINT), cell("joint-gpu", code, True, True)]
    nb["cells"][0]["source"].append(
        "\n\nВ разделах 1–4 измеряются модели на готовых входах. В разделе 5 E5 и Qwen выполняются на том же ускорителе. При совместном редактировании запускайте кодовые ячейки по одной сверху вниз."
    )
    return nb


def extended(nb, script):
    if len(nb["cells"]) != 14 or nb["cells"][-1]["metadata"]["id"] != "joint-gpu":
        raise ValueError("Unexpected notebook version")
    if script.count('"/content/gpu_joint.json"]') != 1:
        raise ValueError("Expected a single pilot output path in the joint cell")
    note = """### 5.1. Дополнительные 128 пар на других вопросах

После 16 пробных пар фиксируем размер следующей выборки и тот же протокол. Пропускаем первые 18 ID в исходной перестановке, включая прогрев. Следующие два вопроса служат для прогрева, остальные 128 для измерения. В таблице приведены медианы в миллисекундах, медиана парных отношений и её 95%-й интервал по вопросам."""
    code = (
        "#@title Выполнить 128 пар на T4 (E5, GDN и Qwen)\n"
        + script.replace(
            '"/content/gpu_joint.json"]', '"/content/gpu_joint_128.json","--extended"]'
        )
        + """
report_extended = json.loads(Path('/content/gpu_joint_128.json').read_text())
print("stage      PyTorch ms   Triton ms       ratio       95% CI")
for stage, stats in report_extended['summary'].items():
    lo, hi = stats["paired_ci95"]
    print(f'{stage:10s} {stats["native_ms"]:10.3f} {stats["scan_ms"]:10.3f} {stats["paired_speedup"]:10.3f}     [{lo:.3f}, {hi:.3f}]')
"""
        + SAVE.replace("final_graph.json", "gpu_joint_128.json")
    )
    nb["cells"] += [cell("long-notes", note), cell("long-joint", code, True, True)]
    return nb


def extract(nb, dest):
    dest.mkdir(exist_ok=True, parents=True)
    names = set()
    for c in nb["cells"]:
        for out in c.get("outputs", []):
            if out["output_type"] == "error":
                raise ValueError(out["ename"])
            html = "".join(out.get("data", {}).get("text/html", []))
            for name, digest, payload in re.findall(
                r"<summary>([a-z0-9_]+\.json) · SHA-256 ([0-9a-f]{64})</summary><pre>([a-zA-Z0-9/+=]+)</pre>",
                html,
            ):
                if name in names:
                    raise ValueError("Repeated measurements")
                raw = gzip.decompress(base64.b64decode(payload, validate=True))
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError(name)
                json.loads(raw)
                names.add(name)
                (dest / name).write_bytes(raw)
                print(name, digest)
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--delivery", action="store_true")
    parser.add_argument("--append", type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--extended", type=Path)
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    nb = json.loads(args.notebook.read_text())
    if args.delivery:
        args.dest.write_text(json.dumps(prepare_delivery(nb), ensure_ascii=False, indent=1) + "\n")
    elif args.extended:
        args.dest.write_text(
            json.dumps(
                extended(nb, args.extended.read_text()), ensure_ascii=False, separators=(",", ":")
            )
        )
    elif args.joint:
        args.dest.write_text(
            json.dumps(joint(nb, args.joint.read_text()), ensure_ascii=False, separators=(",", ":"))
        )
    elif args.append:
        args.dest.write_text(
            json.dumps(
                extend(nb, args.append.read_text()), ensure_ascii=False, separators=(",", ":")
            )
        )
    else:
        extract(nb, args.dest)

"""Small review bundle. No model weights, query text or additional dependencies."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.audit_xquad import RUNS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
LABELS = {
    "gdn_mean": "Gated DeltaNet, среднее",
    "linear_mean": "Linear Attention, среднее",
    "linear_live": "Linear Attention, единогласие",
    "primary": "Основной метод",
    "forward": "Прямой порядок Qwen",
    "adaptive": "Прежний каскад",
    "wide": "BGE без Qwen",
    "mini100": "Локальный повтор mini-FRIDA + BGE",
    "primary_full": "Два порядка + BGE, окно 1 024",
    "forward_full": "Прямой порядок, окно 1 024",
    "wide_full": "BGE без Qwen, окно 1 024",
    "mini100_full": "mini-FRIDA + BGE, окно 1 024",
}


def contents():
    meta = json.loads((OUT / "xquad_audit.json").read_text())
    reference = json.loads((OUT / "xquad_challenge.json").read_text())
    extra = json.loads((OUT / "xquad_length.json").read_text())
    reference["methods"].update({k + "_full": v for k, v in extra["methods"].items()})
    info = json.loads((OUT / "effdl/route_controls.json").read_text())
    reference["methods"].update(
        gdn_mean=info["controls"]["gated_deltanet_mean"]["metrics"],
        linear_mean=info["controls"]["linear_attn_mean"]["metrics"],
        linear_live=info["live"],
    )
    files = {"scripts/audit_xquad.py": (ROOT / "scripts/audit_xquad.py").read_bytes()}
    for name in (
        "audit.json",
        "challenge.json",
        "positions.csv",
        "frontier.json",
        "protocol.md",
        "length.json",
    ):
        path = (ROOT / "docs" if name.endswith(".md") else OUT) / ("xquad_" + name)
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for path in (
        "docs/effdl_xquad_protocol.md",
        "results/effdl/route_controls.json",
        "results/effdl/xquad_route.json",
    ):
        files[path] = (ROOT / path).read_bytes()
    rows = []
    for k, stem in RUNS.items():
        name = f"results/{stem}.trec.gz"
        files[name] = (ROOT / name).read_bytes()
        v = meta["runs"][k]
        if abs(v["ndcg10"] - reference["methods"][k]["ndcg10"]) > 1e-12:
            raise ValueError(f"Different scores for {k}")
        rows.append(
            f"| {LABELS[k]} | {v['ndcg10']:.8f} | {v['recall1']:.8f} | {v['recall10']:.8f} | `{stem}.trec.gz` |"
        )
    table = "\n".join(rows)
    files["README.md"] = f"""# rus-XQuAD dev · Проверка nDCG@10 по файлам TREC

Распакуйте архив и выполните `python3 scripts/audit_xquad.py` из каталога с этим файлом. Нужен только Python 3.11 или новее и доступ к Hugging Face. Скрипт проверяет контрольные суммы трёх открытых файлов. Локальные файлы можно передать параметром `--directory`. Для этого нужны `queries.jsonl`, `corpus.jsonl` и `dev.tsv` по ссылкам в коде. Модели и готовые метрики для расчёта не требуются.

На каждый из 1 190 ID приходится один правильный абзац из 240. Для позиции r от 1 до 10 используем 1/log₂(1+r), для пропуска ноль. Двенадцать локальных прогонов включают все 1 190 ID и по десять уникальных позиций на каждый. Выданные баллы в файлах кодируют порядок.

| Метод | nDCG@10 | Recall@1 | Recall@10 | Файл в results |
|---|---:|---:|---:|---|
{table}

Основной метод передаёт 95 сложных вопросов в Qwen3.6-27B с пятью абзацами в двух порядках. Ранги основаны на вероятностях цифр первого токена и логитах BGE. Контроль с одним порядком дал более высокую оценку. Правило выбора основного метода сохранено в docs/xquad_protocol.md. Четыре варианта с окном 1 024 проверялись после обнаружения усечённого ответа. Их результаты описательные. Лучший из них дал 0,99454. В следующих опытах с EffDL проверили ранний выход. Три последних строки используют классификаторы на признаках E5. При единогласии трёх моделей Linear Attention с BGE система пропускает Qwen. Получено 0,99502 при 61 вызове вместо 93. Этот вариант выбран после анализа dev. Исходный протокол сохраняет основную оценку 0,99312.

Для той же задачи максимум [RusBEIR](https://huggingface.co/spaces/kaengreg/rusBEIR) равен 0,99026, максимум [Lite](https://huggingface.co/spaces/sergeyzh/rusBEIR-lite) равен 0,99093 на 28 декабря 2026 года. Снимки приведены в results/xquad_frontier.json. Это сравнение чисел для одного открытого раздела после знакомства с первыми результатами. Парные тесты в results/xquad_challenge.json относятся к локальным повторным запускам. Внешние прогнозы по вопросам недоступны. Официальной регистрации нет.

В results/xquad_positions.csv приведены позиции правильного абзаца при окне 512. Ноль означает промах в десятке. В results/xquad_audit.json дополнительно приведены метрики при глубинах 1, 3, 5 и 10, проверки без повторяющихся вопросов и с исключением целых статей. Контрольные суммы файлов архива записаны в SHA256SUMS.
""".encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())
    ).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.output, "w") as archive:
        for path, data in sorted(contents().items()):
            archive.writestr(ZipInfo("XQuAD/" + path), data, compress_type=ZIP_DEFLATED)
    print(args.output)


if __name__ == "__main__":
    main()

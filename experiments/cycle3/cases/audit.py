"""Offline diagnostic on archived rankings. Nothing here generates predictions."""

import argparse
import csv
import io
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.cycle2.transfer.evaluate import LABELS, PRED, STAGE, judgments, replay

HERE = Path(__file__).parent
GROUPS = {
    "in10": "Уже в десятке BGE, первая статья на местах 6–10",
    "deep": "В пуле BGE, первая статья ниже десятого места",
    "cut": "Отсечены на границе 20, есть в смеси до 50",
    "absent": "За пределами 50 документов смеси",
}


def ranks(document_ids):
    return {did: r for r, did in enumerate(document_ids, 1)}


def collect():
    """Recover every observed positive rank, with None for unavailable ranks."""
    with np.load(STAGE) as a, np.load(PRED) as p:
        replay(a, p)
        dids = a["dids"]
        refs = judgments(LABELS.read_bytes(), a["qids"].tolist(), dids.tolist())
        ids, logits = a["ids"], a["logits"]
        bm, e5, wide, primary = a["bm25"], a["e5"], p["wide"], p["primary"]
        routed = set(p["rows"])

    queries = {}
    for j, (qid, docs) in enumerate(refs.items()):
        n = int(np.isfinite(logits[j]).sum())
        order = np.argsort(-logits[j, :n], kind="stable")
        ranked = ids[j, order]
        np.testing.assert_array_equal(ranked[:10], wide[j])
        np.testing.assert_array_equal(sorted(primary[j, :5]), sorted(ranked[:5]))
        np.testing.assert_array_equal(primary[j, 5:], ranked[5:10])
        lists = {
            "bm25_10": ranks(dids[bm[j]]),
            "e5_10": ranks(dids[e5[j]]),
            "blend_50": ranks(dids[ids[j]]),
            "bge": ranks(dids[ranked]),
            "primary_10": ranks(dids[primary[j]]),
        }
        queries[qid] = [
            {
                "qid": qid,
                "did": did,
                "pool": n,
                "routed": int(j in routed),
                **{name: lookup.get(did) for name, lookup in lists.items()},
            }
            for did, relevant in docs.items()
            if relevant
        ]
    return queries


def count(items, key, k):
    return sum(x[key] is not None and x[key] <= k for x in items)


def coverage(queries, key, k):
    """Mean fraction of gold articles covered. There are at most five per claim."""
    return sum(Fraction(count(items, key, k), len(items)) for items in queries.values()) / len(
        queries
    )


def classify(items):
    if count(items, "bge", 5):
        return None
    if count(items, "bge", 10):
        return "in10"
    if count(items, "bge", 50):
        return "deep"
    return "cut" if count(items, "blend_50", 50) else "absent"


def load_notes(path, expected):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    notes = {row["qid"]: row["observation"] for row in rows}
    if set(notes) != set(expected) or len(notes) != len(rows) or not all(notes.values()):
        raise ValueError("Missing, duplicate, empty or unexpected case note")
    return notes


def render(queries):
    groups = {q: g for q, items in queries.items() if (g := classify(items))}
    notes = load_notes(HERE / "notes.tsv", groups)
    frequencies = Counter(groups.values())
    results = io.StringIO()
    fields = [*next(iter(queries.values()))[0], "group"]
    writer = csv.DictWriter(results, fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for q, group in groups.items():
        writer.writerows({**x, "group": group} for x in queries[q])

    text = [
        "# rus-SciFact. Где потерялись статьи в исходной системе",
        "",
        (
            "**64 из 300 запросов не имеют ни одной релевантной по разметке статьи в пятёрке BGE.** "
            "Из них 62 переданы Qwen. Запросы 303 и 1179 прошли без вызова модели. "
            "В [исходном опыте](../../cycle2/transfer/README.md) Qwen мог переставить "
            "только первую пятёрку, поэтому состав десятки не менялся."
        ),
        "",
        (
            "В 17 случаях из 64 в десятке уже есть все нужные статьи. У запросов 36 и 1132 нашлась одна "
            "из двух, у остальных 45 нет ни одной. За пределами этих 64 частичные "
            "пропуски в десятке есть ещё у запросов 133, 275 и 540."
        ),
        "",
        "## Что может дать расширение",
        "",
        (
            "Для каждого из 300 запросов делим число размеченных статей в пуле на их "
            "общее число для этого запроса, затем усредняем. Целей не более пяти, поэтому "
            "при идеальном ранжировании все доступные статьи поместятся в десятку."
        ),
        "",
        "| Исходный пул | Потолок Recall@10 |",
        "|---|---:|",
    ]
    for name, key, depth in [
        ("Первые 10 BGE, фактическая полнота", "bge", 10),
        ("Первые 16 BGE", "bge", 16),
        ("Все оценённые BGE, 20 или 50", "bge", 50),
        ("Все 50 из смеси BM25 и E5", "blend_50", 50),
    ]:
        score = f"{float(coverage(queries, key, depth)):.6f}".replace(".", ",")
        text.append(f"| {name} | {score} |")
    text += [
        "",
        (
            "Даже идеальная перестановка первых 16 результатов исходного BGE не достигает "
            "[ориентира Giga](../../cycle2/transfer/boards.json) 0,86656. Нужно менять "
            "состав этих 16 документов или увеличивать глубину. Мы используем "
            "разметку только для диагностики. Эти границы не измеряют качество новых моделей."
        ),
        "",
        "## Разбор по запросам",
        "",
        (
            "В таблицах ранги относятся к первой размеченной статье на каждом этапе. "
            "Это могут быть разные статьи. Прочерк означает отсутствие в доступном списке. "
            "Столбец «В 10» показывает число найденных статей из всех размеченных. "
            "В [реестре пар](ranks.tsv) есть отдельные ранги BM25, E5 и итоговой системы "
            "до 10, смеси до 50 и BGE до глубины pool. Флаг routed указывает на вызов Qwen. Пустое поле означает неизвестный "
            "ранг. Коды групп — in10, deep, cut, absent в порядке таблиц."
        ),
        "",
        (
            "Наблюдения основаны на русских утверждениях, заголовках и доступных аннотациях "
            "[версии корпуса исходного опыта](../../cycle2/transfer/infer.py). "
            "Они описывают расхождения формулировок без причинной интерпретации. "
            "Статья может опровергать утверждение. Для всех запросов, включая спорные случаи 437 и 502, "
            "мы сохранили [официальную разметку](../../cycle2/transfer/test.tsv)."
        ),
    ]
    for group, title in GROUPS.items():
        text += [
            "",
            f"### {title} ({frequencies[group]})",
            "",
            "| ID | Смесь | Пул | BGE | В 10 | Наблюдение |",
            "|---:|---:|---:|---:|---:|---|",
        ]
        for q, tag in groups.items():
            if tag != group:
                continue
            items = queries[q]
            blend, bge = [
                min((x[key] for x in items if x[key] is not None), default="—")
                for key in ("blend_50", "bge")
            ]
            hit = count(items, "primary_10", 10)
            text.append(
                f"| {q} | {blend} | {items[0]['pool']} | {bge} | {hit}/{len(items)} | {notes[q]} |"
            )
    text += [
        "",
        "## Проверка без моделей и сети",
        "",
        (
            "Из корня репозитория запустите следующие команды. Ручные наблюдения "
            "находятся в [notes.tsv](notes.tsv). Скрипт проверяет их привязку к ID, "
            "восстанавливает ранги и сверяет оба файла. Ключ `--write` обновляет их."
        ),
        "",
        "```bash",
        "python -m experiments.cycle3.cases.audit",
        "python -m pytest -q experiments/cycle3/cases",
        "```",
        "",
    ]
    return {"ranks.tsv": results.getvalue(), "README.md": "\n".join(text)}


def verify(write=False):
    for name, expected in render(collect()).items():
        target = HERE / name
        if write:
            target.write_text(expected, encoding="utf-8")
        elif target.read_text(encoding="utf-8") != expected:
            raise ValueError(f"{name} differs from archived ranks or notes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify(parser.parse_args().write)
    print("rus-SciFact case audit OK")

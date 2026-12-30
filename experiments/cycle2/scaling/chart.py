"""Compact, self-contained SVG from the two recorded studies, standard library only."""

import json
from itertools import pairwise
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
BLUE = "#25496d"
GREEN = "#008575"
GREY = "#536b79"
ORANGE = "#b55928"


def chart():
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="700" viewBox="0 0 1120 700">',
        "<title>Восстановление значения по ключу и контроль масштаба логитов</title>",
        '<rect width="1120" height="700" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, msg, size=15, color=GREY, anchor="start", bold=False):
        weight = 700 if bold else 400
        items.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(msg))}</text>'
        )

    def line(x1, y1, x2, y2, color="#dfe7ea", width=1):
        items.append(
            f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def dot(x, y, c, r=4):
        items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def rows(name, mode):
        return [
            r for r in json.loads((ROOT / f"{name}.json").read_text())["rows"] if r["mode"] == mode
        ]

    label(44, 40, "Поиск значения по точному ключу", 28, BLUE, bold=True)
    label(
        44,
        69,
        "Доля верных ответов, %. По 128 потоков и 16 запросов на точку. У GDN и GDN-2 усреднены три запуска.",
        17,
    )
    for x, name, color in [
        (45, "GDN-2", GREEN),
        (205, "GDN", BLUE),
        (335, "Полное внимание", ORANGE),
        (590, "Внимание с проверкой актуальности", GREY),
    ]:
        line(x, 101, x + 32, 101, color, 3)
        dot(x + 16, 101, color)
        label(x + 42, 106, name, 16, color, bold=True)
    for offset, mode, title in [
        (80, "unique", "Каждый ключ записан один раз"),
        (630, "overwrite", "16 ключей с перезаписью"),
    ]:
        label(offset, 151, title, 19, BLUE, bold=True)
        for value in (0, 25, 50, 75, 100):
            y = 387 - value * 2.08
            label(offset - 12, y + 5, value, 14, anchor="end")
            line(offset, y, offset + 438, y)
        records = rows("quality", mode)
        for j, r in enumerate(records):
            label(offset + 73 * j, 410, r["length"], 14, anchor="middle")
        label(offset + 219, 437, "Число записей", 15, anchor="middle")
        for key, c in (("attention", ORANGE), ("fresh", GREY), ("gdn", BLUE), ("gdn2", GREEN)):
            pts = [(offset + 73 * i, 387 - 208 * r[key]["accuracy"]) for i, r in enumerate(records)]
            for a, b in pairwise(pts):
                line(*a, *b, c, 2.7)
            for x, y in pts:
                dot(x, y, c, 4.4)
    line(44, 459, 1075, 459)
    label(44, 490, "Что меняет один обучаемый множитель перед softmax", 22, BLUE, bold=True)
    label(44, 520, "Преимущество GDN-2 над GDN на новых потоках с уникальными ключами, п. п.", 16)
    for j, r in enumerate(rows("temperature", "unique")):
        x = 390 + 105 * j
        label(x, 555, r["length"], 16, BLUE, "middle", True)
        for k, y, col in (("fixed_gap", 590, ORANGE), ("scaled_gap", 621, GREEN)):
            label(x, y, f"{100 * r[k]['delta']:.2f}".replace(".", ","), 17, col, "middle", True)
    label(44, 555, "Число записей", 16, BLUE, bold=True)
    label(44, 590, "Фиксированный множитель 8", 16, ORANGE)
    label(44, 621, "Обучаемый множитель", 16, GREEN)
    label(
        44,
        665,
        "Слева линии полного внимания совпадают. Во всех случаях измерена только память на синтетических данных.",
        15,
    )
    return "\n".join(items + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "scaling.svg").write_text(chart())

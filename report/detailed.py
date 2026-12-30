"""Rebuild the ODS report from the saved evidence, no LLM required.
Archived 30-page version before the GDN transfer, Colab and full timing experiments.
"""

import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "SberQuAD_EffDL_previous.pdf"
RESULT = ROOT / "results"
REPO = "https://github.com/dmitriy5143/vector_search"
TEAL, NAVY, INK, SOFT, RULE, PALE = (
    "#00695B",
    "#153942",
    "#192C32",
    "#4A6066",
    "#C7D6D6",
    "#E6F3EF",
)
W, H = A4
X = 53
Width = W - X * 2


def get(name):
    return json.loads((RESULT / f"{name}.json").read_text())


def f(x, places=2):
    return f"{x:.{places}f}".replace(".", ",").replace("-", "−")


def pct(x):
    return f(100 * x)


def number(n):
    return f"{n:,}".replace(",", " ")


def ci(record):
    a, b = record["ci95"]
    return f"от {pct(a)} до {pct(b)} п. п."


def fonts():
    """Select a complete font family before registering any faces."""
    paths = (
        [Path(os.environ["REPORT_FONTS"])]
        if os.getenv("REPORT_FONTS")
        else [
            Path("/System/Library/Fonts/Supplemental"),
            Path("/usr/share/fonts/truetype/liberation2"),
            Path("/usr/share/fonts/truetype/liberation"),
        ]
    )
    styles = ("", " Bold", " Italic", " Bold Italic")
    for folder in paths:
        ms = {
            name + style: folder / (file + style + ".ttf")
            for name, file in (("Serif", "Times New Roman"), ("Sans", "Arial"))
            for style in styles
        }
        liberation = {
            name + style: folder / f"Liberation{name}-{style.replace(' ', '') or 'Regular'}.ttf"
            for name in ("Serif", "Sans")
            for style in styles
        }
        faces = next(
            (family for family in (ms, liberation) if all(f.is_file() for f in family.values())),
            None,
        )
        if faces is not None:
            break
    else:
        raise FileNotFoundError(
            "Set REPORT_FONTS to the folder containing all four styles of "
            "Liberation Serif and Sans or Times New Roman and Arial."
        )
    for name, file in faces.items():
        pdfmetrics.registerFont(TTFont(name, str(file)))
    for name in ("Serif", "Sans"):
        pdfmetrics.registerFontFamily(
            name,
            normal=name,
            bold=name + " Bold",
            italic=name + " Italic",
            boldItalic=name + " Bold Italic",
        )


def link(url, label):
    return f'<link href="{url}" color="{TEAL}"><u>{escape(label)}</u></link>'


class Report:
    def __init__(self):
        fonts()
        OUT.parent.mkdir(exist_ok=True, parents=True)
        self.c = Canvas(str(OUT), pagesize=A4, pageCompression=1)
        self.c.setTitle("Поиск ответа на SberQuAD и XQuAD")
        self.c.setAuthor("Дмитрий Станиславчук-Абовский")
        self.n = 0

    def text(self, x, y, string, size=10, font="Sans", color=INK, align="left"):
        self.c.setFillColor(colors.HexColor(color))
        self.c.setFont(font, size)
        method = {
            "left": self.c.drawString,
            "right": self.c.drawRightString,
            "center": self.c.drawCentredString,
        }[align]
        method(x, y, string)

    def line(self, y, x1=X, x2=W - X, color=RULE, width=0.6):
        self.c.setLineWidth(width)
        self.c.setStrokeColor(colors.HexColor(color))
        self.c.line(x1, y, x2, y)

    def box(self, x, y, w, h, fill):
        self.c.setFillColor(colors.HexColor(fill))
        self.c.rect(x, y, w, h, fill=1, stroke=0)

    def page(self, heading, title=None):
        if self.n:
            self.finish()
        self.n += 1
        self.c.bookmarkPage(str(self.n))
        self.c.addOutlineEntry(heading, str(self.n))
        self.text(X, H - 35, "ODS    /    NLP COURSE    ·    AUTUMN 2025", 8.5, "Sans Bold", TEAL)
        self.text(W - X, H - 35, heading, 9, "Sans", SOFT, "right")
        self.line(H - 45)
        self.y = H - 72
        if title:
            self.text(X, self.y, title, 20, "Serif Bold", NAVY)
            self.y -= 16

    def finish(self):
        print(self.n, "bottom", round(self.y))
        if self.y < 46:
            raise ValueError(f"Page {self.n} overflow: {self.y}")
        self.line(43)
        self.text(X, 27, "SberQuAD и XQuAD    /    Поиск и извлечение ответа", 8.5, "Sans", SOFT)
        self.text(W - X, 27, str(self.n), 9, "Sans Bold", TEAL, "right")
        self.c.showPage()

    def paragraph(
        self, s, size=11.7, line=15.1, gap=8, font="Serif", color=INK, justify=True, inset=0
    ):
        style = ParagraphStyle(
            "body",
            fontName=font,
            fontSize=size,
            leading=line,
            textColor=colors.HexColor(color),
            alignment=TA_JUSTIFY if justify else TA_LEFT,
            splitLongWords=False,
        )
        para = Paragraph(s, style)
        _, height = para.wrap(Width - 2 * inset, 900)
        para.drawOn(self.c, X + inset, self.y - height)
        self.y -= height + gap

    def small(self, s, gap=10):
        self.paragraph(s, 9.3, 12.6, gap, "Sans", SOFT, False)

    def section(self, s):
        self.y -= 16
        self.text(X, self.y, s, 14.4, "Serif Bold", NAVY)
        self.y -= 8

    def formula(self, s):
        self.y -= 13
        self.text(W / 2, self.y, s, 12.4, "Serif Italic", NAVY, "center")
        self.y -= 14

    def table(self, headers, rows, widths, highlight=(), step=20, size=10.1):
        widths = [w * Width / sum(widths) for w in widths]
        for j, cells in enumerate([headers, *rows]):
            accent = j - 1 in highlight
            self.y -= step
            if j == 0 or accent or j % 2 == 0:
                self.box(X, self.y, Width, step, NAVY if not j else (PALE if accent else "#F2F6F6"))
            pos = X
            for i, (val, w) in enumerate(zip(cells, widths, strict=True)):
                val = str(val)
                font = "Sans Bold" if not j or accent else "Sans"
                fs = size - 0.6 if not j else size
                if pdfmetrics.stringWidth(val, font, fs) > w - 10:
                    raise ValueError((self.n, val, w, pdfmetrics.stringWidth(val, font, fs)))
                self.text(
                    pos + 6 if not i else pos + w - 6,
                    self.y + (step - fs) * 0.5 + 1.55,
                    val,
                    fs,
                    font,
                    "#FFFFFF" if not j else (TEAL if accent else INK),
                    "left" if not i else "right",
                )
                pos += w
        self.line(self.y)
        self.y -= 6

    def path(self):
        self.y -= 43
        x = X
        for i, (a, b) in enumerate(
            [
                ("Вопрос", "по-русски"),
                ("BM25 и E5", "два топ-100"),
                ("RRF", "10 абзацев"),
                ("Реранкер", "1 источник"),
                ("Qwen", "цитата"),
            ]
        ):
            w = (Width - 4 * 18) / 5
            self.box(x, self.y, w, 40, PALE if i != 3 else NAVY)
            self.text(
                x + w / 2, self.y + 23, a, 9.8, "Sans Bold", TEAL if i != 3 else "#FFFFFF", "center"
            )
            self.text(x + w / 2, self.y + 9, b, 9, "Sans", NAVY if i != 3 else "#FFFFFF", "center")
            if i != 4:
                self.line(self.y + 20, x + w + 2, x + w + 15, TEAL, 1)
                self.c.setStrokeColor(colors.HexColor(TEAL))
                for shift in (-3, 3):
                    self.c.line(x + w + 12, self.y + 20 + shift, x + w + 15, self.y + 20)
            x += w + 18
        self.y -= 8


def introduction(r, ret, qa, rus):
    r.page("Аннотация и введение")
    r.y -= 10
    r.text(X, r.y, "Поиск ответа на SberQuAD и XQuAD", 24, "Serif Bold", NAVY)
    r.y -= 25
    r.text(X, r.y, "Гибридный поиск, линейное внимание и локальная Qwen", 14, "Serif", TEAL)
    r.y -= 28
    r.text(X, r.y, "Дмитрий Станиславчук-Абовский", 11.6, "Sans Bold")
    r.y -= 16
    r.text(X, r.y, "Развитие курсового проекта по NLP   ·   Декабрь 2026", 9.8, "Sans", SOFT)
    r.y -= 22
    r.text(X, r.y, "Аннотация", 12, "Sans Bold", TEAL)
    r.y -= 7
    a = ret["all"]
    r.paragraph(
        f"На 5 036 вопросах SberQuAD исходный гибридный поиск поставил верный абзац первым в {pct(a['legacy']['hit1'])}% случаев. "
        f"Обученный реранкер повысил эту долю до {pct(a['linear']['hit1'])}%, адаптивный каскад — до <b>96,96%</b>. "
        "На 512 вопросах замена поиска при одной и той же Qwen3.6-27B подняла F1 ответа с 61,75 до 79,52%. "
        "Каскад на rus-XQuAD dev дал 0,99073 nDCG@10. Сравнение пятёрок через Qwen на 95 вопросах "
        "повысило оценку до <b>0,99312</b> при внешнем максимуме 0,99093. В дополнительном опыте "
        "линейное внимание позволило сократить число вызовов Qwen с 93 до 61 при <b>0,99502</b>. "
        "В задаче выделения цитаты на эталонном абзаце Gated DeltaNet опередила обычное внимание "
        "сопоставимого размера по F1 на 1,97 п. п. в SberQuAD и 1,90 п. п. в XQuAD. "
        "Измерили вклад оптимизаций GDN на RTX 4090 по архивным данным и на Apple M5 Pro в новых опытах.",
        size=11.7,
        line=15.1,
    )
    r.small(
        "Исходный код  ·  "
        + link(REPO, "github.com/dmitriy5143/vector_search")
        + "  ·  Локальная ветка research/sberquad-local-rag"
    )
    r.section("1   Введение")
    r.paragraph(
        "Поисковая система для работы с документами должна возвращать проверяемую цитату. "
        "Совпадение тем ещё не гарантирует, что в тексте есть нужная дата, имя или число. "
        "Если же целый абзац оценивать как короткий ответ, метрика начнёт зависеть от количества "
        "посторонних слов. Поэтому каждое звено системы получает свою проверку."
    )
    r.paragraph(
        "<b>Вопрос исследования.</b> Можно ли улучшить выбор источника без запуска большой модели "
        "для каждой пары? Мы проверяем, достаточно ли 16 числовых признаков совпадения, "
        "нужно ли взаимодействие кандидатов в слое внимания и когда стоит запускать дорогой кросс-энкодер."
    )
    r.path()
    r.small(
        "Рис. 1. Основной путь ответа. В адаптивной версии мы заменяем RRF на объединение оценок и выборочно подключаем BGE."
    )
    r.section("1.1   Вклад участников")
    r.paragraph(
        "В исходном проекте Дмитрий Станиславчук-Абовский реализовал гибридный поиск, "
        "Полина Кремнева добавила реранкер, Екатерина Зинякова и Карина Денисова тестировали "
        "систему. Все четверо участвовали в первом отчёте. Настоящее продолжение подготовлено "
        "для индивидуальной работы Дмитрия. При переработке кода, проведении вычислений "
        "и составлении отчёта использовался Codex. Он также подготовил 64 дополнительных вопроса."
    )
    r.small(
        "Материалы для воспроизведения включают код, контрольные суммы данных и весов, списки первых десяти документов, координаты цитат и тесты пересчёта метрик."
    )


def related(r):
    r.page("2   Обзор литературы", "2   Что уже известно о задаче")
    r.paragraph(
        "SberQuAD [1] вырос из задачи чтения абзаца русской Википедии. Участники Толоки "
        "видели текст при составлении вопроса. Из-за этого в вопрос часто попадают слова из абзаца, "
        "а поиск по точным совпадениям становится сильной базовой линией. В исходной задаче "
        "модели получают правильный абзац сразу. В нашем сквозном эксперименте его ещё нужно найти."
    )
    r.section("2.1   Чтение при известном абзаце")
    r.table(
        ["Модель", "BiDAF", "DrQA", "R-Net", "DocQA", "BERT"],
        [
            ["Exact Match, %", "51,7", "54,9", "58,6", "59,6", "66,6"],
            ["Токенный F1, %", "72,2", "75,0", "77,8", "79,5", "84,8"],
        ],
        [1.8, 1, 1, 1, 1, 1],
    )
    r.small(
        "Табл. 1. Ефимов и соавторы [1, табл. 7]. Результаты при заданном источнике на 5 036 примерах. Внешние числа приведены для контекста и не участвуют в расчёте нашего прироста."
    )
    r.paragraph(
        "Даже у BERT разрыв между F1 и точным совпадением достигает 18,2 пункта. "
        "Единственный эталон не охватывает все допустимые границы ответа. Из 100 примеров, "
        "на которых все модели в работе [1] получили нулевой F1, в 29 случаях авторы отметили "
        "неполноту разметки. Эта оценка относится к выбранной группе ошибок."
    )
    r.section("2.2   Поиск по русскоязычным коллекциям")
    r.paragraph(
        "BM25 [2] ограничивает вклад повторов слова и учитывает длину текста. Многоязычный "
        "E5 [3] представляет вопрос и абзац в общей системе координат. В RRF [4] документы "
        "получают баллы за позицию в каждом списке. Такой способ удобен при разных шкалах, "
        "но теряет величину отрыва лидера. Поэтому рядом с RRF мы проверяем слияние оценок."
    )
    r.table(
        ["Система", "Статья [5]", "Таблица [6]"],
        [
            ["multilingual-e5-small", "0,6103", "0,60510"],
            ["BM25", "0,6819", "0,67889"],
            ["BGE-M3 как энкодер", "0,6826", "0,62323"],
            ["BM25 + BGE-reranker-v2-m3", "0,7034", "0,70411"],
            ["BM25 + Qwen3-Reranker-8B", "—", "0,70903"],
        ],
        [2.5, 1, 1],
        step=18.5,
    )
    r.small(
        "Табл. 2. nDCG@10 для SberQuad-retrieval. В статье [5, табл. 8] значения разделены на 100. В снимке [6] использованы первые 20 кандидатов для реранкинга. Записи помечены verified=false."
    )
    r.section("2.3   Сколько стоит точное сравнение")
    r.paragraph(
        "Кросс-энкодер [7] совместно кодирует вопрос и каждый текст, поэтому его стоимость "
        "растёт с числом пар. Альтернативный вариант сравнивает уже вычисленные признаки "
        "всего списка. Факторизация внимания [8] позволяет сделать такое сравнение линейным "
        "по числу кандидатов при постоянной ширине головы. Мы проверяем и качество, и время "
        "этой операции на одинаковых входах. В классическом RAG [9] поиск связан с генерацией. "
        "Здесь модель-читатель фиксирована в пределах сравнения, а результат проверяется по источнику."
    )


def method(r):
    r.page("3   Описание модели", "3   Как система выбирает источник")
    r.section("3.1   Два канала поиска")
    r.paragraph(
        "Для каждого вопроса считаем точные оценки по всем документам. Неопределённость "
        "приближённого поиска исключена. В лексическом канале выделяем последовательности букв "
        "и цифр, приводим их к нижнему регистру, заменяем «ё» на «е» и применяем русский "
        "стеммер Snowball. Длину измеряем в токенах. Слагаемое BM25 для терма t равно"
    )
    r.formula(
        "qtf · ln(1 + (N − df + 0,5) / (df + 0,5)) · tf · (k + 1) / (tf + k · (1 − b + b · L / Lср))."
    )
    r.paragraph(
        "Здесь qtf и tf — частоты в вопросе и абзаце, N — размер корпуса, df — число документов "
        "с термом, L и Lср — текущая и средняя длины. Берём k = 1,2 и b = 0,75. Во втором канале "
        "multilingual-e5-small [3] кодирует запрос с префиксом query и документ с префиксом passage. "
        "Усредняем состояния с маской, нормируем 384-мерный вектор и считаем косинус. "
        "Обрезаем входы до 512 токенов."
    )
    r.paragraph(
        "В каждом канале выбираем 100 текстов. При RRF складываем 1 / (10 + r) по каналам, "
        "где документ присутствует, начиная ранги r с единицы. В альтернативе Blend "
        "нормируем оценку каждого канала по первому и сотому значениям, отсекаем всё ниже нуля "
        "и считаем 0,6 · BM25 + 0,4 · E5. При равных границах вклад канала равен нулю."
    )
    r.section("3.2   Ранжирование списка")
    r.paragraph(
        "Десять кандидатов RRF образуют последовательность. Для каждой пары измеряем сырые, "
        "центрированные по максимуму и стандартизованные в списке оценки двух каналов, длины "
        "вопроса и текста, суммарный IDF, покрытие терминов и биграмм. Отдельно измеряем "
        "покрытие в лучшем окне из 12 токенов. Это позволяет различать совпадения в одном "
        "предложении и слова, разбросанные по длинному абзацу."
    )
    r.paragraph(
        "После стандартизации по train проецируем 16 признаков в пространство размерности 32. "
        "Используем четыре головы ширины 8. Каждая обрабатывает список без позиционных "
        "признаков. Для положительного отображения φ(x) = ELU(x) + 1 считаем [8]"
    )
    r.formula("zᵢ = φ(qᵢ)ᵀ [φ(K)ᵀ V] / max(φ(qᵢ)ᵀ [φ(K)ᵀ 1], 0,000001).")
    r.paragraph(
        "Сначала строим матрицу 8 × 8 в квадратных скобках числителя. При K кандидатах и "
        "ширине головы d это требует O(Kd²) операций вместо O(K²d) для полного внимания. "
        "После проекции и остаточного соединения MLP выдаёт один логит на кандидата. "
        "Для контроля меняем только способ смешивания на softmax или поэлементную операцию "
        "V + SiLU(Q) · K. Все три сети содержат по 5 921 обучаемому параметру."
    )
    r.section("3.3   Читатель и проверка")
    r.paragraph(
        "Читатель видит только вопрос и первый абзац. Он должен скопировать непрерывный фрагмент "
        "или ответить «НЕТ». Проверка допускает различия в регистре и пробелах при поиске границ, "
        "затем возвращает символы источника. Неподтверждённый или оборванный ответ заменяется "
        "пустой строкой и получает ноль. Проверка не гарантирует смысловую корректность."
    )


def dataset(r):
    d = get("dataset")
    r.page("4   Данные и разметка", "4   Как подготовлены выборки")
    r.paragraph(
        "Берём публичную версию SberQuAD [1, 10]. Документом считается исходный абзац. "
        "Вопрос хранится отдельно от индекса, ID правильного источника определяется точным "
        "совпадением поля context. Ответ и его смещение нужны только для оценки чтения. "
        "Одинаковые абзацы в локальной коллекции объединяем до поиска."
    )
    r.table(
        ["Часть SberQuAD", "Вопросы", "Абзацы", "Длина q", "Длина d", "Без ответа"],
        [
            [
                s,
                number(d[s]["rows"]),
                number(d[s]["docs"]),
                int(d[s]["median_question"]),
                int(d[s]["median_words"]),
                number(d[s]["empty"]),
            ]
            for s in ("train", "validation", "test")
        ],
        [1.55, 1, 1, 0.95, 0.95, 1.15],
        highlight=(1,),
    )
    r.small(
        "Табл. 3. Абзацы подсчитаны по уникальным строкам. Длины вопроса q и абзаца d приведены в словах, медиана по пробельному разбиению. В test поля ответов пусты, эта часть не используется для оценки QA."
    )
    r.section("4.1   Где возникало пересечение")
    r.paragraph(
        "Каждый из <b>3 971</b> уникальных абзацев validation встречается в train. Совпадает и один "
        "вопрос. Если просто разделить строки по готовому полю split, модель может видеть на "
        "обучении тот же абзац с другим вопросом. Мы удаляем из train строки с совпадающим "
        "вопросом или абзацем после NFKC, casefold, замены «ё» и удаления пунктуации. "
        "Индекс validation сохраняет исходные строки."
    )
    r.table(
        ["Фильтр обучающих примеров", "Осталось", "Убрано"],
        [
            ["Исходный train", "45 328", "—"],
            ["Нет совпадений с validation", "26 922", "18 406"],
            ["Случайная подвыборка, seed 2025", "15 000", "11 922"],
            ["Правильный абзац в топ-10 RRF", "14 803", "197"],
        ],
        [3.3, 1, 1],
        step=18,
    )
    r.small(
        "Табл. 4. После фильтрации осталось 5 105 уникальных абзацев. При оценке сохраняются все промахи. Для сравнения читателей отложено ещё 128 вопросов вне 15 000."
    )
    r.section("4.2   Проверка разметки ответов")
    r.paragraph(
        "В validation у 3 928 вопросов ответ совпадает с исходным текстом по заданному смещению. "
        "Где-либо в абзаце дословно встречаются 4 170 ответов, без учёта регистра — 4 724, "
        "после нормализации для EM — все 5 036. Различия в типографике и регистре объясняют "
        "часть ошибок проверки по смещению. Ни один вопрос по этому признаку не исключён."
    )
    r.section("4.3   Перенос на корпус RusBEIR")
    r.paragraph(
        "В SberQuad-retrieval [5, 6] те же вопросы ищутся среди 17 474 ID. Для 5 028 вопросов "
        "размеченный текст встречается дважды, для восьми — трижды. Присваиваем копиям "
        "одинаковый балл и восстанавливаем все ID. Ничьи разрешаем по убыванию строкового "
        "ID, как trec_eval. Для анализа отдельно сворачиваем дубли до 13 489 уникальных текстов."
    )
    r.small(
        "Получение данных  ·  python -m src.experiment.data и python -m src.experiment.rusbeir. Версии и SHA-256 закреплены. В карточке [10] лицензия указана как unknown, поэтому исходный корпус не включён в архив."
    )


def setup(r):
    r.page("5   Дизайн эксперимента", "5   Метрики и условия сравнения")
    r.section("5.1   Единица оценки")
    r.paragraph(
        "У каждого вопроса один размеченный абзац. Пусть r — позиция его ID. Hit@k "
        "равен доле запросов с r ≤ k. При одном релевантном документе это Recall@k. "
        "MRR@10 и nDCG@10 дают убывающий вес успеху на более низкой позиции."
    )
    r.formula("MRR@10 = среднее I(r ≤ 10) / r,       nDCG@10 = среднее I(r ≤ 10) / log2(1 + r).")
    r.paragraph(
        "При промахе оба вклада равны нулю. Для ответа удаляем знаки пунктуации Unicode, "
        "приводим строку к нижнему регистру и схлопываем пробелы. EM проверяет полное "
        "совпадение. F1 = 2m / (p + g), где m — число общих токенов с учётом повторов, "
        "p и g — длины предсказания и эталона. Из нескольких эталонов выбираем максимум "
        "по каждой метрике, затем усредняем по вопросам."
    )
    r.section("5.2   Порядок экспериментов")
    r.paragraph(
        "<b>Поиск.</b> Все методы получают одинаковые 5 036 вопросов. Читаем полные "
        "списки до десятой позиции. Для моделей с обучением оптимизируем кросс-энтропию "
        "по списку кандидатов без подстановки эталона. AdamW, шаг 0,003, weight decay 0,01, "
        "норма градиента до 1, 12 эпох, 128 списков в пакете. Берём последние веса при seed "
        "42, 43 и 44, усредняем логиты. Используем CPU для этих сетей и Metal для энкодеров."
    )
    r.paragraph(
        "<b>Чтение.</b> Один и тот же системный запрос, температура 0, лимит 64 токена, "
        "режим рассуждений выключен. Для выбора модели используем 128 отложенных вопросов "
        "train с заданным абзацем, seed 31415. У 126 из них абзац встречался среди положительных примеров реранкера. Сама Qwen не дообучалась. Для сквозного теста берём первые 512 строк "
        "случайной перестановки validation, seed 2025. Для одинаковых пар вопроса и абзаца "
        "повторно используем прогноз. Прогон с эталонным абзацем служит контролем."
    )
    r.paragraph(
        "<b>Неопределённость.</b> При парном bootstrap заново выбираем абзацы с возвращением "
        "и включаем все их вопросы. Исключение — выбор читателя, где единица повторного отбора — вопрос. Берём процентили 2,5 и 97,5 по 2 000 выборкам "
        "с seed 2025. Это учитывает общие источники вопросов. Интервалы не описывают "
        "вариабельность обучения и не корректируются за множественные сравнения."
    )
    r.section("5.3   Реконструкция исходной системы")
    r.paragraph(
        "Берём версию f00892f [11] и модели из прошлого отчёта. В старом классе индекс и запрос "
        "содержат tf × idf, поэтому их скалярное произведение дважды учитывает IDF. "
        "Во втором канале работает paraphrase-multilingual-MiniLM-L12-v2. Старый RRF берёт "
        "по 50 кандидатов, слагаемое равно 1 / (2 + позиция с нуля). Дополнительно применяем "
        "англоязычный ms-marco-MiniLM-L6-v2 к первым 20 парам. Расширение запросов отключено."
    )
    r.small(
        "Вместо приближённого индекса Qdrant используется точный косинус, а при равенстве оценок фиксирован порядок текстов. Исторические EM/F1 не переносятся в сравнение, поскольку протокол извлечения ответа изменился."
    )


def results(r, ret):
    r.page("6   Результаты", "6   Как изменилось качество поиска")
    r.paragraph(
        "Во всех строках таблицы 5 одинаковы вопросы, разметка и корпус из 3 971 абзаца. "
        "Две первые строки воспроизводят логику старого проекта. Сравнение первого и последнего "
        "вариантов измеряет эффект всей переработки. Вклад внимания проверяют последние три строки."
    )
    methods = [
        ("legacy", "Исходный гибрид"),
        ("legacy_ce", "+ английский кросс-энкодер"),
        ("raw", "BM25 по словоформам"),
        ("stem", "BM25 со стеммингом"),
        ("e5", "E5-small"),
        ("rrf", "BM25 + E5, RRF"),
        ("blend", "BM25 + E5, Blend"),
        ("no_attention", "RRF + MLP без внимания"),
        ("softmax", "RRF + softmax-внимание"),
        ("linear", "RRF + линейное внимание"),
    ]
    r.table(
        ["Метод", "Hit@1", "Hit@5", "Hit@10", "MRR@10"],
        [
            [label] + [pct(ret["all"][k][m]) for m in ("hit1", "hit5", "hit10", "mrr10")]
            for k, label in methods
        ],
        [3.2, 1, 1, 1, 1.15],
        highlight=(0, 9),
        step=19.5,
    )
    r.small(
        "Табл. 5. Поиск на 5 036 вопросах validation. Значения умножены на 100. Три последних варианта меняют порядок внутри одних и тех же десяти кандидатов, поэтому Hit@10 совпадает."
    )
    diff = ret["linear_minus"]["legacy"]
    r.section("6.1   Тысяча дополнительных попаданий")
    r.paragraph(
        "Правильный абзац оказался первым в <b>4 808</b> случаях против <b>3 808</b> у исходного "
        f"гибрида. Изменение Hit@1 составило +{pct(diff['delta'])} п. п., 95% ДИ {ci(diff)} "
        "Новая система исправила 1 041 ошибку, но добавила 41. При переходе от нового RRF "
        "к обученному реранкеру исправлено 343 ошибки и добавлено 33. Ещё 41 источник "
        "не вошёл в первую десятку RRF и недоступен реранкеру."
    )
    r.paragraph(
        "Англоязычный кросс-энкодер в реконструкции ухудшил Hit@1 до 21,53%. Из 5 036 "
        "эталонных пар 4 072 длиннее окна в 512 токенов. У 519 ответов с подтверждённым "
        "смещением весь фрагмент остался за границей окна. Даже среди 964 коротких пар "
        "Hit@1 снизился с 72,30% до 29,67%. Одного усечения для объяснения недостаточно."
    )
    r.section("6.2   На каких вопросах разница больше")
    r.table(
        ["Слов в вопросе", "Вопросов", "Исходный", "BM25 со стем.", "Линейный"],
        [
            [label, number(ret[k]["n"])]
            + [pct(ret[k][m]["hit1"]) for m in ("legacy", "stem", "linear")]
            for k, label in [("short", "До 6"), ("medium", "7–10"), ("long", "От 11")]
        ],
        [1.5, 1.2, 1.3, 1.6, 1.35],
        step=18.5,
    )
    r.small(
        "Табл. 6. Hit@1 в процентах. Для вопросов до шести слов прирост к исходному гибриду составляет 28,82 п. п. В длинных вопросах совпадения слов уже дают BM25 почти полное покрытие."
    )


def attention(r):
    a = get("linear")
    r.page("6   Результаты", "6.3   Что даёт линейное внимание")
    r.paragraph(
        "В исходном проекте EffDL_AttentionBenchmark [12] механизмы внимания сравнивались "
        "на уровне слоя. Здесь единица последовательности — кандидат, представленный признаками "
        "пары «вопрос и абзац». Все кандидаты известны одновременно, поэтому причинная маска "
        "не нужна. В этой постановке и проверяем перенос выводов о скорости."
    )
    modes = [("no_attention", "Без внимания"), ("softmax", "Softmax"), ("linear", "Линейное")]
    r.table(
        ["Смешивание", "Seed 42", "Seed 43", "Seed 44", "Ансамбль"],
        [
            [title] + [pct(v["hit1"]) for v in a[k]["runs"]] + [pct(a[k]["ensemble"]["hit1"])]
            for k, title in modes
        ],
        [2, 1.2, 1.2, 1.2, 1.3],
        step=21,
        highlight=(2,),
    )
    r.small(
        "Табл. 7. Hit@1 в процентах при одинаковых начальных проекциях и порядке пакетов для каждого seed. Логиты объединяются до сортировки."
    )
    r.paragraph(
        "В сравнении с MLP линейное внимание исправило 12 ошибок и добавило столько же. "
        "Парная разность Hit@1 равна 0,00 п. п., 95% ДИ от −0,20 до 0,20. Для сравнения с softmax "
        "получено +0,16 п. п., 95% ДИ от 0,00 до 0,33. Оба интервала содержат ноль. Основной "
        "выигрыш над RRF даёт обучение на признаках. Даже контрольная модель видит оценки "
        "относительно максимума и среднего по всему списку."
    )
    r.section("6.4   Время прямого прохода")
    r.table(
        ["Смешивание", "10 кандидатов", "100 кандидатов", "1 000 кандидатов"],
        [
            [title] + [f(a[k]["cpu_1_thread_median_ms"][str(i)], 3) for i in (10, 100, 1000)]
            for k, title in modes
        ],
        [1.5, 1.5, 1.5, 1.65],
        step=21,
    )
    r.small(
        "Табл. 8. Медиана в миллисекундах для одной модели. Apple M5 Pro, один поток CPU, один вопрос, 10 прогревов, 100 повторов. Для длинных списков циклически повторяются уже рассчитанные признаки."
    )
    for (key, name), color in zip(modes, [SOFT, "#A95D32", TEAL], strict=False):
        r.y -= 19
        t = a[key]["cpu_1_thread_median_ms"]["1000"]
        r.text(X, r.y, name, 9.7, "Sans")
        r.box(X + 99, r.y - 1, 300 * t / 3, 10, color)
        r.text(X + 105 + 300 * t / 3, r.y, f(t, 3) + " мс", 9.6, "Sans Bold", color)
    r.y -= 12
    r.small(
        "Рис. 2. Задержка при 1 000 кандидатах. Шкала линейная, отсчёт от нуля. Поиск, построение признаков, сортировка и генерация исключены из замера."
    )
    r.paragraph(
        "На рабочем списке из десяти документов MLP быстрее обоих механизмов внимания. "
        "При 1 000 кандидатах линейное внимание примерно в 6,2 раза быстрее softmax, "
        "но уступает MLP. Это измерение вычислительного ядра на синтетической длине. "
        "Оно не показывает шестикратного ускорения ответа пользователю."
    )
    r.paragraph(
        "При жёстком ограничении CPU разумно выбрать MLP. В демо используется линейный "
        "вариант для проверки основной гипотезы. Он сохраняет качество MLP по Hit@1 и показывает "
        "немного более высокий MRR@10. Значимость этой небольшой разницы мы не проверяли."
    )


def external(r, rus):
    r.page("6   Результаты", "6.5   Адаптивный поиск в RusBEIR")
    r.paragraph(
        "При большем корпусе проверяем гипотезу, что бюджет реранкинга выгоднее распределять "
        "по уверенности модели. В первом варианте при отрыве двух лучших оценок Blend не менее "
        "0,35 сохраняем их порядок. В противном случае BGE-reranker-v2-m3 [13] обрабатывает "
        "шесть разных абзацев. Итоговый балл равен логиту BGE плюс 4 × Blend. "
        "При ранжировании одинаковых текстов используем один прогноз для всех их ID."
    )
    r.paragraph(
        "После первого прогона добавили расширение. Если максимальный логит шести пар ниже 0, "
        "проверяем 50 кандидатов, если от 0 до 2, не включая 2, — двадцать. При логите от 2 сохраняем глубину 6. "
        "Вариант с обучением на уверенных запросах использует линейный реранкер на десяти "
        "кандидатах Blend. Для шести кандидатов складывает логиты реранкера и BGE. "
        "При расширении обе системы используют одну и ту же формулу с Blend."
    )
    methods = [
        ("stem", "BM25 со стеммингом"),
        ("e5", "E5-small"),
        ("blend", "Blend"),
        ("bge_only", "Выборочно BGE без Blend¹"),
        ("cascade", "Выборочно BGE + Blend"),
        ("expanded", "+ расширение до 20 / 50"),
        ("linear", "RRF + линейный реранкер"),
        ("joint", "Линейный реранкер + BGE"),
        ("joint_expanded", "+ расширение до 20 / 50"),
    ]
    r.table(
        ["Метод", "Обучение²", "nDCG по ID", "Hit@10, %", "Текст@1, %"],
        [
            [
                name,
                "да" if i >= 6 else "нет",
                f(rus["methods"][k]["ndcg10"], 5),
                pct(rus["methods"][k]["hit10"]),
                pct(rus["methods"][k]["text_hit1"]),
            ]
            for i, (k, name) in enumerate(methods)
        ],
        [2.85, 1.15, 1.3, 1.2, 1.3],
        (5, 8),
        step=19,
    )
    r.small(
        "Табл. 9. Официальная метрика nDCG@10 учитывает один ID. Текст@1 засчитывает любую идентичную копию. ¹ Blend по-прежнему отбирает кандидатов. ² Обучение на train SberQuAD в рамках нашей работы."
    )
    r.section("6.6   Цена расширения и пределы сравнения")
    r.paragraph(
        "На 3 258 из 5 036 вопросов BGE не запускался. Для 1 413 вопросов хватило шести пар, "
        "для 233 понадобилось 20, для 132 — 50. Всего это <b>19 738 пар</b>, в среднем 3,92 на запрос. "
        "Постоянная глубина 20 потребовала бы 100 720 пар. Сокращение числа пар на 80,4% "
        "не означает такое же снижение задержки."
    )
    r.paragraph(
        "Без обучения на SberQuAD расширение подняло nDCG@10 с 0,70554 до <b>0,71057</b>. "
        "Прирост составил 0,00504, 95% ДИ от 0,00353 до 0,00661. В 53 случаях ранг улучшился, "
        "в 11 ухудшился. По сравнению с 0,70903 из [6] разрыв равен 0,00154. "
        "Для чужой системы доступны только агрегаты. Парную значимость этого разрыва оценить нельзя."
    )
    r.paragraph(
        "В отдельной таблице rusBEIR-lite [15] у Giga-Embeddings-instruct nDCG@10 выше "
        "(0,72335). По Recall@10 наш вариант без дообучения получил 0,98491 против максимума "
        "0,98411 в [15]. Разница эквивалентна четырём вопросам. Состав пар, бюджет и обработка "
        "равных оценок у внешних систем могут отличаться."
    )
    r.small(
        "Проверка по ID выполнена также через pytrec_eval. Из-за дублей при идеальной сортировке текстов с фиксированным разрешением ничьих nDCG@10 по ID составил бы 0,73320. Это свойство протокола, а не нормировочный коэффициент."
    )


def bibliography(r):
    r.page("Литература и материалы", "Литература и материалы")
    links = [
        (
            "Efimov P., Chertok A., Boytsov L., Braslavski P. (2020).",
            "SberQuAD – Russian Reading Comprehension Dataset. Description and Analysis.",
            "https://arxiv.org/abs/1912.09723",
        ),
        (
            "Robertson S., Zaragoza H. (2009).",
            "The Probabilistic Relevance Framework. BM25 and Beyond.",
            "https://doi.org/10.1561/1500000019",
        ),
        (
            "Wang L. et al. (2024).",
            "Multilingual E5 Text Embeddings. A Technical Report.",
            "https://arxiv.org/abs/2402.05672",
        ),
        (
            "Cormack G., Clarke C., Buettcher S. (2009).",
            "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.",
            "https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf",
        ),
        (
            "Kovalev G. et al. (2025).",
            "Wikipedia-based Datasets in Russian Information Retrieval Benchmark RusBEIR.",
            "https://arxiv.org/abs/2511.05079",
        ),
        (
            "RusBEIR. Hugging Face Space, снимок 2d78ee5.",
            "Результаты SberQuad-retrieval и rus-XQuAD.",
            "https://huggingface.co/spaces/kaengreg/rusBEIR/resolve/2d78ee50b9e6b1d4075f18606dd0965686af3d81/data/results.jsonl",
        ),
        (
            "Nogueira R., Cho K. (2019).",
            "Passage Re-ranking with BERT.",
            "https://arxiv.org/abs/1901.04085",
        ),
        (
            "Katharopoulos A. et al. (2020).",
            "Transformers are RNNs. Fast Autoregressive Transformers with Linear Attention.",
            "https://proceedings.mlr.press/v119/katharopoulos20a.html",
        ),
        (
            "Lewis P. et al. (2020).",
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.",
            "https://arxiv.org/abs/2005.11401",
        ),
        (
            "kuznetsoffandrey, Hugging Face Datasets.",
            "SberQuAD, версия deb870e.",
            "https://huggingface.co/datasets/kuznetsoffandrey/sberquad/tree/deb870ee29b280657470f2c3851e9b23899fdbc3",
        ),
        (
            "Исходная курсовая работа.",
            "Репозиторий vector_search, коммит f00892f.",
            REPO + "/tree/f00892f71e61d76b8ad5115d48a5b3f3ee52a228",
        ),
        (
            "Сравнение механизмов внимания.",
            "EffDL_AttentionBenchmark, реализация слоя.",
            "https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/a4d30c0de965e82f933afe4046013d19b8398b64/layerbench/fla_layers.py",
        ),
        (
            "Beijing Academy of Artificial Intelligence.",
            "Многоязычный BGE-reranker-v2-m3.",
            "https://huggingface.co/BAAI/bge-reranker-v2-m3",
        ),
        (
            "Yao S. et al. (2023).",
            "ReAct. Synergizing Reasoning and Acting in Language Models.",
            "https://arxiv.org/abs/2210.03629",
        ),
    ]
    links.append(
        (
            "RusBEIR-lite, версия a8fb725.",
            "49 прогонов на SberQuad-retrieval и rus-XQuAD.",
            get("tables")["rusBEIR-lite"]["source"],
        )
    )
    for n, (author, title, url) in enumerate(links, 1):
        r.paragraph(
            f"<b>[{n}]</b> {author} {link(url, title)}", size=11.2, line=14.1, gap=8, justify=False
        )
    r.section("Данные, модели и условия воспроизведения")
    r.paragraph(
        "Исходные файлы RusBEIR  ·  "
        + link("https://huggingface.co/datasets/kaengreg/sberquad-retrieval", "корпус и вопросы")
        + "  ·  "
        + link("https://huggingface.co/datasets/kaengreg/sberquad-retrieval-qrels", "релевантность")
        + "  ·  "
        + link(
            "https://github.com/usnistgov/trec_eval/blob/master/form_res_rels.c",
            "порядок при ничьих",
        )
        + ".",
        justify=False,
    )
    r.paragraph(
        "Читатели в формате GGUF  ·  "
        + link("https://huggingface.co/Qwen/Qwen3-8B-GGUF", "Qwen3-8B")
        + "  ·  "
        + link("https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF", "Qwen3.6-27B")
        + "  ·  "
        + link("https://huggingface.co/unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B")
        + ".",
        justify=False,
    )
    r.paragraph(
        "Веса энкодеров  ·  "
        + link("https://huggingface.co/intfloat/multilingual-e5-small", "multilingual-e5-small")
        + "  ·  "
        + link(
            "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "MiniLM-L12",
        )
        + "  ·  "
        + link("https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2", "MS MARCO MiniLM-L6")
        + ".",
        justify=False,
    )
    r.small(
        "Дополнительные работы  ·  "
        + link("https://arxiv.org/abs/2412.06464", "Gated DeltaNet")
        + "  ·  "
        + link("https://arxiv.org/abs/2611.10405", "Yuanbao-Reranker")
        + "  ·  "
        + link("https://arxiv.org/abs/2609.12913", "EuroDense")
        + "  ·  "
        + link("https://arxiv.org/abs/1910.11856", "XQuAD")
        + "  ·  "
        + link("https://arxiv.org/abs/2501.11929", "ALoFTRAG")
    )
    r.small(
        "Повторное ранжирование  ·  "
        + link("https://aclanthology.org/2024.emnlp-main.491/", "FIRST")
        + "  ·  "
        + link("https://arxiv.org/abs/2310.07712", "Found in the Middle")
        + "  ·  "
        + link("https://huggingface.co/sergeyzh/rubert-mini-frida", "rubert-mini-frida")
        + "  ·  "
        + link("https://huggingface.co/datasets/kaengreg/rus-xquad-qrels", "rus-XQuAD dev")
    )
    r.section("Как проверить результат")
    r.paragraph(
        "Команда <b>python -m src.experiment.verify</b> пересчитывает метрики по сохранённой выдаче. "
        "С опцией --with-text проверяет границы цитат по локальным файлам SberQuAD. "
        "Для блоков EffDL используйте <b>python -m src.effdl.verify</b>. Для пересчёта по файлам TREC на rus-XQuAD достаточно <b>python scripts/audit_xquad.py</b> и доступа к Hugging Face. "
        "Логиты реранкеров и журналы обучения позволяют проверить происхождение оценок без повторной генерации."
    )
    r.small(
        "Электронные источники проверены 28 декабря 2026 года. Ревизии, параметры запуска и контрольные суммы записаны в коде. Материалы курса и примеры работ ODS приведены в docs/literature.md."
    )


def readers(r, qa):
    r.page("6   Результаты", "6.7   Какую Qwen выбрать для чтения")
    selection = get("selection")
    models = [
        ("qwen3-8b", "Qwen3-8B", "Q8_0"),
        ("qwen3.6-27b", "Qwen3.6-27B", "Q4_K_M"),
        ("qwen3.8-27b", "Qwen3.8-27B", "UD-IQ3_S"),
    ]
    readers = {name: get("reader_" + name)["metrics"] for name, _, _ in models}
    chosen = selection["selected"]
    pos = next(i for i, row in enumerate(models) if row[0] == chosen)
    r.paragraph(
        "Читатель получает эталонный абзац, поэтому качество поиска на выбор модели не влияет. "
        "Запускаем три GGUF через один и тот же llama.cpp b10809. Целевая метрика — средний "
        "токенный F1. При равенстве выбираем больший EM, затем меньшее число пустых ответов."
    )
    r.table(
        ["Читатель", "Квантование", "EM, %", "F1, %", "Отказы"],
        [
            [
                title,
                quant,
                pct(readers[name]["em"]),
                pct(readers[name]["f1"]),
                readers[name]["abstain"],
            ]
            for name, title, quant in models
        ],
        [1.8, 1.55, 1, 1, 1],
        (pos,),
        step=19,
    )
    r.small(
        "Табл. 10. Выбор модели по отдельным 128 вопросам train. Пустые и неподтверждённые ответы получают ноль. Сравниваются конкретные локальные файлы с разными уровнями квантования."
    )
    runner = sorted(readers, key=lambda k: readers[k]["f1"], reverse=True)[1]
    diff = selection["selected_minus_f1"][runner]
    r.paragraph(
        f"Наибольший F1 у <b>{models[pos][1]} {models[pos][2]}</b>. Разрыв с ближайшим вариантом "
        f"составил {pct(diff['delta'])} п. п. При парном bootstrap по вопросам 95% ДИ "
        f"{ci(diff)} Выбор по этой подвыборке не доказывает превосходства одной версии Qwen "
        "при других способах квантования, запросах или предметных областях."
    )
    r.section("6.8   Сквозная проверка")
    m = qa["methods"]
    ext = get("rusbeir_qa")["methods"]
    local = [
        ("legacy", "Исходный гибрид"),
        ("stem", "BM25 со стеммингом"),
        ("linear", "RRF + линейный реранкер"),
        ("oracle", "Эталонный абзац"),
    ]
    overall = [
        [title, pct(m[k]["hit1"]), pct(m[k]["em"]), pct(m[k]["f1"]), m[k]["abstentions"]]
        for k, title in local
    ]
    overall.extend(
        [
            [
                title,
                pct(ext[k]["same_text"]),
                pct(ext[k]["em"]),
                pct(ext[k]["f1"]),
                ext[k]["abstentions"],
            ]
            for k, title in [
                ("expanded", "RusBEIR, расширение"),
                ("joint_expanded", "RusBEIR, совместная модель"),
            ]
        ]
    )
    r.table(
        ["Источник для Qwen", "Текст@1, %", "EM, %", "F1, %", "Отказы"],
        overall,
        [3, 1.4, 1, 1, 1],
        (2, 5),
        step=19,
    )
    r.small(
        "Табл. 11. Одни и те же 512 вопросов validation, один абзац на входе. Первые три строки относятся к 3 971 тексту, последние две — к 17 474 ID. При заданном абзаце Текст@1 равен 100% по построению."
    )
    change = qa["linear_minus"]["legacy"]["f1"]
    r.paragraph(
        f"При одинаковом читателе {models[pos][1]} переход от исходного гибрида к RRF с обученным "
        f"реранкером изменил F1 на <b>+{pct(change['delta'])} п. п.</b>, 95% ДИ {ci(change)} "
        f"F1 вырос у {change['wins']} ответов и снизился у {change['losses']}. "
        f"Разрыв до контрольного чтения составляет {pct(m['oracle']['f1'] - m['linear']['f1'])} п. п. "
        "Отнесение всего оставшегося разрыва до 100% к поиску завышало бы его вклад."
    )
    prev = get("qwen36/qa")["methods"]["linear"]
    contrast = get("reader_delta")
    effect = contrast["left_minus_right"]["linear"]["f1"]
    r.paragraph(
        f"При тех же источниках после линейного реранкера Qwen3.6-27B получила F1 {pct(prev['f1'])}%. "
        f"Разница Qwen3.8 и Qwen3.6 равна {pct(effect['delta'])} п. п., 95% ДИ {ci(effect)} "
        f"Единицей повторного отбора служит один из {contrast['passages']} эталонных абзацев. "
        "Эта проверка не участвовала в первоначальном выборе модели."
    )
    r.small(
        "На 512 вопросах оценивается качество всей системы. Сравнение с BERT из таблицы 1 в качестве соревнования читателей некорректно из-за разных выборок и условий."
    )


def diagnostics(r):
    r.page("6   Дополнительный эксперимент", "6.9   Что происходит на новых вопросах")
    diagnostic = get("questions64")
    stats = diagnostic["summary"]
    methods = stats["methods"]
    r.paragraph(
        "Проверим, как системы отвечают на вопросы, которых не было в SberQuAD. Мы исключили "
        "из пула для разметки 493 источника сквозного теста. Из оставшихся 3 478 абзацев "
        "случайно выбрали 64 разных текста с seed 94562. В индексе сохранили все 3 971 абзац."
    )
    r.paragraph(
        "Codex получил тексты четырьмя группами по 16 и составил по одному вопросу и одному "
        "дословному ответу к каждому. Требовалось назвать сущность, сформулировать вопрос своими "
        "словами и сделать его понятным без абзаца. До запуска поиска мы проверили, что ответ "
        "входит в текст ровно один раз, а нормализованных совпадений вопросов с SberQuAD нет. "
        "Медианная длина вопроса — 12 слов, ответа — 2 слова."
    )
    r.small(
        "Абзац 2556  ·  Как прозвали старый второй корт Уимблдона, где часто проигрывали фавориты? Эталон — «Кладбище чемпионов»."
    )
    rows = [
        ("legacy", "Исходный гибрид"),
        ("stem", "BM25 со стеммингом"),
        ("e5", "Многоязычный E5"),
        ("rrf", "Гибридный RRF"),
        ("blend", "Слияние оценок"),
        ("linear", "RRF + линейный реранкер"),
        ("adaptive", "BGE + линейный реранкер"),
        ("agent", "Тематический агент"),
    ]
    r.table(
        ["Система", "Верно", "Hit@1, %", "EM, %", "F1, %", "Отказы"],
        [
            [
                title,
                methods[k]["correct"],
                pct(methods[k]["hit1"]),
                pct(methods[k]["em"]),
                pct(methods[k]["f1"]),
                methods[k]["abstain"],
            ]
            for k, title in rows
        ],
        [3.4, 1, 1.25, 1.05, 1.05, 1.05],
        (5,),
        step=18,
        size=9.9,
    )
    r.small(
        "Табл. 12. Во всех строках Qwen3.8-27B извлекает ответ из одного выбранного абзаца. Колонка «Верно» показывает число правильных первых источников из 64. Выделена основная система из таблицы 5."
    )
    diff = stats["linear_minus_legacy"]
    r.section("Вклад поиска и цена повторного запроса")
    r.paragraph(
        f"По сравнению с прежним гибридом линейный реранкер исправил {diff['wins']} ошибок выбора "
        f"источника. Новых ошибок — {diff['losses']}. Разница Hit@1 составила {pct(diff['delta'])} п. п., "
        f"95% ДИ {ci(diff)} Одно попадание меняет оценку на 1,56 п. п."
    )
    r.paragraph(
        f"BGE обработал {stats['bge_pairs']} пары. Агент [14] вызвал планировщик 64 раза и ещё "
        f"{stats['extra_searches']} раз при уточнении внутри темы. У него верных источников — "
        f"{methods['agent']['correct']}, у базовой смеси BM25 и E5 — {methods['blend']['correct']}."
    )
    r.paragraph(
        "Каскад BGE выбрал верно все 64 источника, но только 52 ответа совпали точно. "
        "В вопросе о сессиях верховных советов линейный реранкер выбрал абзац 3318. "
        "Каскад проверил 50 пар и нашёл абзац 803 с ответом «не чаще двух раз в год»."
    )
    local = get("local_cascade")
    qa = get("local_cascade_qa")["metrics"]
    change = local["hit1_minus"]["linear"]
    r.section("Перенос каскада на все 5 036 вопросов")
    r.paragraph(
        "Сохранили пороги и проверили каскад на основном корпусе. "
        f"При {number(local['pairs'])} проверенных парах Hit@1 составил {pct(local['metrics']['hit1'])}%. "
        f"Разница с линейным реранкером равна {pct(change['delta'])} п. п., 95% ДИ {ci(change)} "
        f"На тех же 512 вопросах Qwen3.8 получила EM {pct(qa['em'])}% и F1 {pct(qa['f1'])}%. "
        "Сравнение носит исследовательский характер."
    )
    r.small(
        "В data/questions64.jsonl сохранены 64 вопроса и границы ответов. Разметку ИИ не проверяли независимые эксперты. Этот набор не включён в метрики SberQuAD."
    )


ARCH = [
    ("pointwise", "Без смешивания слов"),
    ("full_attn", "MHA"),
    ("linear_attn", "Линейное внимание"),
    ("gated_deltanet", "Gated DeltaNet"),
    ("hybrid", "GDN → MHA"),
]


def effdl(r):
    r.page("6   Перенос EffDL", "6.10   От запоминания к извлечению ответа")
    orig = "https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/a4d30c0de965e82f933afe4046013d19b8398b64/results/REPORT.md"
    r.paragraph(
        "В разделе 6.3 реранкер видел последовательность абзацев. Здесь модель читает "
        "последовательность слов. Проверяем две гипотезы. Может ли память, которая извлекает "
        "значение по ключу, точнее находить границы ответа? Поможет ли она также выбрать документ "
        "среди похожих кандидатов?"
    )
    r.paragraph(
        "Выбор архитектуры подсказал " + link(orig, "исходный эксперимент EffDL") + ". "
        "После обучения на длине 256 точность Gated DeltaNet (GDN) на длине 2 048 достигла "
        "99,7% в задаче поиска значения по ключу (MQAR) и 99,6% при выборочном копировании. "
        "Перенесли код двух блоков SynthLM и оба генератора. Ядра FLA заменили операциями "
        "PyTorch, доступными на CPU и Metal. Веса для русских текстов обучили заново. Полный бенчмарк и перенос ядра описаны в разделах 6.23–6.25."
    )
    r.section("Что хранит слой")
    r.paragraph(
        "Обычное многоголовое внимание (MHA) обращается ко всем доступным ключам и значениям. "
        "Линейный слой накапливает внешние произведения после преобразования ключа "
        "φ(k) = ELU(k) + 1. В "
        + link("https://arxiv.org/abs/2412.06464", "Gated DeltaNet")
        + " состояние сначала ослабляется, затем сеть записывает в него поправку."
    )
    r.paragraph(
        "A = exp(g) S,        S′ = A + β k (v − A<super>T</super>k)<super>T</super>,        o = (S′)<super>T</super>q / √d.",
        13,
        18,
        8,
        "Serif Italic",
        NAVY,
        False,
        58,
    )
    r.paragraph(
        "Здесь S — матрица памяти одной головы, k — ключ, v — новое значение, q — запрос. "
        "Коэффициент β управляет записью. Если старое значение A<super>T</super>k уже верно, добавка равна нулю. "
        "GDN также включает короткую свёртку и выходной затвор, поэтому эффект относится ко всему блоку."
    )
    r.section("Контрольная репликация на коротких последовательностях")
    syn = get("effdl_synthetic")
    data = {(x["task"], x["arch"]): x["test"] for x in syn["runs"]}
    lines = []
    for key, name in [("freq", "Частое значение"), *ARCH[1:4]]:
        vals = []
        for task in ("mqar", "selective_copy"):
            t = syn["frequent_value"][task] if key == "freq" else data[task, key]
            vals += [f(100 * t[str(n)]["accuracy"], 1) for n in (64, 128, 256)]
        lines.append([name, *vals])
    r.table(
        ["Модель", "MQAR 64", "128", "256", "Копия 64", "128", "256"],
        lines,
        [2.35, 1.08, 0.83, 0.83, 1.08, 0.83, 0.83],
        (3,),
        step=19,
        size=9.8,
    )
    r.small(
        "Табл. 13. Точность по 4 096 целевым токенам в каждой ячейке, %. Обучение на 64 позициях. "
        "Тест на 128 и 256 проверяет перенос на более длинную последовательность."
    )
    r.paragraph(
        "В MQAR четыре пары и четыре запроса, словарь из 64 символов. Во второй задаче "
        "нужно воспроизвести четыре выделенных элемента из словаря размера 16. Два слоя ширины 128, "
        "четыре головы, пакет 32, 4 000 шагов, один seed, общий пиковый шаг 0,001. "
        "Режим короче исходного GPU-теста с подбором шага. Провал MHA в MQAR характеризует "
        "данный режим обучения и не устанавливает предел архитектуры."
    )
    r.small(
        "Формулы, тесты эквивалентности и различия реализаций приведены в docs/effdl_port.md. Выходы по задачам и длинам сохранены в results/effdl_synthetic.json."
    )


def span_study(r):
    r.page("6   Перенос EffDL", "6.11   Где начинается и заканчивается ответ")
    r.paragraph(
        "Каждая модель получает вопрос и первые 128 слов эталонного абзаца. Замороженный "
        "multilingual-e5-small кодирует пару целиком, до 512 субтокенов. Для слова берём вектор "
        "первого субтокена и восемь числовых признаков. Обрезаем текст до вызова E5. "
        "Последующие блоки каузальны, но E5 уже учитывает правый контекст."
    )
    r.paragraph(
        "По двум выходным оценкам на слово выбираем непрерывный фрагмент с максимальной "
        "суммой логитов начала и конца длиной до 24 слов. В обучение вошли 14 346 из 15 000 "
        "примеров с подходящими границами. Пропуски в validation остаются в знаменателе. "
        "Минимизируем среднюю кросс-энтропию двух границ. AdamW, пакет 64, 900 шагов за 4 эпохи, "
        "максимальный шаг 0,001, разогрев 10%, финальное снижение за 15% шагов."
    )
    spans = get("effdl/span_results")
    methods = spans["validation_128"]["methods"]
    matched = get("effdl/matched")
    rows = []
    for arch, name in [*ARCH[:3], ("matched", "MHA, FFN 330"), *ARCH[3:]]:
        rec = matched if arch == "matched" else methods[arch]
        rows.append(
            [
                name,
                number(get("effdl/" + arch + "_42")["params"]),
                *[pct(x[1]) for x in rec["individual"]],
                pct(rec["em"]),
                pct(rec["f1"]),
            ]
        )
    r.table(
        ["Архитектура", "Параметры", "F1 42", "F1 43", "F1 44", "EM", "F1"],
        rows,
        [2.42, 1.36, 0.88, 0.88, 0.88, 0.86, 0.86],
        (4,),
        size=9.7,
    )
    r.small(
        "Табл. 14. Метрики в процентах на всех 5 036 вопросах. Три средних столбца — F1 независимо обученных моделей с seed 42, 43 и 44. Два последних — результат усреднения логитов. Число параметров исключает общий замороженный E5."
    )
    g = methods["gated_deltanet"]["vs_full_attention"]
    ctrl = matched["gdn_minus_matched"][-1]
    r.section("Объясняется ли выигрыш числом параметров?")
    r.paragraph(
        f"GDN опередила стандартное MHA по F1 на <b>{pct(g['delta'])} п. п.</b>, 95% ДИ {ci(g)} "
        f"На {number(g['wins'])} вопросах F1 вырос, на {number(g['losses'])} снизился. "
        "В дополнительном контроле расширили промежуточный слой MHA с 256 до 330, оставив "
        f"разницу в 68 параметров. Преимущество GDN составило {pct(ctrl['delta'])} п. п., "
        f"95% ДИ {ci(ctrl)} Знак разницы сохранился во всех трёх парных запусках."
    )
    strong = get("strong_qa")["summary"]
    r.section("Сравнение со специализированным читателем")
    r.paragraph(
        "На тех же 128 словах "
        + link(
            "https://huggingface.co/MilyaShams/rubert-russian-qa-sberquad",
            "RuBERT, дообученный на SberQuAD",
        )
        + f", получил F1 {pct(strong['oracle128']['f1'])}%. С полным абзацем — {pct(strong['oracle']['f1'])}%. "
        "У него другие данные обучения и разбиение на субтокены. Мы не можем исключить пересечение "
        "внешнего обучения с нашими примерами. Этот контроль показывает масштаб разрыва с готовой моделью."
    )
    r.small(
        "Для RuBERT используем окна по 512 субтокенов с перекрытием 96 и ищем фрагмент длиной до 30 субтокенов. В обеих системах оцениваем текст исходной цитаты одной функцией."
    )


def lengths(r):
    r.page("6   Перенос EffDL", "6.12   Чем помогает более длинное окно")
    r.paragraph(
        "В большем окне чаще встречается сам ответ. Чтобы отделить этот эффект от способности "
        "модели выбрать нужные слова, повторяем тест на общей подвыборке. В ней хотя бы один "
        "эталонный ответ можно точно извлечь при каждой из четырёх длин. Веса после обучения на "
        "128 словах фиксированы. При смене окна заново вычисляем признаки E5."
    )
    coverage = get("effdl/coverage")
    spans = get("effdl/span_results")
    series = []
    for n, s in coverage["windows"].items():
        m = spans["validation_" + n]["methods"]
        series.append(
            [
                n,
                pct(s["reachable_rate"]),
                *[pct(m[k]["f1"]) for k in ("full_attn", "linear_attn", "gated_deltanet")],
                *[pct(s["common_ensemble"][k]["f1"]) for k in ("full_attn", "gated_deltanet")],
            ]
        )
    r.table(
        ["Слов", "Достижимо", "MHA", "Линейное", "GDN", "MHA общ.", "GDN общ."],
        series,
        [0.83, 1.4, 0.93, 1.2, 0.95, 1.25, 1.25],
        (2,),
        size=9.8,
    )
    r.small(
        "Табл. 15. Доля достижимых ответов и F1, %. Первые три оценки качества относятся ко всем 5 036 вопросам. В последних двух столбцах одни и те же 2 171 вопрос к 1 971 абзацу."
    )
    r.paragraph(
        "При расширении окна с 32 до 256 слов F1 GDN вырос с 30,41 до 57,33% на полной "
        "выборке и снизился с 63,72 до 59,51% на общей. Вторая группа смещена в сторону ранних "
        "ответов. Для неё увеличение окна добавляет и отвлекающие слова, и новый контекст E5. "
        "Изменение отрыва GDN от MHA составляет −0,45 п. п. с 95% ДИ от −1,58 до +0,66. "
        "Убедительной зависимости преимущества GDN от длины мы не обнаружили."
    )
    r.section("Скорость и состояние двух блоков")
    prof = get("effdl/profile")
    rows = []
    for n in (32, 128, 256, 512, 1024, 2048):
        records = [prof["times"][str(n)][m] for m in ("full_attn", "gated_deltanet")]
        rows.append(
            [
                number(n),
                *[
                    f(x[mode]["median_ms"])
                    for mode in ("forward", "forward_backward")
                    for x in records
                ],
                *[number(x["state_bytes"] // 1024) for x in records],
            ]
        )
    r.table(
        ["Длина", "MHA", "GDN", "MHA F+B", "GDN F+B", "MHA КиБ", "GDN КиБ"],
        rows,
        [0.98, 0.9, 0.9, 1.17, 1.17, 1.18, 1.18],
        (1,),
        step=19,
        size=9.8,
    )
    r.small(
        "Табл. 16. Медиана времени в мс. Прямой проход по 35 повторам, прямой с обратным (F+B) по 20. Последние столбцы — размер состояния для продолжения последовательности. Пиковое потребление памяти процесса не измерялось."
    )
    r.paragraph(
        "Apple M5 Pro, CPU, два потока, FP32, пакет 1, пять прогревочных запусков. Входы случайные. "
        "Состояние GDN остаётся постоянным, но на этих длинах реализация MHA быстрее. "
        f"Даже на длине 128 подготовка признаков E5 для реальных пар занимает {f(prof['e5_real_128']['median_ms'])} мс "
        "по медиане 64 наблюдений. Линейная сложность одного слоя не распространяется на всю систему."
    )
    r.small(
        "Разбор механизма и работ о переносе синтетических тестов на поиск приведён в docs/attention_research.md. Таблицы получены из span_results.json, coverage.json и profile.json в results/effdl."
    )


def competition(r):
    r.page("6   Выбор документа", "6.13   Равные списки кандидатов")
    c = get("competitive")
    doc = get("effdl/document_results")
    r.paragraph(
        "Заморозили первую ступень и выделили 1 295 запросов, у которых отрыв лидера смеси "
        "меньше 0,35. Для каждого сравнили первые шесть документов. На остальных 3 741 запросе "
        "порядок определяет одна и та же обученная сеть. Поэтому на отложенных для реранкинга "
        "вопросах различия виднее, чем по всему корпусу."
    )
    r.paragraph(
        "Для EffDL обучили новые веса на 15 000 парах. В каждой паре сопоставляем эталонный текст "
        "с лучшим неразмеченным кандидатом RRF. Сворачиваем разности двух логитов по позициям "
        "через логарифм среднего экспонент. Суммируем двоичную и парную логистическую потери. "
        "Две эпохи, прежние три seed, усреднение оценок. Лимит — первые 128 слов."
    )
    systems = [
        ("blend", "Сохранить порядок смеси"),
        *ARCH,
        ("BGE", "BGE-reranker-v2-m3"),
        ("Yuanbao", "Yuanbao-Reranker-0.6B"),
        ("Yuanbao+linear", "Yuanbao + реранкер списка"),
        ("BGE+linear", "BGE + реранкер списка"),
        ("adaptive", "Каскад с расширением"),
    ]
    rows = []
    for k, n in systems:
        m = c["methods"][k]
        count = (
            0 if k == "blend" else get("local_cascade")["pairs"] if k == "adaptive" else c["pairs"]
        )
        rows.append([n, number(count), pct(m["routed_hit1"]), pct(m["hit1"]), pct(m["mrr10"])])
    r.table(
        ["Правило для сложных запросов", "Пар", "Hit@1 слож.", "Hit@1 все", "MRR@10"],
        rows,
        [2.93, 0.89, 1.12, 1, 1],
        (4, 9, 10),
        size=9.6,
        step=18.5,
    )
    r.small(
        "Табл. 17. Метрики в процентах. MRR@10 рассчитан по всем 5 036 вопросам. Парой считаем один уникальный для запроса вход модели независимо от размера ансамбля. В последней строке список расширяется до 20 или 50."
    )
    r.paragraph(
        "Для "
        + link("https://arxiv.org/abs/2611.10405", "Yuanbao (Xu и соавт., 2026)")
        + " используем инструкцию web_search и разность логитов yes и no. BGE обрезает пару до 512 "
        "субтокенов. Модели видят одинаковые документы, но длина входа и затраты на пару различаются. "
        "У вариантов с реранкером списка складываем логиты без настройки коэффициентов."
    )
    delta = doc["gated_deltanet"]["routed_vs_full"]
    diff = c["methods"]["Yuanbao"]["hit1_minus_bge"]
    r.paragraph(
        "Разница GDN и MHA на сложных запросах равна "
        f"{pct(delta['delta'])} п. п., 95% ДИ {ci(delta)} Обе модели уступили исходной смеси. "
        f"По всем вопросам Yuanbao опередил BGE без добавок на {pct(diff['delta'])} п. п., 95% ДИ "
        f"{ci(diff)} При таком интервале нельзя уверенно выбрать один из двух кросс-энкодеров."
    )
    r.small(
        "Числа для общей шестёрки воспроизводит src.experiment.comparison. Логиты из results/yuanbao.npz и results/effdl/routed_*.npy позволяют проверить каждую перестановку."
    )


def ties_study(r):
    r.page("6   Сопоставимость оценок", "6.14   Какой вклад в метрику вносит ID")
    tie = get("ties")
    h = get("harrier")
    r.paragraph(
        "В "
        + link("https://arxiv.org/pdf/2609.12913#page=18", "таблице 7 Dadas и соавт. (2026)")
        + " на SberQUAD-retrieval указаны nDCG@10 0,8642 у Harrier-OSS-v1-0.6B, 0,8701 у "
        "Pplx-Embed-v1-0.6B и 0,8662 у EuroDense-435M. Все три числа превышают наш условный "
        "предел 0,73320. Проверили, насколько сам способ разрешения ничьих влияет на результат."
    )
    r.paragraph(
        "Зафиксировали десять лучших разных текстов. В каждой группе полных копий "
        "меняли только порядок ID. Для равномерной перестановки вычисляли точное среднее "
        "по всем возможным позициям размеченной копии. В последней строке пересчитывали "
        "релевантность на уровне текста после удаления копий."
    )
    rows = []
    for k, label in [
        ("str_desc", "Строки по убыванию, trec_eval"),
        ("str_asc", "Строки по возрастанию"),
        ("int_desc", "Числа по убыванию"),
        ("int_asc", "Числа по возрастанию"),
        ("expected_uniform", "Случайный порядок, ожидание"),
        ("deduplicated", "Один ID на текст"),
    ]:
        rows.append(
            [
                label,
                *[f(tie[name][k], 5) for name in ("stem", "harrier", "joint_expanded", "oracle")],
            ]
        )
    r.table(
        ["Порядок копий", "BM25", "Harrier", "Каскад", "Идеал"],
        rows,
        [2.85, 1, 1, 1, 1],
        (0,),
        step=19,
    )
    r.small(
        "Табл. 18. nDCG@10 при одинаковой выдаче текстов в каждом столбце. «Идеал» ставит правильный текст первым, сохраняя тот же порядок его копий. Последняя строка меняет единицу оценки."
    )
    r.paragraph(
        "Пример для пары одинаковых текстов с одним размеченным ID. Если эта копия стоит первой, "
        "её вклад в nDCG равен 1. Если второй, он падает до 1 / log2(3) ≈ 0,631. "
        "При этом для читателя вопрос и весь текст остаются прежними."
    )
    r.section("Прямое сравнение с Harrier")
    r.paragraph(
        "Запустили "
        + link(
            "https://huggingface.co/microsoft/harrier-oss-v1-0.6b", "Microsoft Harrier-OSS-v1-0.6B"
        )
        + " с официальным префиксом web_search_query и L2-нормировкой последнего непустого вектора. "
        f"На 3 971 тексте Hit@1 составил {pct(h['local']['hit1'])}%. На 17 474 ID разница nDCG@10 "
        f"между нашим каскадом и Harrier равна {f(h['rus']['adaptive_minus_ndcg10']['delta'], 5)} "
        "при общем протоколе trec_eval. В первом случае сравниваются разные по стоимости "
        "системы, во втором к этому добавляется влияние копий."
    )
    r.paragraph(
        "У одного и того же каскада nDCG@10 меняется с 0,61401 до 0,96637 при смене направления "
        "сортировки числовых ID. По одному опубликованному числу невозможно восстановить "
        "процедуру другой работы. Мы не выбираем более выгодное правило и оставляем основной "
        "метрикой результат trec_eval."
    )
    r.small(
        "В results/ties.json сохранены все шесть вариантов. В src/experiment/ties.py есть независимая сверка столбца trec_eval с рангами ID из исходных прогонов."
    )


def reference_study(r):
    r.page("6   Воспроизведение протокола", "6.15   Сравнение на одной выборке")
    d = get("ods")
    r.paragraph(
        "В открытом проекте "
        + link(d["source"], "rag-qa-ru")
        + " использованы те же 3 971 уникальный абзац. Мы повторили выбор 2 000 вопросов validation "
        "без возвращения с random_state=42, затем взяли первые 500 из них. Первые 30 вопросов "
        "совпали с опубликованным CSV. По остальным вопросам доступны алгоритм отбора и агрегаты."
    )
    rows = []
    for n in ("2000", "500"):
        s = d["subsets"][n]
        for m, name in [
            (
                list(s["published"].values())[-1],
                "RRF публикации" if n == "2000" else "RRF + BGE, топ-20",
            ),
            (s["local"]["linear"], "Наш RRF + сеть"),
            (s["local"]["cascade"], "Наш каскад"),
        ]:
            rows.append(
                [
                    name,
                    number(int(n)),
                    *[f(m[k], 4) for k in ("Recall@1", "Recall@5", "Recall@10", "MRR@10")],
                ]
            )
    r.table(
        ["Система", "Вопросов", "R@1", "R@5", "R@10", "MRR@10"],
        rows,
        [2.21, 1.12, 0.93, 0.93, 0.93, 1.1],
        (2, 5),
        step=20,
    )
    r.small(
        "Табл. 19. R обозначает Recall. У внешнего RRF на 2 000 вопросах нет второй ступени. Кросс-энкодер внешней системы оценивался только на 500. Внешние числа взяты из reports/retrieval_metrics.json закреплённой ревизии."
    )
    sub = d["subsets"]["500"]
    r.section("Когда дополнительная проверка не меняет Hit@1")
    r.paragraph(
        f"Обе системы с BGE нашли правильный абзац первым в 486 случаях из 500. Наш каскад передал "
        f"кросс-энкодеру {sub['local_bge_queries']} запросов и проверил {number(sub['local_bge_pairs'])} пар. "
        "Для фиксированной глубины 20 код внешнего проекта даёт 10 000 пар. При равном Recall@1 "
        "наш MRR@10 ниже на 0,0021. По доступным агрегатам неизвестно, совпадают ли ошибки."
    )
    r.paragraph(
        "Число проверенных пар сократилось на 85,62%. Сравнение систем не изолирует вклад "
        "маршрутизации. Отличаются первая ступень, обучение реранкера и способ объединения оценок. "
        "Поэтому дополнительно сравниваем фиксированную и адаптивную глубину на общем пуле XQuAD."
    )
    r.paragraph(
        "В проекте "
        + link(
            "https://github.com/hoshizora54/nlp-project-ods/blob/05203eb77bd244c29762701d194539837576c3da/notebooks/final_results.json",
            "nlp-project-ods",
        )
        + " на 100 вопросах train среди 13 489 текстов полная система подняла Recall@10 с 95 до 97%, "
        "при этом MRR@10 снизился с 91,58 до 90,20%. Это пример того, как улучшение полноты "
        "может сопровождаться снижением качества в начале списка."
    )
    r.section("Почему не все результаты на SberQuAD сопоставимы")
    r.paragraph(
        "В "
        + link("https://arxiv.org/pdf/2501.11929#page=5", "ALoFTRAG (2025)")
        + " также использовано 3 971 уникальный абзац. При промахе авторы добавляют "
        "эталонный абзац в десятку и перемешивают её. Правильность ответа оценивает GPT-4o. "
        "Поэтому опубликованные 88,6% правильных ответов нельзя сопоставлять с точным "
        "совпадением цитат после реального поиска."
    )
    r.small(
        "Отдельная проблема — версия разбиения. У проверки Hugging Face v1.0 и dev DeepPavlov v1.1 одинаковый размер, но совпали только 492 тройки ID, вопроса и абзаца. Источники и проверка приведены в docs/frontier.md."
    )


def transfer(r):
    r.page("6   Внешняя проверка", "6.16   Перенос на русскую часть XQuAD")
    x = get("xquad")
    c = get("xquad_controls")
    t = get("effdl/transfer")
    r.paragraph(
        "После экспериментов на SberQuAD зафиксировали веса и пороги. Для внешней проверки взяли "
        + link(
            "https://github.com/google-deepmind/xquad/tree/7d30520c717524000f0d9d2f9c10a069acd9d285",
            "XQuAD.ru",
        )
        + " — 1 190 переведённых вопросов к 240 абзацам. После нормализации не нашли совпадений "
        "вопросов или абзацев с train и validation SberQuAD. Возможное знакомство предобученных "
        "моделей с материалами XQuAD или SQuAD мы не контролировали."
    )
    rows = []
    for k, n in [
        ("legacy", "Исходный гибрид"),
        ("stem", "BM25 со стеммингом"),
        ("e5", "E5-small"),
        ("harrier", "Harrier-OSS-v1-0.6B"),
        ("rrf", "Гибридный RRF"),
        ("linear", "RRF + реранкер списка"),
        ("BGE", "Выборочный BGE, шесть"),
        ("Yuanbao", "Выборочный Yuanbao, шесть"),
        ("adaptive", "Адаптивный каскад"),
    ]:
        d = x["methods"][k] if k in x["methods"] else c["methods"][k]
        rows.append([n, *[pct(d[m]) for m in ("hit1", "hit10", "mrr10")], f(d["ndcg10"], 5)])
    r.table(
        ["Поиск", "Hit@1, %", "Hit@10, %", "MRR@10, %", "nDCG@10"],
        rows,
        [2.8, 1, 1.1, 1.2, 1.1],
        (8,),
        step=19,
        size=9.8,
    )
    r.small(
        "Табл. 20. На 340 запросах сравнили два кросс-энкодера при одинаковой глубине 6. В остальных 850 случаях эти варианты используют порядок компактного реранкера. Каскад дополнительно расширил 145 списков."
    )
    diff = x["adaptive_minus"]["legacy"]
    r.paragraph(
        f"Каскад нашёл источник первым у 1 163 вопросов. Он исправил {diff['wins']} ошибок исходной системы "
        f"и добавил {diff['losses']}. Разность Hit@1 равна {pct(diff['delta'])} п. п., 95% ДИ {ci(diff)} "
        "Все правильные источники попали в первые пять позиций. Внешние ID из rus-XQuAD "
        "восстановили по соответствию текстов и отдельно сверили результат через pytrec_eval."
    )
    r.section("Переносятся ли границы ответа?")
    rows = []
    for k, name in [ARCH[1], ("matched", "MHA, FFN 330"), *ARCH[2:]]:
        d = t["methods"][k]
        a = (
            get("effdl/matched")
            if k == "matched"
            else get("effdl/span_results")["validation_128"]["methods"][k]
        )
        rows.append([name, pct(a["f1"]), pct(d["em"]), pct(d["f1"])])
    r.table(
        ["Читатель", "SberQuAD F1", "XQuAD EM", "XQuAD F1"],
        rows,
        [2.1, 1.38, 1.15, 1.15],
        (3,),
        step=18,
        size=9.9,
    )
    r.small(
        "Табл. 21. Два набора, один и тот же читатель. Первые 128 слов правильного абзаца. Все оценки в процентах. Эталон достижим на 1 130 вопросах XQuAD."
    )
    diff = t["gdn_minus"]["matched"]["f1"]
    r.paragraph(
        f"Преимущество GDN над MHA сравнимого размера по F1 сохранилось на XQuAD "
        f"(+{pct(diff['delta'])} п. п., 95% ДИ {ci(diff)}). По EM интервал включает ноль. "
        "Несмотря на высокий ранг правильного абзаца, даже при известном источнике "
        "лучший F1 этих компактных читателей составил только 31,37%."
    )


def budget(r):
    r.page("6   Внешняя проверка", "6.17   На что потратить 6 000 сравнений")
    b = get("xquad_budget")
    r.paragraph(
        "Проверять пять абзацев у каждого вопроса или направить большую часть вычислений на "
        "неоднозначные случаи? После переноса на XQuAD досчитали 19 730 недостающих оценок "
        "BGE в первых двадцати позициях. Кандидаты, параметры BGE и уже вычисленные логиты "
        "совпадают. Для фиксированной глубины показываем отдельно чистый BGE и слияние оценок."
    )
    methods = [
        ("plain_5", "BGE, топ-5"),
        ("fusion_5", "BGE + сеть, топ-5"),
        ("plain_6", "BGE, топ-6"),
        ("fusion_6", "BGE + сеть, топ-6"),
        ("plain_20", "BGE, топ-20"),
        ("fusion_20", "BGE + смесь, топ-20"),
        ("adaptive", "Адаптивный каскад"),
    ]
    rows = []
    for k, name in methods:
        v = b[k]
        rows.append([name, number(v["pairs"]), pct(v["hit1"]), pct(v["mrr10"]), f(v["ndcg10"], 5)])
    r.table(
        ["На одном пуле Blend", "Пар", "Hit@1, %", "MRR@10, %", "nDCG@10"],
        rows,
        [2.4, 1, 1, 1.23, 1.12],
        (6,),
        step=19,
        size=9.9,
    )
    r.small(
        "Табл. 22. Для глубин 5 и 6 к BGE добавляем логиты компактного реранкера, для 20 — оценку смеси с коэффициентом 4. Число пар задано без учёта повторного использования логитов."
    )
    r.section("Разность nDCG@10 относительно фиксированной глубины")
    lo, hi = -0.003, 0.012

    def pos(t):
        return X + 148 + (Width - 158) * (t - lo) / (hi - lo)

    y = r.y - 10
    for v in [-0.003, 0, 0.003, 0.006, 0.009, 0.012]:
        r.c.setStrokeColor(colors.HexColor(RULE if v else SOFT))
        r.c.setLineWidth(0.65 if v else 1)
        r.c.line(pos(v), y + 5, pos(v), y - 92)
        r.text(pos(v), y - 105, f(v, 3), 8.7, "Sans", SOFT, "center")
    for idx, (key, name) in enumerate(methods[:-1]):
        d = b[key]["adaptive_minus_ndcg10"]
        yy = y - 4 - idx * 16.6
        r.text(X, yy - 3, name, 9.3, "Sans", NAVY)
        a, z = d["ci95"]
        r.line(yy, pos(a), pos(z), TEAL, 1.8)
        r.c.setFillColor(colors.HexColor(TEAL))
        r.c.circle(pos(d["delta"]), yy, 3.2, stroke=0, fill=1)
    r.y = y - 116
    r.small(
        "Рис. 3. Из nDCG@10 каскада вычитаем оценку каждого фиксированного варианта. Точки показывают разность, отрезки — парный 95% интервал по 240 абзацам."
    )
    r.paragraph(
        "При сопоставимом бюджете каскад опередил BGE с глубиной 5 на 0,00515. При глубине 20 "
        "разница составила 0,00157, а интервал включает ноль. Каскад проверил на 74,33% меньше пар, "
        "чем фиксированный топ-20. Эквивалентность систем и такое же ускорение по времени из этого не следуют."
    )
    r.section("Сопоставление с опубликованными оценками rus-XQuAD")
    r.paragraph(
        "Максимум в таблице 8 работы [5] — 0,9897. У лидера основной таблицы [6] — 0,99026, "
        "в Lite [15] — 0,99093. Наш результат 0,99073 лежит между двумя последними числами. "
        "До лидера Lite всего 0,00020, но у нас нет парных предсказаний для проверки разрыва. "
        "Сравнение относится к одной задаче, не к среднему баллу RusBEIR."
    )
    r.small(
        "Метаданные внешних систем, соответствие ID и контрольная сумма выгрузки находятся в docs/xquad_external.md и results/xquad.trec.gz."
    )


def practice(r):
    r.page("6   Выбор для демонстрации", "6.18   Какой читатель оставить в системе")
    d = get("deployment")
    rub = get("strong_qa")["summary"]
    rows = []
    for key, folder, name in [
        ("qwen3.8-27b", "", "Qwen3.8 UD-IQ3_S"),
        ("qwen3.6-27b", "qwen36/", "Qwen3.6 Q4_K_M"),
    ]:
        m = get(folder + "qa")["methods"]
        for n, val in [
            ("Исходный гибрид", m["legacy"]),
            ("Каскад", d["metrics"][key]),
            ("Эталонный", m["oracle"]),
        ]:
            rows.append(
                [
                    name,
                    n,
                    pct(val["em"]),
                    pct(val["f1"]),
                    val.get("abstentions", val.get("abstain")),
                ]
            )
    for n, key in [("Каскад", "cascade512"), ("Эталонный", "oracle512")]:
        rows.append(["RuBERT для QA", n, pct(rub[key]["em"]), pct(rub[key]["f1"]), 0])
    r.paragraph(
        "В демонстрации читатель должен работать с найденным источником. Сравнили обе версии "
        "Qwen-27B при одинаковых первых абзацах и фиксированном запросе. Сохранили первоначальный "
        "выбор по 128 вопросам для основного эксперимента. Решение для запуска на компьютере "
        "приняли отдельно после сравнения на 512 вопросах validation."
    )
    r.table(
        ["Читатель", "Абзац", "EM, %", "F1, %", "Отказы"], rows, [2.2, 2, 1, 1, 1], (4, 6), step=20
    )
    r.small(
        "Табл. 23. Все читатели видят одну и ту же выборку. Обе Qwen запускаются через llama.cpp на одном компьютере. Экстрактивный RuBERT всегда выбирает фрагмент, у него нет механизма отказа."
    )
    best = d["metrics"][d["selected"]]
    diff = best["adaptive_minus_legacy"]
    sel = d["selected_minus_f1"]
    r.section("Сколько дал поиск при фиксированной Qwen")
    r.paragraph(
        f"С Qwen3.6 замена старого гибрида адаптивным каскадом дала <b>+{pct(diff['delta'])} п. п. F1</b>, "
        f"95% ДИ {ci(diff)} В {diff['wins']} случаях ответ улучшился и в {diff['losses']} ухудшился. "
        f"На одном и том же каскаде разница в пользу Qwen3.6 относительно Qwen3.8 равна "
        f"{pct(sel['delta'])} п. п., 95% ДИ {ci(sel)} Сравниваются конкретные квантования."
    )
    r.section("Почему выбор ограничен семейством Qwen")
    delta = get("strong_comparison")["cascade512_minus_qwen3.6-27b"]
    r.paragraph(
        f"Среди проверенных Qwen оставили Qwen3.6-27B Q4_K_M с F1 {pct(best['f1'])}%. "
        "Она извлекает цитату, умеет отказаться и в режиме агента формирует структурированный "
        "запрос на следующий поиск. На этой выборке специализированный RuBERT "
        f"получил F1 {pct(rub['cascade512']['f1'])}%. Его отрыв от Qwen3.6 равен {pct(delta['delta'])} п. п., "
        f"95% ДИ {ci(delta)}"
    )
    r.paragraph(
        "Этот выбор учитывает validation. Для независимой проверки всей цепочки понадобятся новые "
        "вопросы, в том числе без ответа. На XQuAD мы проверяли поиск и малых читателей. "
        "Сквозных результатов Qwen на XQuAD в работе нет."
    )
    r.small(
        "Решения двух этапов зафиксированы отдельно в results/selection.json и results/deployment.json. Границы цитат позволяют пересчитать метрики без повторного запуска LLM."
    )


def rerank_questions(r):
    r.page("6   Дополнительное исследование", "6.19   Когда передать выбор источника Qwen")
    d = get("xquad_challenge")
    c = d["costs"]
    r.paragraph(
        "Между 0,99073 у исходного каскада и 0,99093 у лидера Lite на rus-XQuAD меньше одного "
        "перемещения со второго места на первое. Мы проверили, удастся ли улучшить ранжирование, "
        "если модель сравнит сразу несколько близких абзацев. Это дополнительный эксперимент "
        "после знакомства с результатами на dev. Для него заранее записали в Git основное правило "
        "и контрольные варианты, сохранив первый эксперимент без изменений."
    )
    r.section("Первая ступень и критерий сомнения")
    r.paragraph(
        "Объединяем BM25 и E5 по прежней формуле Blend. BGE оценивает первые 20 абзацев "
        "для каждого вопроса. Если отрыв двух лидеров Blend меньше 0,35 и все первые шесть "
        "логитов BGE отрицательны, расширяем список до 50. Сортируем по BGE. "
        "Так мы проверили 25 840 пар. Ранее обученная сеть на признаках в новом методе не участвует."
    )
    r.paragraph(
        "При разрыве двух максимальных логитов BGE меньше 3 передаём пять первых текстов "
        f"Qwen3.6-27B Q4_K_M. Это {c['routed']} вопросов из {number(d['n'])} ({pct(c['routed'] / d['n'])}%). "
        "Порог задали по распределению оценок, чтобы охватить около сотни вопросов. "
        "Ни ID, ни правильный ответ, ни другие вопросы из той же статьи не входят в запрос."
    )
    r.section("Сравнение в двух порядках")
    r.paragraph(
        "По мотивам "
        + link("https://aclanthology.org/2024.emnlp-main.491/", "FIRST")
        + " берём логарифмы вероятностей цифр от 1 до 5 на первом шаге декодирования. "
        "Для снижения зависимости от "
        + link("https://arxiv.org/abs/2310.07712", "порядка предъявления")
        + " показываем документы второй раз в обратном порядке. Переводим номера обратно в ID "
        "абзацев. Из каждой оценки вычитаем максимум по её списку и ограничиваем снизу значением −12."
    )
    r.formula("s(d) = 0,5 · (L(d, прямой) + L(d, обратный)) + 0,25 · BGE(d).")
    r.paragraph(
        "Сортируем только первую пятёрку. Вклад BGE помогает сохранить исходное предпочтение, "
        "когда Qwen даёт близкие оценки. Прямой и обратный порядок по отдельности, среднее без "
        "BGE и расширенный BGE без Qwen служат контролями. Параметры Qwen не обновляем."
    )
    r.table(
        ["Вычисления Qwen", "Вызовы", "Входных токенов", "Медиана", "Максимум"],
        [
            [
                "Два порядка",
                c["calls"],
                number(c["prompt_tokens"]),
                f(c["prompt_median"], 1),
                number(c["prompt_max"]),
            ]
        ],
        [1.8, 1, 1.55, 1, 1.08],
        step=21,
    )
    r.small(
        "Табл. 24. Суммарная длина входов и длина на вызов. Qwen декодирует по одному токену. "
        f"Все {number(c['digit_logits'])} оценок цифр оказались в пределах ста самых вероятных токенов. "
        "Подставлять нижнюю границу выданного списка не пришлось."
    )
    flips = get("xquad_diagnostics")["wide"]["to_primary"]
    r.section("В каких случаях изменилось первое место")
    groups = [
        ("Исправили ошибку", flips["corrected"], TEAL),
        ("Внесли ошибку", flips["lost"], "#A34F2D"),
        ("Снова промах", flips["both_wrong_different"], SOFT),
    ]
    n = sum(v for _, v, _ in groups)
    assert n == c["changed_first"]
    offset = X
    r.y -= 25
    for label, v, color in groups:
        for i in range(v):
            r.box(offset, r.y, Width / n - 2, 21, color)
            offset += Width / n
    r.y -= 18
    for x, (label, v, color) in zip((X, X + 191, X + 346), groups, strict=True):
        r.box(x, r.y, 7, 7, color)
        r.text(x + 12, r.y, label + "  ·  " + str(v), 9.5, "Sans Bold", color)
    r.y -= 8
    r.small(
        f"Рис. 4. Один квадрат соответствует одному вопросу, где основной метод изменил лидера BGE. "
        f"У остальных {c['routed'] - n} из {c['routed']} вопросов после сравнения абзацев лидер сохранился. "
        "Ещё 1 095 вопросов не потребовали обращения к Qwen."
    )
    r.small(
        "Локальные коммиты 281cf88 и efbc4dd фиксируют правило и проверки до подсчёта результата. "
        "Это журнал эксперимента. Публичной пререгистрации не проводили."
    )


def challenge_table(r):
    d = get("xquad_challenge")
    m = d["methods"]
    c = d["costs"]
    r.page("6   Дополнительное исследование", "6.20   Изменение рангов на rus-XQuAD")
    methods = [
        ("adaptive", "Исходный каскад"),
        ("mini100", "mini-FRIDA + BGE, 100"),
        ("wide", "BGE, 20 или 50"),
        ("forward", "Qwen, прямой порядок"),
        ("reverse", "Qwen, обратный порядок"),
        ("balanced", "Среднее двух порядков"),
        ("primary", "Среднее + логит BGE"),
    ]
    rows = []
    for k, name in methods:
        v = m[k]
        rows.append(
            [
                name,
                number(v["correct"]),
                v["routed_correct"],
                f(v["hit1"], 5),
                f(v["mrr10"], 5),
                f(v["ndcg10"], 5),
            ]
        )
    r.table(
        ["Поиск абзаца", "Верно", "Из 95", "R@1", "MRR@10", "nDCG@10"],
        rows,
        [2.4, 0.74, 0.72, 0.92, 1.01, 1.1],
        (6,),
        step=20,
        size=9.6,
    )
    r.small(
        "Табл. 25. Верные первые документы на всех 1 190 вопросах и на фиксированных 95, переданных Qwen. "
        "R@1 означает Recall@1. Последняя строка — основной метод, выбранный до получения этих оценок."
    )
    r.paragraph(
        f"При смене порядка текстов Qwen выбрала другой первый абзац в {c['first_disagreements']} "
        f"из {c['routed']} случаев. Итоговый метод изменил лидера BGE в {c['changed_first']} случаях. "
        f"На трудной подвыборке до вызова Qwen было {m['wide']['routed_correct']} верных первых "
        f"источников, после — {m['primary']['routed_correct']}. Здесь проверяем только выбор источника."
    )
    r.section("Сколько запросов передавать модели")
    r.table(
        ["Разрыв меньше", "Вызовы Qwen", "Recall@1", "nDCG@10"],
        [
            [str(q["gap"]), q["prompts"], f(q["hit1"], 5), f(q["ndcg10"], 5)]
            for q in d["gate_sensitivity"]
        ],
        [1.5, 1.5, 1.2, 1.2],
        (3,),
        step=19,
    )
    r.small(
        "Табл. 26. Чувствительность к меньшим бюджетам. Ноль отключает Qwen. Повторно используем наблюдавшиеся прогнозы, без выбора нового порога по качеству."
    )
    r.section("Сопоставление с таблицами")
    v = m["primary"]
    gap = d["sensitivity"]["gap"]
    r.paragraph(
        f"Основной результат — <b>{f(v['ndcg10'], 5)} nDCG@10</b>. На тех же ID максимум в "
        "статье [5] составляет 0,9897, в основной таблице [6] — 0,99026, в Lite [15] — 0,99093. "
        f"Разность с Lite после вычитания опубликованного значения равна {f(gap, 5)}. "
        f"По Recall@1 наш результат {f(v['hit1'], 5)}, лучший внешний — 0,98319. "
        "По nDCG@10 мы превысили все сопоставимые внешние оценки, найденные для поиска "
        "абзаца на rus-XQuAD dev к 28 декабря 2026 года. Контроль с одним прямым проходом "
        "при том же окне набрал ещё больше, 0,99394."
    )
    r.paragraph(
        f"Локальный повтор rubert-mini-frida с BGE на первых 100 абзацах дал {f(m['mini100']['ndcg10'], 5)}. "
        f"В нём {number(c['mini100_pairs'])} пар, в том числе {number(c['mini100_reused'])} ранее "
        "вычисленных для тех же текстов. Два эталонных абзаца не прошли первый этап, "
        "заняв места 104 и 105. Уже на первом этапе без BGE наш результат 0,92600 отличается "
        "от 0,93215 в Lite. Данные не позволяют однозначно установить причину различия."
    )
    r.small(
        "Девять выдач в формате TREC используют исходные ID. Сопоставление с 24 строками основной таблицы и 49 строками Lite зафиксировано в results/xquad_frontier.json."
    )


def challenge_stats(r):
    d = get("xquad_challenge")
    s = d["sensitivity"]
    r.page("6   Дополнительное исследование", "6.21   Насколько устойчив результат")
    r.paragraph(
        f"При перевыборке 240 эталонных абзацев 95% интервал среднего nDCG@10 основного метода "
        f"составил от {f(s['ci95'][0], 5)} до {f(s['ci95'][1], 5)}. Это оценка разброса нашей метрики. "
        "По внешнему агрегату неизвестно, какие именно запросы оказались сложными для лидера. "
        "Поэтому парные проверки ниже относятся только к собственным запускам."
    )
    r.section("Парные разности на одних и тех же вопросах")
    lines = []

    def interval(vals):
        return f"{f(vals[0], 5)} … {f(vals[1], 5)}"

    for k, name in [("adaptive", "Каскад"), ("wide", "BGE 20/50"), ("mini100", "mini-FRIDA")]:
        z = d["primary_minus"][k]
        p = z["randomization"]["holm_p"]
        lines.append(
            [
                name,
                f"{z['wins']} / {z['losses']}",
                f(z["delta"], 5),
                interval(z["article_ci95"]),
                f(p, 4) if p >= 0.0001 else "< 0,0001",
            ]
        )
    r.table(
        ["Сравнение", "Выше / ниже", "Разность", "95% ДИ по статьям", "p Холма"],
        lines,
        [1.18, 1.27, 1.05, 2.14, 1.04],
        step=22,
        size=9.8,
    )
    r.small(
        "Табл. 27. Из nDCG@10 основного метода вычитаем оценку каждого контроля. Числа вопросов с улучшением и ухудшением учитывают также перемещения ниже первого места."
    )
    r.paragraph(
        "Вопросы к разным абзацам одной статьи тоже связаны. В дополнительной проверке "
        "объединили абзацы в 48 статей по внешним ID уже после получения выдачи. Для интервалов "
        "2 000 раз отбирали статьи с возвращением, включая все их вопросы. В двустороннем "
        + link("https://maroo.cs.umass.edu/pdf/IR-591.pdf", "перестановочном тесте")
        + " меняли две системы местами целиком внутри статьи. Тест предполагает обменность систем "
        "при нулевой гипотезе. Для трёх сопоставлений применили поправку Холма. "
        "<b>На уровне 0,05 значима только разность с локальным повтором mini-FRIDA.</b> "
        "Он уступает опубликованной оценке. Приписывать это p внешнему лидеру нельзя."
    )
    r.section("Может ли один источник изменить вывод?")
    loo = s["leave_one_out"]
    r.paragraph(
        "Поочерёдно исключали все вопросы к одному эталонному абзацу, не меняя выдачу. "
        f"Среднее варьировало от {f(loo['min'], 5)} до {f(loo['max'], 5)}. "
        f"В {loo['above_external']} из 240 исключений оценка выше фиксированного ориентира 0,99093. "
        "Состав подвыборок менялся только у нас, поэтому этот анализ показывает влияние отдельных "
        "источников на наш результат и не заменяет сравнение двух систем на одинаковых подвыборках."
    )
    a = get("xquad_audit")
    r.paragraph(
        "Проверили влияние статей целиком. При исключении каждой из 48 статей наш метод "
        "оставался выше исходного каскада и ниже прямого порядка Qwen. Эти подвыборки "
        "пересекаются. Удалив все ID с повторяющимися формулировками, получили "
        f"{f(a['runs']['primary']['unique_only_ndcg10'], 5)} на 1 182 вопросах вместо 0,99312 на 1 190."
    )
    r.section("Границы вывода")
    r.paragraph(
        "На том же компьютере повторили основной опыт с пустым кэшем, используя только вопросы "
        "и абзацы без разметки. Заново оценили 25 840 пар и выполнили 190 вызовов Qwen. "
        "Совпали все 59 500 позиций кандидатов и все 11 900 позиций итоговой выдачи. "
        "Веса и шаблон инструкции не подгоняли по отдельным эталонным ответам. "
        "Само решение о новом эксперименте и доступный бюджет учитывали предыдущий прогон на dev. "
        "Пересечения с предобучением внешних моделей исключить нельзя. "
        "Сквозное качество извлечения цитат эта проверка не измеряет."
    )
    r.small(
        "В results/xquad_positions.csv приведены ранги правильного абзаца по всем запускам. Воспроизведение и источники — docs/xquad_challenge.md и docs/xquad_frontier.md."
    )


def efficiency(r):
    r.page("6   Дополнительное исследование", "6.22   Сколько стоит повторный выбор")
    e = get("xquad_efficiency")
    a, b = e["primary"], e["both"]
    r.paragraph(
        "BGE оценивает пары по отдельности, а Qwen получает сразу пять текстов. Проверяем, "
        "где можно сократить расходы. Контрольные варианты записаны в коммите e480440 "
        "до завершения прогона и не влияют на выбор основного метода."
    )
    r.section("Два способа завершить поиск раньше")
    r.paragraph(
        "<b>Меньше пар.</b> Если отрыв двух лидеров Blend не меньше 0,35, используем модель на "
        "признаках из SberQuAD. Иначе считаем BGE для шести абзацев. При максимуме не ниже 2 "
        "и отрыве от второго не меньше 3 добавляем баллы обученной модели и останавливаемся. "
        "В 171 оставшемся случае выполняем обычную проверку 20 или 50 кандидатов."
    )
    r.paragraph(
        "<b>Меньше вызовов Qwen.</b> При согласии первого ответа с лидером BGE оставляем "
        "его выдачу. Иначе показываем абзацы в обратном порядке и применяем формулу из раздела 6.19."
    )
    rows = []
    for k, label in [
        ("primary", "Основной метод"),
        ("early_bge", "Меньше пар"),
        ("early_qwen", "Один порядок при согласии"),
        ("both", "Оба сокращения"),
    ]:
        z = e[k]
        rows.append(
            [
                label,
                number(z["pairs"]),
                z["prompts"],
                number(z["input_tokens"]),
                number(z["correct"]),
                f(z["ndcg10"], 5),
            ]
        )
    r.table(
        ["Вариант", "Пары", "Вызовы", "Токены", "Верно", "nDCG@10"],
        rows,
        [2.52, 0.87, 0.8, 0.94, 0.74, 1.08],
        (0,),
        step=21,
        size=9.6,
    )
    r.small(
        "Табл. 28. Расчёт по сохранённым прогнозам. Указаны входные токены Qwen и число верных первых документов. Каждый вызов добавляет один выходной токен."
    )
    r.paragraph(
        f"Вместе эти правила сокращают число пар на {f(100 * (1 - b['pairs'] / a['pairs']), 1)}%, "
        f"число входных токенов на {f(100 * (1 - b['input_tokens'] / a['input_tokens']), 1)}%. "
        f"Относительно основной системы первый документ меняется у {b['top1_changes_vs_primary']} "
        f"из 1 190 вопросов. Изменение nDCG@10 составляет {f(b['ndcg10'] - a['ndcg10'], 5)}. "
        "Если экономить только на обратном порядке, хватает 120 вызовов без потери по nDCG@10. "
        "Фактическое ускорение отдельно не измеряли."
    )
    r.section("Что теряется при усечении абзаца")
    r.paragraph(
        "После анализа ошибок пересчитали все 3 045 усечённых пар с окном 1 024 вместо 512. "
        "С одним прямым проходом Qwen получили <b>0,99454</b> при 1 174 верных первых местах, "
        "с двумя порядками и BGE — 0,99372. Весь прирост у Qwen дал вопрос о крупнейшей партии, "
        "который и подсказал эту проверку. Ответ был за границей окна. Абзац поднялся с десятого "
        "места на первое. Состав кандидатов не меняли."
    )
    r.section("Разбор решений на отдельных вопросах")
    r.paragraph(
        "<b>Кого изначально винили в возникновении Черной смерти?</b> В отчёте парижских "
        "врачей причиной чумы называли соединение планет. Абзац с ответом «небеса» был третьим "
        "у BGE. В обоих порядках Qwen поставила его первым."
    )
    r.paragraph(
        "<b>Где находится Гарвардский стадион?</b> Эталон опустился с первого места на второе. "
        "Оба абзаца называют Оллстон, но размечен только один из них. В 5 из 20 ошибок первого "
        "места дословная фраза ответа встречается в выбранном тексте. Это не доказывает его "
        "релевантность. Во всех расчётах сохранили исходную разметку."
    )
    r.small(
        "Данные о длине и все выдачи доступны в docs/xquad_length.md. Разбор вопросов собирает scripts/export_xquad.py."
    )


def effdl_origin(r):
    r.page("6   Выбор архитектуры", "6.23   Почему проверяли Gated DeltaNet")
    s = get("effdl_evidence/summary")
    r.paragraph(
        "Короткий ответ требует связать вопрос с нужной фразой и сохранить её порядок. "
        "В исходном "
        + link(
            "https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/a4d30c0de965e82f933afe4046013d19b8398b64",
            "EffDL AttentionBenchmark",
        )
        + " первое свойство измеряли поиском значения по ключу среди отвлекающих записей (MQAR), "
        "второе — выборочным копированием значимых токенов (Copy). Сопоставили результаты "
        "13 вариантов, для которых сохранились обе оценки. Это ретроспективное обоснование выбора "
        "для проверки на русском тексте. Лучшую архитектуру для реального поиска определяем отдельно."
    )
    r.section("Качество двухблочной модели и затраты одного слоя")
    rows = []
    for k, n in [
        ("full_attn", "MHA"),
        ("linear_attn", "Linear Attention"),
        ("gla", "GLA"),
        ("mamba2", "Mamba-2"),
        ("kda", "KDA"),
        ("gated_deltanet", "Gated DeltaNet"),
        ("pararnn", "ParaRNN"),
        ("flashrnn", "FlashRNN"),
    ]:
        d = s["models"][k]
        l = d["layer"]
        rows.append(
            [
                n,
                f(d["mqar"]["final_acc"]["2048"], 4),
                f(d["selective_copy"]["final_acc"]["2048"], 4),
                f(l["forward_512"]["latency_ms_median"], 3),
                f(l["forward"]["latency_ms_median"], 3),
                number(int(l["prefill"]["state_bytes_per_sample"] / 1024)),
            ]
        )
    r.table(
        ["Механизм", "MQAR", "Copy", "512, мс", "65 536, мс", "КиБ"],
        rows,
        [1.82, 0.88, 0.92, 0.97, 1.18, 0.92],
        (5,),
        size=9.7,
        step=20,
    )
    r.small(
        "Табл. 29. Слева точность целевых токенов на длине 2 048 после обучения на 256. Справа медиана прямого прохода и состояние после prefill на 65 536 позициях. Приведены восемь механизмов. Все варианты, параметры и исходные файлы доступны в docs/effdl_evidence.md."
    )
    r.paragraph(
        "У KDA на MQAR на девять верных позиций больше из 8 192. На Copy уже GDN выигрывает у KDA "
        "2 227 позиций. Из проверенных вариантов <b>только GDN сохраняет более 99% на обеих задачах</b> "
        "при восьмикратном увеличении длины. В этих запусках у GDN 302 160 параметров без эмбеддингов, "
        "у KDA 301 640. На синтетике использована одна инициализация. Для MQAR скорость обучения выбирали "
        "по валидации. Меньший опыт в разделе 6.10 использует собственные размеры и бюджет."
    )
    r.section("Ограничения сравнения скорости")
    r.paragraph(
        "Слой измеряли отдельно на RTX 4090 в BF16 при ширине 1 024 и пакете из одного примера. "
        "На 512 позициях GDN медленнее MHA. На 65 536 время GDN в 5,24 раза меньше, но простое линейное "
        "внимание ещё быстрее. Состояние для продолжения последовательности у GDN занимает 280 КиБ "
        "против 256 МиБ у MHA. При обучении пик памяти у GDN выше, 2,94 против 1,67 ГиБ."
    )
    r.small(
        "Из 2 708 точек измерения для 32 сочетаний слоя и реализации 2 439 завершились успешно. Пропуски, ошибки и нехватка памяти сохранены отдельно. Аудит по 96 файлам выполняет scripts/effdl_evidence.py."
    )


def effdl_triton(r):
    r.page("6   Реализация GDN", "6.24   Что ускоряет ядро Triton")
    r.paragraph(
        "В репозиторий включены две реализации "
        + link(
            "https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/experiments/gdn_prep/kernel.py",
            "авторского ядра",
        )
        + " для подготовки Q, K и β. После короткой свёртки три тензора могут разделять буфер. "
        "В обычном пути FLA перед нормализацией возникают копии Q и K. Первая версия ядра "
        "объединяет две нормализации и sigmoid в один запуск. Вторая читает срезы по их фактическому "
        "шагу в памяти, поэтому эти две копии больше не требуются."
    )
    r.formula("q′ = q / √(Σ q² + ε),       k′ = k / √(Σ k² + ε),       β = sigmoid(b).")
    r.paragraph(
        "Суммы квадратов вычисляются внутри головы в FP32 при ε = 0,000001. Выходы Q и K "
        "сохраняют тип входа. За затухание, обновление памяти и выходной гейт отвечают отдельные "
        "операции. Само объединение не меняет дельта-правило из раздела 6.10."
    )
    r.section("Время на видеокарте и влияние копирования")
    r.table(
        ["Этап", "С копиями", "Без копий", "Без копий, eager"],
        [
            ["Подготовка Q, K и β", "0,745–1,157", "1,093–2,250", "1,468–3,082"],
            ["Прямой проход", "0,998–1,028", "1,017–1,074", "1,037–1,136"],
            ["Прямой и обратный", "0,998–1,009", "1,006–1,021", "1,012–1,047"],
            ["Prefill с состоянием", "0,998–1,027", "0,997–1,027", "0,999–1,084"],
        ],
        [2.12, 1.45, 1.48, 1.7],
        (1,),
        step=21,
        size=9.8,
    )
    r.small(
        "Табл. 30. Время штатного пути FLA, делённое на время модификации. Число выше единицы означает ускорение. Минимум и максимум по 13 формам. Первые две колонки результатов используют CUDA Graph, последняя включает организацию запусков."
    )
    r.paragraph(
        "Заново обработали парные измерения двух прогонов из "
        + link(
            "https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/83e4564654dab90d5edc5f6f6a20c35c74144451/results/gdn_prep/rtx4090/v2",
            "архива RTX 4090",
        )
        + ". В каждом раунде менялся порядок реализаций. Для 16 голов ширины 64 при B = 8 и T = 8 192 "
        "медианы прямого прохода составили 11,190 и 10,643 мс. В режиме eager пиковое приращение памяти "
        "снизилось с 1 812 до 1 548 МиБ. Выбран вариант <b>fused_strided</b>. На отдельных формах "
        "prefill небольшое замедление сохраняется."
    )
    r.section("Как проверить совместимость с обученными весами")
    r.paragraph(
        "В переносимом GDN знаменатель ограничен снизу, а FLA прибавляет ε под корнем. "
        "Пересчитали обе формулы на CPU. При трёх инициализациях и в ансамбле совпали границы "
        "на 5 036 вопросах SberQuAD и все первые места на 1 295 сложных вопросах. Числа до выбора "
        "могут различаться. Для коротких контекстов приложен отдельный CUDA-тест, "
        "который на Mac не выполнялся."
    )
    r.section("Почему важен режим замера")
    r.paragraph(
        "Замер в CUDA Graph уменьшает вклад запуска операций с CPU. При объединении операций "
        "без отказа от копий скорость слоя близка к исходной. Экономия памяти проверялась "
        "отдельно в eager. У обученных в EffDL моделей в двух синтетических задачах при замене "
        "подготовки Q, K и β не изменилось ни одного выбранного ответа."
    )
    r.small(
        "Источник замеров от 3 декабря 2026 года использует BF16, Triton 3.8.0, FLA 0.6.0 и длины от 1 024. Код и воспроизведение приведены в docs/gdn_kernel.md и docs/kernel_bridge.md."
    )


def effdl_native(r):
    r.page("6   Локальные измерения", "6.25   Два способа вычислить один GDN")
    d = get("effdl/native_bench")["devices"]
    r.paragraph(
        "Для коротких абзацев на Apple M5 Pro сравнили ранее использованный блочный алгоритм "
        "PyTorch с пошаговым обновлением состояния. Признаки и веса одни и те же. В каждом блоке "
        "объединяем линейные проекции. Специализированная функция выполняет свёртку, нормализацию, "
        "дельта-правило и выходной гейт. На CPU её реализовали на C++, на GPU — на Metal. "
        "Для каждой головы на GPU одна группа из 32 потоков хранит по столбцу матрицы на поток."
    )
    r.section("Задержка небольших моделей на реальных входах")
    rows = []
    for dev, name in [("cpu", "CPU"), ("mps", "Metal")]:
        for task, b in [("reader", 1), ("document", 5)]:
            for t in (64, 128, 256):
                x = d[dev]["stats"][f"{task}_{t}"]
                rows.append(
                    [
                        name,
                        b,
                        t,
                        *[
                            f(x[key]["p50_ms"], 3)
                            for key in ["full_attn", "linear_attn", "gated_deltanet", "native"]
                        ],
                        f(x["paired"]["median_speedup"], 2) + "×",
                    ]
                )
    r.table(
        ["Среда", "B", "Слов", "MHA", "Linear", "GDN", "Скан", "Ускорение"],
        rows,
        [0.9, 0.45, 0.61, 0.8, 0.83, 0.83, 0.86, 1.09],
        (1, 4, 7, 10),
        size=9.5,
        step=18.5,
    )
    r.small(
        "Табл. 31. Медианы в мс. При B = 1 читатель ищет цитату, при B = 5 классификатор оценивает пять абзацев. Скан — пошаговая реализация GDN. Ускорение равно медиане парных отношений времени GDN PyTorch к времени скана."
    )
    r.paragraph(
        "Для каждой формы измеряли 41 пакет после шести прогревочных. Порядок моделей перемешивали, "
        "после каждого вызова Metal ждали завершения вычислений. Одинаковые для всех моделей "
        "признаки получены до замера. Использованы FP32, два потока PyTorch на CPU и веса с seed 42. "
        "Компиляция, E5 и работа Qwen не входят в таблицу. Сырые времена и p95 сохранены."
    )
    r.section("Проверка численной точности")
    r.paragraph(
        "На 1 190 выбранных абзацах для чтения и 93 пятёрках для поиска сравнили прогнозы "
        "весов 42, 43 и 44 и их ансамбля. Ни одно первое место и ни одна граница ответа не "
        "изменились. Максимальная абсолютная разность составила 0,000013 на CPU и 0,000015 "
        "на Metal. На 128 словах время читателя сократилось в 2,14 и 1,66 раза соответственно."
    )
    r.small(
        "Воспроизведение на CPU и Metal описано в docs/effdl_native.md. Задержка отдельного читателя не позволяет оценить время генерации ответа на всём маршруте RAG."
    )


def effdl_result(r):
    r.page("6   Перенос в поиск", "6.26   Можно ли обращаться к Qwen реже")
    d = get("effdl/xquad_route")
    v = get("effdl/route_controls")
    names = [
        ("pointwise", "Без смешивания"),
        ("full_attn", "MHA"),
        ("linear_attn", "Linear Attention"),
        ("gated_deltanet", "Gated DeltaNet"),
        ("hybrid", "GDN + MHA"),
    ]
    r.paragraph(
        "Сильный результат 0,99454 в разделе 6.22 получен без собственных моделей EffDL. "
        "Проверяем их роль на том же участке поиска. Из 1 190 вопросов у 93 разница логитов "
        "двух лидеров BGE меньше 3. Для пяти лучших абзацев этих вопросов заново вычислили "
        "465 пар признаков E5. Каждый из пяти классификаторов учитывает до 128 слов. "
        "Усредняем оценки трёх моделей с весами, обученными на SberQuAD."
    )
    r.section("Замена Qwen и ранний выход")
    r.paragraph(
        "При замене компактная модель сортирует пятёрку самостоятельно. При раннем выходе "
        "оставляем выдачу BGE, если классификатор выбирает тот же первый абзац. В остальных "
        "случаях используем прямой проход Qwen. В контроле с равным числом вызовов отдаём "
        "Qwen вопросы с наименьшим отрывом лидера BGE, без классификатора."
    )
    rows = []
    for k, n in names:
        z = d["documents"][k]
        y = v["controls"][k + "_mean"]
        rows.append(
            [
                n,
                f(z["replace"]["ndcg10"], 5),
                z["calls"],
                f(z["early"]["ndcg10"], 5),
                f(y["gap_only"]["ndcg10"], 5),
                z["early"]["correct"],
            ]
        )
    r.table(
        ["Классификатор", "Замена", "Вызовы", "Выход", "По отрыву", "Верно"],
        rows,
        [1.86, 0.97, 0.88, 1, 0.99, 0.73],
        (2, 3),
        size=9.6,
        step=21,
    )
    r.small(
        "Табл. 32. nDCG@10 на всех вопросах. Вызовы и верные первые документы приведены для раннего выхода. При замене нет вызовов Qwen. Вариант только с BGE даёт 0,99130, с 93 вызовами Qwen — 0,99454."
    )
    r.paragraph(
        "GDN пропустила 46 из 93 вызовов. Она исправила три первых места и испортила шесть "
        "по отношению к системе с 93 вызовами. Для разности nDCG@10 парный 95% интервал "
        "по абзацам от −0,00276 до 0,00116. При 47 вызовах отбор только по отрыву BGE оказался "
        "точнее. Поэтому приписывать рекордный результат поиска GDN нельзя."
    )
    r.section("Извлечение цитаты из первого найденного абзаца")
    rows = []
    for k, n in [*names, ("matched", "MHA равного размера")]:
        z = d["reading"][k]
        rows.append([n, pct(z["em"]), pct(z["f1"])])
    r.table(["Читатель", "EM, %", "F1, %"], rows, [2.8, 1, 1], (3, 4), step=17.7, size=9.5)
    r.small(
        "Табл. 33. Зафиксирована выдача с 93 вызовами. Все читатели видят один и тот же первый абзац, включая 16 ошибок. Метрики вычислены по границам из средних логитов для трёх инициализаций."
    )
    r.paragraph(
        "GDN обошла MHA равного размера на 1,82 п. п. F1, 95% интервал от 0,33 до 3,30 п. п. "
        "Гибрид набрал больше, чем GDN, но интервал разности включает ноль. Это проверка "
        "компактного читателя. Качество генерации Qwen здесь не измерялось."
    )


def effdl_agreement(r):
    r.page("6   Дополнительный анализ", "6.27   Согласие трёх классификаторов")
    d = get("effdl/route_controls")
    z = d["live"]
    r.paragraph(
        "Усреднение оценок может скрыть несогласие одной из моделей с высокой уверенностью двух "
        "других. После анализа таблицы 32 проверили более строгое правило. Для раннего выхода "
        "теперь все три классификатора одной архитектуры должны поставить первым тот же абзац, "
        "что и BGE. При любом расхождении передаём выбор Qwen."
    )
    rows = []
    for k, n in [
        ("pointwise", "Без смешивания"),
        ("full_attn", "MHA"),
        ("linear_attn", "Linear Attention"),
        ("gated_deltanet", "Gated DeltaNet"),
        ("hybrid", "GDN + MHA"),
    ]:
        y = d["controls"][k + "_unanimous"]
        rows.append(
            [
                n,
                y["calls"],
                y["metrics"]["correct"],
                f(y["metrics"]["ndcg10"], 5),
                f(y["gap_only"]["ndcg10"], 5),
            ]
        )
    r.table(
        ["Классификатор", "Вызовы", "Верно", "nDCG@10", "По отрыву"],
        rows,
        [2, 0.92, 0.92, 1, 1.08],
        (2,),
        step=21,
    )
    r.small(
        "Табл. 34. Все пять систем используют дополнительные признаки E5 на 465 парах. В последней колонке приведён контроль без классификаторов при том же числе запросов к Qwen. Оценки по сохранённым прогнозам."
    )
    r.section("Сколько раз нужна большая модель")
    labels = [
        ("Все сложные вопросы", 93),
        ("Linear, единогласие", 61),
        ("Linear, среднее", 52),
        ("GDN, среднее", 47),
    ]
    for i, (label, n) in enumerate(labels):
        r.y -= 19
        r.text(X, r.y, label, 9.7, "Sans", NAVY)
        r.box(X + 149, r.y - 1, Width - 190, 10, "#EBF0F0")
        r.box(X + 149, r.y - 1, (Width - 190) * n / 93, 10, TEAL if i == 1 else "#708E95")
        r.text(W - X - 1, r.y, str(n), 10, "Sans Bold", NAVY, "right")
    r.y -= 8
    r.small(
        "Рис. 5. Число обращений к Qwen на 1 190 запросов. Снижение числа вызовов нельзя напрямую перевести в ускорение всей системы."
    )
    r.section("Проверка выбранного варианта")
    r.paragraph(
        f"Отдельно запустили Linear Attention с правилом единогласия. Взяли сохранённые "
        f"логиты BGE. Заново вычислили E5 для пятёрок и три оценки для каждого кандидата. "
        f"Классификаторы и кодирование вместе с загрузкой заняли {f(z['selection_seconds'], 2)} с. "
        f"Отправили {z['calls']} новых запросов Qwen3.6 без кэша ответов, всего {number(z['tokens'])} "
        f"входных токенов. При трёх параллельных обращениях эта часть заняла {f(z['qwen_seconds'], 1)} с. "
        f"Получили <b>{f(z['ndcg10'], 5)} nDCG@10</b> и {number(z['correct'])} правильных первых мест."
    )
    r.paragraph(
        "Четыре вопроса улучшили nDCG и три ухудшили. Получено одно дополнительное верное "
        "первое место. У разности с 93 вызовами 95% интервал по абзацам от −0,00125 до 0,00233. "
        "Уверенного прироста качества нет. Выигрыш по числу запросов составил 34,4%. "
        "Проверка воспроизводит вычисления, но не устраняет эффект выбора лучшего из нескольких "
        "вариантов на dev. Для независимой оценки нужно зафиксировать политику до проверки "
        "на другом корпусе. Основной результат раздела 6.20 остаётся 0,99312."
    )
    r.small(
        "Процедура выбора и ограничения приведены в docs/effdl_native.md. Метрики пересчитываются по файлам TREC и исходным ID. Для сквозного запуска используйте scripts/effdl_infer.py."
    )


def conclusion(r, qa):
    r.page("7   Обсуждение и выводы", "6.28   Как читать ошибки на SberQuAD")
    r.paragraph(
        "Ниже разобраны три вопроса из контрольной выборки. Для каждого сохранены ID найденного "
        "абзаца и границы цитаты. Примеры подобраны для иллюстрации разных типов ошибок. "
        "Их частоту следует оценивать по полной таблице, а не по этим трём случаям."
    )
    for qid, cat, q, desc in [
        (
            "69190",
            "Удачный поиск",
            "Кто на юге в спячку не ложится?",
            (
                "Исходный гибрид выбрал абзац 21, и Qwen отказалась от ответа. Новый поиск нашёл "
                "эталонный абзац 1247. Цитата «барсук» совпала с эталоном «Барсук» после нормализации."
            ),
        ),
        (
            "63449",
            "Границы цитаты",
            "Какой общий объем данных за все время эксплуатации телескопа Хаббл?",
            (
                "Источник 1401 верный. Модель вернула «примерно 50 терабайт», эталон — «50 терабайт». "
                "Из трёх слов совпали два. F1 равен 0,8, тогда как EM равен нулю."
            ),
        ),
        (
            "72457",
            "Ошибка источника",
            "Какое количество полос движения планируется на мосту?",
            (
                "У исходного гибрида верный абзац 568 и ответ «4». Линейный реранкер выбрал абзац 228. "
                "Фраза «по одной полосе» дословно встречается в нём, но относится к другому контексту. "
                "Проверка цитаты пропустила содержательную ошибку."
            ),
        ),
    ]:
        r.text(X, r.y - 12, f"{cat}    /    ID {qid}", 10, "Sans Bold", TEAL)
        r.y -= 19
        r.paragraph("<b>" + q + "</b>  " + desc)
    r.small(
        "Сравниваем старый поиск с RRF и линейным реранкером при одинаковой Qwen3.6-27B Q4_K_M. Адаптивный каскад исправил промах в вопросе 72457 и вернул абзац 568. Номера абзацев относятся к локальному корпусу SberQuAD. Слова ответа сверяются с источником до вычисления метрик."
    )
    r.section("7   Выводы и ограничения")
    r.paragraph(
        "На едином корпусе Hit@1 вырос с 75,62% до 95,47% с линейным реранкером и до "
        "96,96% с адаптивным каскадом. "
        "Абляция показала, что небольшой реранкер на признаках исправляет ошибки RRF даже без "
        "внимания. У линейного внимания выявлено отдельное преимущество по скорости "
        "перед softmax при тысяче кандидатов. На рабочей глубине 10 этого преимущества нет. В другой задаче, при извлечении границ цитаты, Gated DeltaNet обошла MHA на двух наборах. Обе модели существенно уступают специализированному RuBERT на SberQuAD."
    )
    r.paragraph(
        "В расширенном корпусе BGE потребовалось больше шести пар у 365 вопросов. Система "
        "достигла 0,71156 nDCG@10 после анализа validation. На rus-XQuAD перенос дал 0,99073, "
        "сравнение абзацев через Qwen — 0,99312 при внешнем максимуме 0,99093. В отдельном опыте "
        "один порядок с полным окном дал 0,99454, а с ранним выходом по Linear Attention — 0,99502."
    )
    r.section("Практическое применение")
    r.paragraph(
        "Для демонстрации доступен и тематический агент по мотивам ReAct [14]. Он получает "
        "четыре выдержки и темы из кластеризации E5 на 48 групп. Qwen может выбрать источник "
        "или один раз уточнить запрос внутри темы. После этого она возвращает цитату или отказ. "
        "Его качество измерено на 64 новых вопросах. На основной выборке результаты агента не оценивались."
    )
    r.small(
        "Сервис FastAPI с Qdrant поддерживает индексацию собственных документов и отдаёт источник с координатами ответа. Он использует инкрементальную версию BM25 с b = 0. Все таблицы поиска рассчитаны в отдельном эксперименте с фиксированным корпусом."
    )


def build():
    r = Report()
    ret, qa, rus = get("retrieval"), get("qa"), get("rusbeir")
    introduction(r, ret, qa, rus)
    related(r)
    method(r)
    dataset(r)
    setup(r)
    results(r, ret)
    attention(r)
    external(r, rus)
    readers(r, qa)
    diagnostics(r)
    effdl(r)
    span_study(r)
    lengths(r)
    competition(r)
    ties_study(r)
    reference_study(r)
    transfer(r)
    budget(r)
    practice(r)
    rerank_questions(r)
    challenge_table(r)
    challenge_stats(r)
    efficiency(r)
    effdl_origin(r)
    effdl_triton(r)
    effdl_native(r)
    effdl_result(r)
    effdl_agreement(r)
    conclusion(r, qa)
    bibliography(r)
    r.finish()
    r.c.save()


if __name__ == "__main__":
    build()

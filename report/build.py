"""Condensed ODS manuscript. Rebuild with python report/build.py, no model execution."""

import argparse
import html
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report import detailed as base
from report.detailed import INK, NAVY, REPO, SOFT, TEAL, W, Width, X, f, get, link, pct

base.OUT = base.ROOT / "output/pdf/SberQuAD_RAG.pdf"
COLAB = "https://colab.research.google.com/drive/1XvXvb7LcODj-lI7JA17swx_OuiRjK9tL"


class Manuscript(base.Report):
    def __init__(self):
        super().__init__()
        self.prose = []
        self.c.setTitle("Как сократить затраты на поиск ответа. Gated DeltaNet и локальная Qwen")

    def paragraph(self, s, *args, **kwargs):
        if self.n < 9:
            self.prose.append(html.unescape(re.sub(r"<[^>]*>", "", s)))
        if not args and self.n in (3, 4, 6, 7, 8):
            kwargs.update(size=11.4, line=14.45, gap=6)
        super().paragraph(s, *args, **kwargs)

    def finish(self):
        print(self.n, "bottom", round(self.y))
        if self.y < 46:
            raise ValueError(f"Page {self.n} overflow: {self.y}")
        self.line(43)
        self.text(X, 27, "Поиск ответа    /    Gated DeltaNet и локальная Qwen", 8.5, "Sans", SOFT)
        self.text(W - X, 27, str(self.n), 9, "Sans Bold", TEAL, "right")
        self.c.showPage()

    def table(self, headers, rows, *args, **kwargs):
        if self.n < 9:
            self.prose.append(
                " | ".join(headers) + "\n" + "\n".join(" | ".join(map(str, row)) for row in rows)
            )
        super().table(headers, rows, *args, **kwargs)

    def note(self, s):
        self.paragraph(s, 10.0, 13.2, 8, "Sans", SOFT, False)

    def bars(self, stages):
        width = Width - 157
        maximum = max(sum(v) for _, v in stages)
        colors = [NAVY, "#29A890", "#CC8437"]
        for name, v in stages:
            self.y -= 22
            self.text(X, self.y, name, 9.5, "Sans", INK)
            x = X + 100
            for t, color in zip(v, colors, strict=True):
                w = width * t / maximum
                if w > 0:
                    self.box(x, self.y - 1, w, 11, color)
                x += w
            self.text(W - X, self.y, f(sum(v), 1) + " с", 9.6, "Sans Bold", NAVY, "right")
        self.y -= 22
        x = X
        for k, w, c in zip(
            ("Поиск и BGE", "Отбор и ранжирование", "Генерация Qwen"),
            (132, 188, 115),
            colors,
            strict=True,
        ):
            self.box(x, self.y, 9, 9, c)
            self.text(x + 15, self.y, k, 9.4, "Sans", SOFT)
            x += w
        self.y -= 10


def first(r):
    r.page("Аннотация и введение")
    r.text(X, r.y, "Как сократить затраты на поиск ответа", 23.7, "Serif Bold", NAVY)
    r.y -= 25
    r.text(X, r.y, "Gated DeltaNet и локальная Qwen для отбора источников", 15.4, "Serif", TEAL)
    r.y -= 29
    r.text(X, r.y, "Дмитрий Станиславчук-Абовский", 11.7, "Sans Bold", INK)
    r.text(W - X, r.y, "Декабрь 2026", 10, "Sans", SOFT, "right")
    r.y -= 10
    r.section("Аннотация")
    r.paragraph(
        "Мы исследовали, когда при поиске ответа стоит повторно сравнивать источники с помощью большой языковой модели. На 512 вопросах SberQuAD замена поиска при неизменной Qwen3.6-27B повысила F1 ответа с 61,75 до 79,52%. На русской части XQuAD основной каскад получил 0,99312 по nDCG@10 при максимуме 0,99093 в двух открытых таблицах. В отдельном эксперименте компактная Gated DeltaNet (GDN) выбирала спорные вопросы и сокращала тексты для повторного ранжирования. На 64 вопросах полный цикл занял 159,33 вместо 183,65 с. На всей выборке из 1 190 вопросов экономия вызовов и сокращение контекста стоили четырёх верных первых мест. Для задач с несколькими источниками мы добавили в GDN-2 графовое управление памятью. На тесте ProofWriter модель выбрала все посылки без лишних позиций в 489 из 862 случаев. С обнулённой памятью она справилась в 469 случаях, графовое внимание — в 490."
    )
    r.note(
        "Код проекта  ·  "
        + link(REPO, "github.com/dmitriy5143/vector_search")
        + "    /    "
        + link(COLAB, "Измерения в Colab")
    )
    r.section("1   Введение")
    r.paragraph(
        "Пользователь хочет получить короткий ответ и открыть абзац, который его подтверждает. Если система выбрала неверный абзац, даже дословная цитата может ввести в заблуждение. Поэтому мы отдельно измеряем качество поиска, точность ответа и время от поступления вопроса до проверки цитаты."
    )
    r.path()
    r.small(
        "Рис. 1. Базовый путь вопроса на SberQuAD. В расширенной версии каскада уверенность в лидере определяет, сколько кандидатов получит следующая модель."
    )
    r.paragraph(
        "Проверяем два способа снизить затраты. Первый позволяет маленькой модели решать, когда вызвать Qwen и что ей показать. Второй ускоряет вычисления самой маленькой модели. Чтобы выяснить, когда полезна её память, переходим от поиска одного абзаца к последовательному выбору всех посылок доказательства."
    )
    r.paragraph(
        "Сильный ориентир для русскоязычного поиска дают открытые результаты RusBEIR [3–5]. Сравниваем методы в одинаковом корпусе. Для проверки экономии фиксируем модель ответа, входные вопросы и порядок обработки."
    )
    r.section("1.1   Вклад участников")
    r.paragraph(
        "В исходном проекте Дмитрий Станиславчук-Абовский реализовал гибридный поиск, Полина Кремнева добавила реранкер, Екатерина Зинякова и Карина Денисова тестировали систему. Дмитрий продолжил проект индивидуально. ИИ-ассистент Codex участвовал в работе над кодом, экспериментами и текстом, а также составил 64 дополнительных вопроса по абзацам SberQuAD. В основные выборки эти вопросы не входят."
    )


def related(r):
    r.page("Предыдущие исследования", "2   Что известно о поиске и чтении")
    r.paragraph(
        "В SberQuAD участники составляли вопросы по абзацам русской Википедии. В оригинальном эксперименте читатель сразу получал правильный текст [1]. В системе с поиском и генерацией ответа (RAG) этот текст ещё нужно найти [2]. Разделение двух этапов позволяет отличить ошибку поиска от неверно выбранных границ ответа."
    )
    r.section("2.1   Результаты для двух постановок")
    r.table(
        ["Задача и источник", "Модель", "Метрика", "Оценка"],
        [
            ["SberQuAD, дан абзац [1]", "DrQA", "F1, %", "75,0"],
            ["SberQuAD, дан абзац [1]", "BERT", "F1, %", "84,8"],
            ["rus-XQuAD, поиск [3]", "mE5-large + BGE", "nDCG@10", "0,98970"],
            ["rus-XQuAD, поиск [4]", "E5-large + BGE", "nDCG@10", "0,99026"],
            ["rus-XQuAD, поиск [5]", "Три системы с BGE", "nDCG@10", "0,99093"],
        ],
        [180, 143, 94, 69],
        (4,),
    )
    r.small(
        "Табл. 1. Первые две строки относятся к извлечению ответа. По статье [3] и таблицам [4], [5] сравниваем поиск одного абзаца на 1 190 вопросах dev. В основной таблице проверены 24 записи, в Lite — 49."
    )
    r.paragraph(
        "На rus-XQuAD три лидера Lite используют разные эмбеддинги — Giga-Embeddings, EmbeddingGemma и mini-FRIDA. Все передают 100 кандидатов BGE-reranker-v2-m3 [5]. У нас кросс-энкодер оценивает 20 или 50 кандидатов, а сложные пятёрки дополнительно сравнивает Qwen. Этот расход нужно учитывать при сопоставлении методов."
    )
    r.section("2.2   Как модели сравнивают документы")
    r.paragraph(
        "BM25 учитывает частоту терминов, их редкость и длину документа [6]. Многоязычная E5 сопоставляет вопрос и абзац по векторам [7]. Можно объединить ранги обоих каналов методом Reciprocal Rank Fusion (RRF) [8] или сложить нормированные оценки. Кросс-энкодер читает каждую пару совместно [9]. Метод FIRST использует вероятности первого токена для сравнения нескольких документов за один запрос [10]. Мы применяем этот принцип без дообучения Qwen."
    )
    r.section("2.3   Короткая память и сжатие")
    r.paragraph(
        "Линейное внимание агрегирует ключи и значения в матрице фиксированного размера [11]. Gated DeltaNet дополнительно забывает часть состояния и обновляет связь между ключом и значением [12]. Мы проверяем, переносится ли точность такой памяти на выбор абзаца и извлечение цитаты."
    )
    r.paragraph(
        "HippoRAG связывает факты графом знаний и применяет Personalized PageRank [13]. REFRAG обучает представление фрагментов для декодера и выборочно раскрывает токены [14]. Мы проверяем сжатие индекса и сокращение текста перед Qwen без изменения декодера."
    )

    r.paragraph(
        "В GDN-2 [18] разные векторы управляют стиранием и записью. Мы связываем их с признаками соседних документов через модуляцию FiLM [19]. Близкие по оценке ошибочные кандидаты служат отрицательными примерами при обучении [20]. Для проверки вклада памяти сохраняем этот же граф в моделях сравнения."
    )


def approach(r):
    r.page("Описание модели", "3   Как устроен каскад")
    r.section("3.1   От двух списков к одному источнику")
    r.paragraph(
        "Для BM25 (k<sub>1</sub> = 1,2, b = 0,75) выделяем слова и числа, приводим их к нижнему регистру, заменяем «ё» на «е» и применяем Snowball. Для multilingual-e5-small усредняем состояния с маской и считаем косинус по 384 признакам. В каждом канале берём топ-100. RRF суммирует 1/(10 + ранг). Для Blend нормируем оценки по первому и сотому результатам, обнуляем отрицательные значения и складываем каналы с весами 0,6 для BM25 и 0,4 для E5."
    )
    r.paragraph(
        "На SberQuAD сеть с четырьмя головами ширины 8 получает по 16 признаков десяти пар, включая оценки поиска, длины и покрытие биграмм. При отрыве лидера Blend не менее 0,35 она сама выбирает лидера. Иначе BGE оценивает шесть пар. При максимуме логитов ниже 0 расширяем список до 50, от 0 до 2 — до 20. К логитам шести пар добавляем оценку сети, при расширении — четырёхкратную оценку Blend."
    )
    r.paragraph(
        "На rus-XQuAD BGE проверяет 20 пар и ещё 30, если отрыв Blend меньше 0,35 и первые шесть логитов BGE отрицательны. При отрыве BGE меньше 3 показываем Qwen пять абзацев в прямом и обратном порядке. Из логарифмов вероятностей цифр первого токена вычитаем максимум, ограничиваем снизу значением −12 и восстанавливаем порядок ID. Ранжируем пятёрку по сумме среднего двух оценок и четверти логита BGE."
    )
    r.section("3.2   Память по словам и отбор для Qwen")
    r.paragraph(
        "Для первых 128 слов берём вектор первого субтокена E5 и восемь признаков. В каждом из двух блоков GDN четыре головы ширины 32. Для нормированного ключа k, значения v и матрицы S с затуханием α записываем долю β ошибки предсказания."
    )
    r.formula("A = α S,        S′ = A + β k (v − Aᵀk)ᵀ.")
    r.paragraph(
        "Оценка абзаца равна логарифму среднего экспонент разностей двух логитов по словам. В экономном режиме складываем вероятности BGE и GDN. Передаём Qwen долю 61/93 спорных вопросов с самой слабой поддержкой лидера BGE. Сохраняем два лучших текста целиком, в остальных берём по 40 слов вокруг максимума. Для ответа всегда возвращаем полный текст победителя."
    )
    r.section("3.3   Графовая память по документам")
    r.paragraph(
        "Для нескольких опор после каждого выбора i передаём каждому свободному j сообщение m из восьми чисел. Оно зависит от признаков обоих документов h и их связи e. Вес a даёт сигмоида линейной функции сообщения."
    )
    r.formula(
        "m(i,j) = tanh(W [h(i), h(j), e(i,j)] + b),      r(j) = Σᵢ a(i,j) m(i,j) / (1 + Σᵢ a(i,j))."
    )
    r.paragraph(
        "FiLM меняет масштаб и сдвиг признаков по r. Для записи добавляем среднее исходящих сообщений к входящим. Этот контекст управляет затуханием α, стиранием u и записью w в двух матрицах 16 × 16. Ключ и значение сохраняем. Звёздочка обозначает поэлементное произведение."
    )
    r.formula("A = diag(α) S,        S′ = A + k [w * v − Aᵀ (u * k)]ᵀ.")
    r.paragraph(
        "Обучаем на собственных решениях. К кросс-энтропии по оставшимся опорам добавляем с весом 0,25 контрастивную потерю. Для каждой опоры сравниваем её логит с тремя сильнейшими ложными кандидатами при температуре 0,5."
    )


def study(r):
    r.page("Данные и эксперимент", "4   Корпуса и разметка")
    r.table(
        ["Набор данных", "Обучение", "Проверка", "Тест", "Выбор источников"],
        [
            ["SberQuAD [1]", "45 328", "5 036", "23 936", "1 из 3 971"],
            ["rus-XQuAD [3], [15]", "—", "1 190", "—", "1 из 240"],
            ["MultiQ [21]", "5 блоков", "1 056", "—", "5 из 50"],
            ["MuSiQue-Ans [22]", "5 000", "2 217", "—", "5 из 17–20"],
            ["CLUTRR [23]", "2 400", "429", "—", "10 из 20"],
            ["ProofWriter D5 [24]", "2 990", "421", "862", "8 из 12–25"],
        ],
        [142, 79, 79, 64, 126],
        (1, 5),
        step=18.6,
    )
    r.small(
        "Табл. 2. Число вопросов и бюджет отбора при проверке. Для SberQuAD приведены исходные размеры, тестовые ответы закрыты. Для последних четырёх наборов указаны рабочие подвыборки. Ссылки на данные собраны на с. 9."
    )
    r.paragraph(
        "В SberQuAD нет ни одного нового абзаца в validation. Каждый из 3 971 текста есть среди 9 078 уникальных абзацев в train. Исключили из обучения совпадающие абзацы и вопросы после нормализации регистра, Unicode, пунктуации и буквы «ё». Осталось 26 922 вопроса к 5 105 абзацам. Из случайных 15 000 примеров в 14 803 нужный источник попал в десятку RRF. На этих списках обучали реранкер. При проверке учитывали все промахи."
    )
    r.paragraph(
        "В русской части XQuAD 48 статей и 1 186 уникальных формулировок. Сохранили повторы и сопоставили каждый вопрос с одним абзацем по ID после поиска. Ответы нужны только для оценки извлечения. Медианная длина абзаца здесь 101 слово против 92 в SberQuAD validation."
    )
    r.paragraph(
        "В MultiQ объединили тексты открытой части в общий корпус и разделили 462 группы связанных вопросов между пятью блоками. В MuSiQue использовали готовых кандидатов с 2–4 опорами. К путям CLUTRR добавили отвлекающие ветви, обучали на 2–4 переходах и проверяли на 5–10. В ProofWriter оставили утверждения с единственным набором из 6–8 посылок и глубиной вывода 4–5."
    )
    r.section("5   Эксперименты")
    r.section("5.1   Метрики")
    r.paragraph(
        "Recall@1 — доля верных первых мест. Вклад верного ранга r в nDCG@10 равен 1/log<sub>2</sub>(1 + r) до десятого места и нулю далее. F1 ответа учитывает пересечение слов с повторами после удаления пунктуации и нормализации пробелов и регистра. За отказ ставим ноль. Для цепочки требуем присутствия всех опор в заданном бюджете."
    )
    r.section("5.2   Обучение и оценка")
    r.paragraph(
        "Используем AdamW. Для списочной сети берём 12 эпох, пакет 128 и шаг 0,003, для классификаторов GDN две эпохи и шаг 0,001. Для цепочек берём шесть эпох, пакет 128 и шаг 0,003. Усредняем оценки трёх инициализаций (42, 43, 44). Для 95%-х доверительных интервалов (ДИ) повторно выбираем целые абзацы, статьи или теории с возвращением. Значимость проверяем парными перестановочными тестами по тем же группам."
    )
    r.section("5.3   Базовые методы")
    r.paragraph(
        "Восстановили поиск версии f00892f [16] с TF-IDF и MiniLM, по 50 кандидатов, с точным косинусом. Сравниваем с BM25, E5, BGE и Qwen без источника. Для ответа по абзацу запрашиваем цитату или отказ при температуре 0 и лимите 64 токена."
    )


def accuracy(r):
    r.page("Результаты поиска", "6   Качество поиска и ответа")
    r.section("6.1   SberQuAD. Что меняет замена поиска")
    x = get("retrieval")["all"]
    x["cascade"] = get("local_cascade")["metrics"]
    m = get("qwen36/qa")["methods"]
    qa = {
        "legacy": m["legacy"],
        "stem": m["stem"],
        "linear": m["linear"],
        "cascade": get("qwen36/local_cascade_qa")["metrics"],
    }
    r.table(
        ["Как выбран абзац", "Recall@1, %", "Recall@5, %", "F1 ответа, %"],
        [
            [name, pct(x[k]["hit1"]), pct(x[k]["hit5"]), pct(qa[k]["f1"]) if k in qa else "—"]
            for k, name in [
                ("legacy", "TF-IDF и MiniLM [16]"),
                ("legacy_ce", "С исходным реранкером"),
                ("stem", "BM25 со стеммингом"),
                ("e5", "E5-small"),
                ("blend", "BM25 и E5, Blend"),
                ("linear", "RRF и линейное внимание"),
                ("cascade", "Каскад с BGE"),
            ]
        ],
        [194, 96, 96, 103],
        (6,),
        step=18.5,
    )
    r.small(
        "Табл. 3. Поиск на 5 036 вопросах validation. Для F1 используем одни и те же 512 вопросов и Qwen3.6-27B Q4_K_M. Прочерк означает, что сравнение ответов не проводили."
    )
    r.paragraph(
        "Каскад нашёл источник первым в 4 883 случаях. По сравнению с исходным поиском F1 вырос на 17,77 п. п. (95% ДИ от 14,53 до 21,07). С эталонным абзацем F1 достиг 81,20%. Лишь 4 170 ответов из 5 036 встречаются в тексте дословно. Проверка цитаты отсекает и часть верных перефразировок."
    )
    r.paragraph(
        "С тем же каскадом Qwen3.8-27B UD-IQ3_S дала 77,48%. Сравнение учитывает и различия квантования. Для остальных опытов выбрали Qwen3.6. Дообученный на SberQuAD читатель RuBERT достиг 80,52%. Сравнение с ним не позволяет разделить вклад архитектуры и обучения на размеченных данных."
    )
    r.section("6.2   rus-XQuAD. Сравнение с опубликованными системами")
    p = get("xquad_challenge")["methods"]
    t = get("effdl/pipeline")["retrieval"]
    v = get("effdl/rescue_93")["fresh"]["methods"]

    def row(label, calls, record):
        return [label, calls, record["correct"], f(record.get("metrics", record)["ndcg10"], 6)]

    r.table(
        ["Вариант", "Вызовы Qwen", "Верно @1", "nDCG@10"],
        [
            row("mini-FRIDA и BGE, наш запуск", 0, p["mini100"]),
            row("BGE, окно 512", 0, p["wide"]),
            row("Основной, два порядка", 190, p["primary"]),
            row("Один порядок, окно 1 024", 93, t["standard"]),
            row("Отбор и сокращение по GDN", 61, t["compressed"]),
            row("Сумма вероятностей BGE и Qwen", 93, v["control"]),
            row("Сумма и проверка GDN", 93, v["gdn"]),
        ],
        [233, 94, 78, 87],
        (2, 6),
        step=18.6,
    )
    r.small(
        "Табл. 4. Все 1 190 вопросов dev. В основной серии 95 списков переданы Qwen дважды. Нижние четыре строки получены после разбора dev и повторной обработки длинных пар с окном 1 024 вместо 512 субтокенов."
    )
    r.paragraph(
        "Основной результат выше максимума Lite [5] на 0,00219 и результата статьи [3] на 0,00342. Для внешних строк доступны только средние. В собственных парных сравнениях после поправки Холма различие с mini-FRIDA и BGE значимо (p = 0,01868), с BGE без Qwen — нет (p = 0,07227)."
    )
    r.paragraph(
        "Если сумма вероятностей сохраняет лидера BGE вопреки Qwen, разрешаем замену при единогласии трёх GDN. Это исправило один выбор между возрастами образцов 505 и 515 млн лет. На этом примере и возникло правило. MLP и полное внимание дали те же списки. Осталось 11 ошибок. Этот результат требует проверки на новых данных."
    )


def memory(r):
    r.page("Интерпретация архитектуры", "6.3   Что запоминает Gated DeltaNet")
    r.paragraph(
        "В бенчмарке EffDL [17] при переносе с 256 на 2 048 позиций только GDN из 13 механизмов превысила 99% и в поиске по ключу, и в выборочном копировании. Поэтому мы проверили, помогает ли та же архитектура находить границы цитаты и выбирать следующий источник."
    )
    r.table(
        ["Механизм", "MQAR, %", "Selective Copy, %", "Цитата, F1 в %"],
        [
            ["Полное внимание (MHA)", "43,13", "10,82", "29,32"],
            ["Linear Attention", "7,56", "8,76", "27,70"],
            ["Kimi Delta Attention", "99,84", "72,41", "—"],
            ["Gated DeltaNet", "99,73", "99,60", "30,87"],
            ["MHA близкого размера", "—", "—", "29,06"],
            ["GDN и MHA последовательно", "—", "—", "31,21"],
        ],
        [196, 79, 110, 105],
        (3,),
        step=18,
        size=9.9,
    )
    r.small(
        "Табл. 5. Первые две задачи взяты из EffDL. Последняя — извлечение до 24 слов из одинакового для всех моделей первого абзаца на 1 190 вопросах rus-XQuAD, включая 16 ошибок поиска. Прочерк означает отсутствие оценки."
    )
    r.paragraph(
        "При близком числе параметров выигрыш GDN над MHA составил 1,82 п. п. F1 до округления (95% ДИ от 0,33 до 3,30). Даже гибрид набрал лишь 31,21%. Поэтому окончательный ответ доверяем Qwen."
    )
    r.section("6.4   Когда нужно выбрать несколько источников")
    s = get("chains/scores")
    test = get("chains/proof_test")
    names = [
        ("mlp", "MLP"),
        ("attention", "Полное внимание"),
        ("gdn", "GDN"),
        ("gdn2", "GDN-2"),
        ("graph", "GDN-2 с графом"),
        ("graph_contrast", "GDN-2 с графом и К"),
        ("graph_mlp", "MLP с графом и К"),
        ("graph_attention", "Внимание с графом и К"),
    ]
    r.table(
        ["Модель", "MultiQ", "MuSiQue", "CLUTRR", "PW dev", "PW test"],
        [
            [
                name,
                *[s[d]["scores"][k]["all"] for d in ("multiq", "musique", "external", "proof")],
                test["scores"][k]["tight_all"],
            ]
            for k, name in names
        ],
        [161, 61, 72, 65, 66, 65],
        (5,),
        step=17.8,
        size=9.7,
    )
    r.small(
        "Табл. 6. Число вопросов со всеми опорами при бюджете из табл. 2. Только последний столбец использует строгую метрику. PW — ProofWriter. К обозначает контрастивное обучение. Оцениваем выбор источников, без генерации ответа."
    )
    r.paragraph(
        "В MultiQ второй поиск по именам увеличил число вопросов с обеими опорами среди 50 кандидатов с 749 до 965. Графовая GDN-2 с контрастивным обучением исправила 68 из 251 промаха прежней системы, но потеряла 42 верных набора. В 91 случае среди кандидатов не хватало хотя бы одной опоры."
    )
    r.paragraph(
        "После анализа dev зафиксировали веса и строгую проверку на 862 примерах из 643 теорий ProofWriter. Модель выбирает восемь посылок. При оценке требуем все k эталонных посылок уже на первых k местах. При обнулении матрицы осталось 469 успехов вместо 489. Выигрыш составил 2,32 п. п. (95% ДИ от 0,58 до 4,04, p = 0,0446 после поправки Холма на три сравнения)."
    )
    r.paragraph(
        "При обучении без модуляции записи сохранились 487 успехов. Графовое внимание решило 490 примеров. Состояние полезно внутри GDN-2, но преимущество способа записи перед альтернативами не установлено."
    )


def gpu(r):
    r.page("Измерения в Colab", "6.5   Что ускоряют ядра Triton")
    r.paragraph(
        "В Google Colab использовали Tesla T4, PyTorch 2.14.1, CUDA 13.0 и Triton 3.8.0. Сравнивали одинаковые веса и входы в FP32. В режиме eager операции запускает Python. В режиме CUDA Graph повторно выполняется заранее записанная последовательность операций. Время подготовки моделей и компиляции исключено."
    )
    r.section("Рекурсия по 128 словам")
    r.paragraph(
        "На пяти парах объединение операций подготовки дало 1,32× для этого этапа и 1,004× для всего читателя. Поэтому перенесли в ядро scan также свёртку, нормализацию, обновление памяти и чтение. Одна группа из 32 потоков обрабатывает одну голову пары. В контроле packed объединены шесть проекций, а рекурсия осталась в PyTorch."
    )
    rows = []
    for a in get("final_gpu/gdn_scan_raw")["rows"]:
        rd = a["reader"]
        v, lo, hi = rd["over_scan"]["native"]
        rows.append(
            [
                "eager" if a["mode"] == "eager" else "CUDA Graph",
                a["batch"],
                *[f(rd["median_us"][k] / 1000, 3) for k in ("native", "packed", "scan")],
                f(v, 3) + "×",
                f(lo, 3) + "–" + f(hi, 3),
            ]
        )
    r.table(
        ["Режим", "Пар", "PyTorch", "packed", "scan", "Ускорение", "95% ДИ"],
        rows,
        [98, 41, 67, 61, 58, 75, 90],
        (1, 3),
        step=19,
    )
    r.small(
        "Табл. 7. Медианное время двухслойного читателя в миллисекундах. Ускорение — медиана парных отношений PyTorch к scan. Применили CUDA Events, шесть порядков по пять повторов, по три прохода в интервале. Интервалы получены бутстрэпом по 30 замерам."
    )
    r.section("Одна запись и весь выбор документов")
    r.paragraph(
        "Для GDN-2 второе ядро объединяет затухание, стирание и запись в две матрицы 16 × 16. Для одного вопроса в режиме CUDA Graph переход с PyTorch на Triton сократил время записи с 34,81 до 3,41 мкс (10,26×). Измерили 30 серий по 24 обновления. Затем заменили эту же операцию внутри трёх обученных моделей с общей траекторией выбора."
    )
    p = get("final_gpu/final_graph")["selection"]
    rows = []
    for a in p["rows"]:
        if a["arch"] != "graph_contrast":
            continue

        def timing(section):
            return [
                *[f(section[k]["p50_ms"], 3) for k in ("torch", "triton")],
                f(section["paired_speedup"], 3) + "×",
            ]

        rows.append(
            [
                "MultiQ" if a["task"] == "multiq" else "ProofWriter",
                a["batch"],
                *timing(a["eager"]),
                *timing(a["graph"]),
            ]
        )
    r.table(
        ["Задача", "B", "eager", "Triton", "Отнош.", "Graph", "Triton", "Отнош."],
        rows,
        [97, 33, 64, 62, 62, 56, 56, 61],
        (0, 2),
        step=19,
        size=9.9,
    )
    r.small(
        "Табл. 8. Полный выбор пяти документов MultiQ или восьми посылок ProofWriter на готовых признаках. Время в мс на пакет из B вопросов. После пяти прогревов сделали 20 синхронных замеров AB/BA. Для MultiQ при B = 32 повторены 16 входов. Медиана отношений отличается от отношения медиан. Значение ниже 1 означает замедление."
    )
    r.paragraph(
        "Во всех 16 конфигурациях отбора совпали выбранные позиции. При переходе на Triton максимальная разница логитов составила 1,91 × 10<super>−6</super>. Оценка документов и обмен сообщениями остаются за пределами ядра. Для одного вопроса MultiQ графовое внимание в CUDA Graph заняло 1,52 мс против 4,01 мс у GDN-2 с Triton."
    )

    joint = get("final_gpu/gpu_joint_128")
    reader = joint["summary"]["reader"]
    total = joint["summary"]["total"]
    lo, hi = total["paired_ci95"]
    r.section("Весь запрос на одной T4")
    r.paragraph(
        f"После 16 пробных пар взяли ещё {len(joint['rows'])} вопросов. В каждой паре E5 искала пять текстов, GDN выделяла цитату, Qwen3-0.6B генерировала 12 токенов. Меняли только реализацию GDN. Входы и ответы совпали. Читатель ускорился в {f(reader['paired_speedup'], 2)} раза. Для всего запроса получили {f(total['paired_speedup'], 3)}× (95% ДИ {f(lo, 3)}–{f(hi, 3)}). На генерацию пришлось 91,5% времени исходной версии.",
        11.4,
        14.4,
        6,
    )


def timing(r):
    r.page("Полный цикл и выводы", "6.6   Время от вопроса до цитаты")
    d = get("final_pipeline/summary")
    a, b = [d["variants"][k]["time_s"] for k in ("standard", "compressed")]
    r.paragraph(
        "В основном опыте на Apple M5 Pro (48 ГиБ) E5 и BGE работают в FP16 на MPS, три GDN — в FP32 на CPU с реализацией на C++, Qwen3.6-27B Q4_K_M — в llama.cpp на Metal. Из dev случайно выбрали 64 вопроса (seed 78044). В четырёх блоках по 16 чередовали порядок AB и BA. Индекс готов, модели прогреты, кэш промптов отключён, одновременно выполняются до трёх запросов к Qwen."
    )
    keys = [
        ("blend", "BM25 и E5 для вопросов"),
        ("bge", "BGE и отбор по отрыву"),
        ("gdn_stage", "Дополнительный E5, GDN и обрезка"),
        ("qwen_rank", "Сравнение источников в Qwen"),
        ("search", "Поиск до получения источника"),
        ("qwen_answer", "Ответ Qwen и проверка цитаты"),
        ("wall", "Весь цикл"),
    ]
    r.table(
        ["Этап, 64 вопроса", "Полный, с", "Сокращённый, с", "Ускорение"],
        [
            [
                name,
                f(a[k], 3) if a[k] >= 0.001 else "<0,001",
                f(b[k], 3),
                f(a[k] / b[k], 3) + "×" if k != "gdn_stage" else "—",
            ]
            for k, name in keys
        ],
        [222, 80, 107, 81],
        (4, 6),
        step=18.6,
        size=10,
    )
    r.small(
        "Табл. 9. Сопоставлены один прямой проход по полным текстам и экономный режим из § 3.2 с квотой на каждый блок. Строка «Поиск» суммирует предыдущие этапы. Замер характеризует пропускную способность при обработке потока."
    )

    def parts(v):
        return [v["blend"] + v["bge"], v["search"] - v["blend"] - v["bge"], v["wall"] - v["search"]]

    r.bars([("Полный текст", parts(a)), ("Сокращение", parts(b))])
    r.small(
        "Рис. 2. Затраты времени на 64 вопроса. Из сэкономленных 24,32 с на поиск пришлось 19,95 с. Ещё 4,37 с составила разница во времени генерации на одинаковых входах."
    )
    r.paragraph(
        "Число вызовов Qwen для ранжирования снизилось с восьми до пяти, объём входа — с 11 222 до 4 594 токенов. При одинаковых пяти вызовах сокращение текста с 7 120 до 4 594 токенов уменьшило время этого этапа с 22,06 до 15,07 с. Сам расчёт GDN занял 0,058 с. Здесь Triton не использовали."
    )
    r.paragraph(
        "Все 64 выбранных источника совпали, 63 верны. Один ответ при одинаковом входе отличался предлогом. F1 составил 66,72 и 66,41% против 6,82% у Qwen без документов в отдельном запуске. Все четыре блока стали быстрее. Для ускорения 1,153× интервал по блокам 1,071–1,248× носит описательный характер."
    )
    r.paragraph(
        "На всём dev при единой квоте из 93 вызовов оставили 61. Число верных первых мест упало с 1 174 до 1 172 после отбора и до 1 170 после сокращения текстов. При ограничениях на память можно вместо этого хранить E5 в INT8. Индекс BM25 и E5 уменьшился с 537,82 до 268,76 КиБ при тех же 1 118 верных лидерах первого этапа, но поиск на CPU замедлился."
    )
    r.section("7   Выводы")
    r.paragraph(
        "Для максимальной точности поиска стоит сравнивать спорные абзацы целиком. Когда важна пропускная способность, GDN помогает сократить число и длину обращений к Qwen. На измеренном потоке полный цикл занял на 13,24% меньше времени. Для выбора нескольких опор графовая память конкурентоспособна на ProofWriter. Следующая проверка требует новых вопросов, особенно со сходными числами и именами."
    )


def sources():
    def arxiv(s):
        return "https://arxiv.org/abs/" + s

    return [
        (
            "Efimov P. et al. (2020).",
            "SberQuAD. Russian Reading Comprehension Dataset. Description and Analysis.",
            arxiv("1912.09723"),
        ),
        (
            "Lewis P. et al. (2020).",
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.",
            arxiv("2005.11401"),
        ),
        (
            "Kovalev G. et al. (2025).",
            "Wikipedia-based Datasets in Russian Information Retrieval Benchmark RusBEIR. Табл. 8.",
            arxiv("2511.05079"),
        ),
        (
            "RusBEIR, снимок 2d78ee5.",
            "Результаты rus-XQuAD, раздел dev.",
            "https://huggingface.co/spaces/kaengreg/rusBEIR/resolve/2d78ee50b9e6b1d4075f18606dd0965686af3d81/data/results.jsonl",
        ),
        (
            "rusBEIR-lite, снимок a8fb725.",
            "Результаты rus-XQuAD, раздел dev.",
            "https://huggingface.co/spaces/sergeyzh/rusBEIR-lite/resolve/a8fb7255285e52ef1eefbecd0399cb4a1517db2e/results.jsonl",
        ),
        (
            "Robertson S., Zaragoza H. (2009).",
            "The Probabilistic Relevance Framework. BM25 and Beyond.",
            "https://doi.org/10.1561/1500000019",
        ),
        (
            "Wang L. et al. (2024).",
            "Multilingual E5 Text Embeddings. A Technical Report.",
            arxiv("2402.05672"),
        ),
        (
            "Cormack G. et al. (2009).",
            "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.",
            "https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf",
        ),
        ("Nogueira R., Cho K. (2019).", "Passage Re-ranking with BERT.", arxiv("1901.04085")),
        (
            "Gangi Reddy R. et al. (2024).",
            "FIRST. Faster Improved Listwise Reranking with Single Token Decoding.",
            "https://aclanthology.org/2024.emnlp-main.491/",
        ),
        (
            "Katharopoulos A. et al. (2020).",
            "Transformers are RNNs. Fast Autoregressive Transformers with Linear Attention.",
            "https://proceedings.mlr.press/v119/katharopoulos20a.html",
        ),
        (
            "Yang S., Kautz J., Hatamizadeh A. (2024).",
            "Gated Delta Networks. Improving Mamba2 with Delta Rule.",
            arxiv("2412.06464"),
        ),
        (
            "Jiménez Gutiérrez B. et al. (2024).",
            "HippoRAG. Neurobiologically Inspired Long-Term Memory for Large Language Models.",
            arxiv("2405.14831"),
        ),
        ("Lin X. et al. (2025).", "REFRAG. Rethinking RAG based Decoding.", arxiv("2509.01092")),
        (
            "Artetxe M., Ruder S., Yogatama D. (2020).",
            "On the Cross-lingual Transferability of Monolingual Representations.",
            arxiv("1910.11856"),
        ),
        (
            "Исходная курсовая работа.",
            "Репозиторий vector_search, версия f00892f.",
            REPO + "/tree/f00892f71e61d76b8ad5115d48a5b3f3ee52a228",
        ),
        (
            "Авторский бенчмарк EffDL.",
            "AttentionBenchmark, данные и код механизмов памяти, версия a4d30c0.",
            "https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/a4d30c0de965e82f933afe4046013d19b8398b64",
        ),
        (
            "Hatamizadeh A., Choi Y., Kautz J. (2026).",
            "Gated DeltaNet-2. Decoupling Erase and Write in Linear Attention.",
            arxiv("2605.22791"),
        ),
        (
            "Perez E. et al. (2018).",
            "FiLM. Visual Reasoning with a General Conditioning Layer.",
            arxiv("1709.07871"),
        ),
        (
            "Xiong L. et al. (2021).",
            "Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval.",
            arxiv("2007.00808"),
        ),
        (
            "Fenogenova A. et al. (2024).",
            "MERA. A Comprehensive LLM Evaluation in Russian.",
            "https://aclanthology.org/2024.acl-long.534/",
        ),
        (
            "Trivedi H. et al. (2022).",
            "MuSiQue. Multihop Questions via Single-hop Question Composition.",
            arxiv("2108.00573"),
        ),
        (
            "Sinha K. et al. (2019).",
            "CLUTRR. A Diagnostic Benchmark for Inductive Reasoning from Text.",
            arxiv("1908.06177"),
        ),
        (
            "Tafjord O., Dalvi B., Clark P. (2021).",
            "ProofWriter. Generating Implications, Proofs, and Abductive Statements over Natural Language.",
            "https://aclanthology.org/2021.findings-acl.317/",
        ),
    ]


def bibliography(r):
    r.page("Источники", "Литература и воспроизводимость")
    for j, (who, name, url) in enumerate(sources(), 1):
        r.paragraph(f"<b>[{j}]</b> {who} " + link(url, name), 10.45, 12.6, 5.2, justify=False)
    r.section("Данные и материалы для проверки")
    r.paragraph(
        "Данные  ·  "
        + link(
            "https://huggingface.co/datasets/kuznetsoffandrey/sberquad/tree/deb870ee29b280657470f2c3851e9b23899fdbc3",
            "SberQuAD",
        )
        + "     /     "
        + link(
            "https://huggingface.co/datasets/kaengreg/rus-xquad/tree/10e84c49c62a703744e15477894e10e5ecda8035",
            "rus-XQuAD",
        )
        + "     /     "
        + link(
            "https://huggingface.co/datasets/kaengreg/rus-xquad-qrels/tree/78fe3acd94ae4d463d5545755cc5a007c8c71dd8",
            "Эталонные ID",
        )
        + "     /     "
        + link(
            "https://github.com/google-deepmind/xquad/blob/7d30520c717524000f0d9d2f9c10a069acd9d285/xquad.ru.json",
            "Ответы XQuAD",
        )
    )
    r.paragraph(
        "Цепочки  ·  "
        + link(
            "https://huggingface.co/datasets/MERA-evaluation/MERA/blob/15c0e5b8e27551b50aa27f5497074810c8740661/data/multiq/train.jsonl",
            "MultiQ",
        )
        + "     /     "
        + link("https://github.com/stonybrooknlp/musique", "MuSiQue-Ans")
        + "     /     "
        + link(
            "https://github.com/kliang5/CLUTRR_huggingface_dataset/tree/e5b496941e91abb7c319d2618a3ce96752bc4ab7",
            "CLUTRR",
        )
        + "     /     "
        + link(
            "https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip",
            "ProofWriter",
        )
    )
    r.paragraph(
        "К отчёту приложен архив исследовательской версии с кодом, весами малых моделей, выдачами и сырыми замерами. В каталоге docs см. reproduce.md, chain_reproduce.md, final_gpu.md и final_pipeline.md. Данные и большие модели загружаются отдельно."
    )
    r.note(
        "Открытые таблицы [4] и [5] проверены 30 декабря 2026 г. Протоколы сравнений приведены в docs/xquad_protocol.md, docs/chain_protocol.md и docs/chain_holdout.md."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prose", type=Path)
    parser.add_argument("--output", type=Path, default=base.OUT, help="PDF destination")
    opt = parser.parse_args()
    base.OUT = opt.output
    # Keep builds byte-stable with the same fonts and dependency versions.
    release_date = datetime(2026, 12, 30, tzinfo=UTC)
    os.environ.setdefault("SOURCE_DATE_EPOCH", str(int(release_date.timestamp())))
    r = Manuscript()
    for fn in (
        first,
        related,
        approach,
        study,
        accuracy,
        memory,
        gpu,
        timing,
        bibliography,
    ):
        fn(r)
    r.finish()
    r.c.save()
    if opt.prose:
        opt.prose.write_text("\n\n".join(r.prose) + "\n")
        notes = []
        for j, (author, title, url) in enumerate(sources(), 1):
            date = re.search(r"\((\d{4})\)", author)
            published = date[1] if date else "дата обращения 30.12.2026"
            author = author.split(" (")[0]
            host = url.split("/")[2]
            notes.append(
                f'**Source**: [{j}] {author.rstrip(".")}, "{title.rstrip(".")}," *{host}*, {published}.\n{url}'
            )
        opt.prose.with_suffix(".refs").write_text("\n\n".join(notes) + "\n")


if __name__ == "__main__":
    main()

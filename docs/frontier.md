# Что известно о лучших результатах на SberQuAD

Источники и слепки публичных таблиц проверены 28 декабря 2026 года. В обзоре разделены статьи, отчёты авторов моделей, результаты из открытых репозиториев и собственные измерения. Поиск охватывал arXiv, ACL Anthology, «Диалог», публикации, цитирующие статью о SberQuAD, GitHub и Hugging Face. Это проверяемые ориентиры, без гарантии полноты.

**У проекта есть сильный результат по поиску.** На SberQuad-retrieval каскад `expanded` достиг nDCG@10 0,71057 при расчёте по исходным ID. Лучший результат в зафиксированной таблице авторов RusBEIR равен 0,70903. В независимой таблице есть 0,72335, а в другой статье с тем же названием задачи встречается 0,8701. Разобрать эту разницу без знания правил обработки одинаковых документов невозможно. Доказательств абсолютного SOTA нет.

**Для извлечения ответа полезнее всего прямое сравнение на одинаковых входах.** На 512 вопросах после одного и того же поиска внешний RuBERT получил F1 80,52%, Qwen3.6-27B — 79,52%, Qwen3.8-27B — 77,48%. У первого уже было обучение на SberQuAD. Результат относится к выделению короткой цитаты и ничего не говорит о способности моделей писать развёрнутые ответы.

## 1. В разных версиях SberQuAD по 5 036 вопросов, но состав различается

Рабочий набор — [kuznetsoffandrey/sberquad, ревизия deb870e](https://huggingface.co/datasets/kuznetsoffandrey/sberquad/tree/deb870ee29b280657470f2c3851e9b23899fdbc3/sberquad). У всех 5 036 строк `validation` есть ответ. В 23 936 строках `test` ответы пусты. Корпус из уникальных строк `validation` содержит 3 971 абзац. Все эти абзацы встречаются среди 45 328 строк исходного `train`. По одному вопросу в двух частях совпадает дословно. Подробности есть в [аудите](../results/dataset.json).

Исходный [загрузчик HF](https://huggingface.co/datasets/kuznetsoffandrey/sberquad/blob/92d74b272206a76fb3fec1f0355acab370a4de3a/sberquad.py) сопоставляет файлу `dev_v1.0.json.gz` раздел `validation`. Сверка старых файлов с современным Parquet дала следующие результаты.

| Источник оценочных примеров | Вопросов | Разных абзацев | Общих ID с HF validation | Совпало троек ID, вопрос, абзац |
|---|---:|---:|---:|---:|
| [HF dev v1.0](https://huggingface.co/datasets/kuznetsoffandrey/sberquad/resolve/92d74b272206a76fb3fec1f0355acab370a4de3a/data/dev_v1.0.json.gz) | 5 036 | 3 971 | 5 036 | 5 036 |
| [DeepPavlov dev v1.1](https://files.deeppavlov.ai/datasets/sber_squad-v1.1.tar.gz) | 5 036 | 3 951 | 492 | 492 |
| [DeepPavlov clean dev v1.1](https://files.deeppavlov.ai/datasets/sber_squad_clean-v1.1.tar.gz) | 5 036 | 3 951 | 492 | 491 |

**4 544 из 5 036** вопросов каждого dev v1.1 по ID и формулировке находятся в HF train. Обратная проверка также обнаружила 4 544 вопроса HF validation в train v1.1. Использование весов, обученных на другом разбиении, создаёт риск попадания проверочных вопросов в обучение. Фраза «модель обучена на SberQuAD» сама по себе не позволяет исключить этот риск.

<details>
<summary>Повторить сверку в памяти из корня проекта</summary>

Нужны локальные файлы SberQuAD из проекта и сеть для загрузки двух архивов, одного JSON с данными и одного файла прогнозов. Код проверяет контрольные суммы и не распаковывает файлы на диск.

```python
import gzip, hashlib, io, json, tarfile
import numpy as np
import requests
from src.experiment.data import rows
from src.experiment.metrics import qa_metrics

def fetch(url, checksum):
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    assert hashlib.sha256(response.content).hexdigest() == checksum
    return response.content

def samples(obj):
    return {int(q["id"]): (q["question"], p["context"], [a["text"] for a in q["answers"]])
            for d in obj["data"] for p in d["paragraphs"] for q in p["qas"]}

def compare(key, data):
    print(key, len(data), len({v[1] for v in data.values()}))
    for split in ("train", "validation"):
        hf = {r["id"]: (r["question"], r["context"]) for r in rows(split)}
        keys = hf.keys() & data.keys()
        print(split, len(keys), sum(hf[i][0] == data[i][0] for i in keys),
              sum(hf[i] == data[i][:2] for i in keys))

raw = fetch("https://huggingface.co/datasets/kuznetsoffandrey/sberquad/resolve/"
            "92d74b272206a76fb3fec1f0355acab370a4de3a/data/dev_v1.0.json.gz",
            "a9145c18e890e84fd070272fcaa607a688efd61debf36b89bc2b96654ac77d18")
compare("HF 1.0", samples(json.loads(gzip.decompress(raw))))
pred = json.loads(fetch("https://huggingface.co/Den4ikAI/rubert_large_squad_2/resolve/"
                        "05c8a6b571ddcc1f9c6c93a3f92f728211edb986/predictions_.json",
                        "50ae153b862227f9cae5994022d43e8f7d35e1b783e123527914fd2c1eea8e33"))
for suffix, sha in [
    ("", "f407957da59fd998385df97c73cb82306bf91ece1998da6381df5144f20db128"),
    ("_clean", "5f5ba3e1a9344e72a60b701f8c30b52536df860810654a899dcf441714d0d40a"),
]:
    url = f"https://files.deeppavlov.ai/datasets/sber_squad{suffix}-v1.1.tar.gz"
    with tarfile.open(fileobj=io.BytesIO(fetch(url, sha))) as archive:
        dev = samples(json.load(archive.extractfile("dev-v1.1.json")))
        compare("dev" + suffix, dev)
        compare("train" + suffix, samples(json.load(archive.extractfile("train-v1.1.json"))))
    assert {str(i) for i in dev} == pred.keys()
    print("EM, F1", np.mean([qa_metrics(pred[str(i)], v[2]) for i, v in dev.items()], axis=0))
```

</details>

## 2. Читатель с известным абзацем

В таблице EM и токенный F1 даны в процентах. Для каждого результата важны источник, версия данных и нормализация. Строки с разными протоколами не образуют общую турнирную таблицу.

| Источник | Модель или режим | EM | F1 | Что удалось проверить |
|---|---|---:|---:|---|
| [Ефимов и соавт., CLEF 2020, §3 и табл. 7 препринта](https://arxiv.org/pdf/1912.09723#page=6) | BERT | 66,60 | 84,80 | Деление DeepPavlov 45 328 / 5 036. Статья не фиксирует контрольную сумму архива. |
| [Коновалов и соавт., «Диалог» 2020, табл. 2](https://dialogue-conf.org/media/5194/konovalovvpplusetal-118.pdf#page=6) | RuBERT, validated mode | 65,83 | 84,19 | Заявлено то же деление, что у Ефимова. В fixed mode для той же модели 61,78 / 81,14. |
| [WikiOmnia, 2022, сноска 14](https://arxiv.org/pdf/2204.08009#page=7) | RuBERT после синтетических примеров ruGPT-3 и SberQuAD | 67,71 | 86,64 | Указан dev. На отдельном test получено 66,57 / 85,88. Совпадение ID с HF не установлено. |
| [WikiOmnia, табл. 4, строка 6](https://arxiv.org/pdf/2204.08009#page=8) | RuBERT после 100 тыс. примеров ruT5 и двух эпох SberQuAD | 66,96 | 86,03 | Это test авторов. В их же таблице RuBERT без WikiOmnia получил 66,46 / 85,93 на test. |
| [Галеев, Титов и Волков, 2024, с. 39–46](https://journals.rcsi.science/2409-5419/article/view/470086/ru_RU) | RuBERT до прореживания | 67,31 | 85,47 | В [описании данных, §1.2](https://www.h-es.ru/images/archive/Nom-1-2024.pdf#page=39) указаны Hugging Face и 45 328 обучающих примеров. Точные ID оценки не приведены. После удаления около 39 млн весов получено 63,28 / 82,48. |
| [Документация DeepPavlov](https://docs.deeppavlov.ai/en/master/features/models/SQuAD.html) | squad_ru_bert | 66,21 | 84,71 | В [доступной конфигурации](https://github.com/deeppavlov/DeepPavlov/blob/5f9fbed0c7191466bc7621e604b810f66f254c03/deeppavlov/configs/squad/squad_ru_bert.json) указан clean v1.1. Версию прогона таблица не уточняет. |
| [Карточка AlexKay](https://huggingface.co/AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru/blob/6cc14366f0cc95428a695d30594a93dd6935d800/README.md) | XLM-R large, SQuAD + SberQuAD | 65,30 | 84,30 | Авторское число без списка ID. |
| [Прогнозы Den4ikAI](https://huggingface.co/Den4ikAI/rubert_large_squad_2/resolve/05c8a6b571ddcc1f9c6c93a3f92f728211edb986/predictions_.json) | rubert_large_squad_2 | 64,26 | 82,61 | Наш пересчёт по всем 5 036 ID исходного dev v1.1 с помощью `qa_metrics`. |
| [ru_qa_system, публичный отчёт](https://github.com/MilyaushaShamsutdinova/ru_qa_system/tree/e0544697d7469c8f0cde8719423c1053c71507ba) | RuBERT | 62,49 | 82,10 | HF validation, [оценщик squad_v2](https://github.com/MilyaushaShamsutdinova/ru_qa_system/blob/e0544697d7469c8f0cde8719423c1053c71507ba/model/utils.py#L246). |
| [Belladonna03, 16.01.2026, таблица экспериментов](https://github.com/Belladonna03/nlp_course/blob/3b483c2e620fd92e04de5fb2bda205a7ec35fd2e/results/extractive_experiments.csv) | RuBERT, окно 512, перекрытие 128 | 65,31 | **84,91** | [Ноутбук](https://github.com/Belladonna03/nlp_course/blob/3b483c2e620fd92e04de5fb2bda205a7ec35fd2e/notebooks/02_extractive_experiments.ipynb) показывает все 5 036 строк HF validation и оценщик `squad`. При 384/64 выше EM — 65,65 при F1 84,84. |
| [Belladonna03, сводка генерации](https://github.com/Belladonna03/nlp_course/blob/3b483c2e620fd92e04de5fb2bda205a7ec35fd2e/results/generative_rut5_summary.json) | ruT5-base | 63,30 | 83,26 | 5 036 примеров. Метрики обозначены `mean_em_simple` и `mean_f1_simple`. |

Высокий ориентир для версии с Hugging Face — F1 85,47 у Галеева и соавторов. Для воспроизведения на всех 5 036 вопросах полезнее всего эксперимент Belladonna03 с F1 84,91. В нём доступны код, размеры выборок и параметры окна. Это опубликованный учебный эксперимент. Подтверждения абсолютного рекорда или оценки организаторами курса нет.

### Почему свежие статьи не всегда отвечают на тот же вопрос

- В [ALoFTRAG, 2025, §4.3 и табл. 2](https://arxiv.org/pdf/2501.11929#page=5) указаны те же размеры корпуса и выборки, 3 971 и 5 036. BGE-M3 выбирает до десяти абзацев. При промахе в список вставляют правильный абзац и перемешивают кандидатов. Затем Qwen2-7B-Instruct отвечает и указывает источники. Ответы оценивает GPT-4o. У полной системы правильность ответов составила 88,6%, доля верных ссылок — 88,5%. Это проверка выбора и генерации при гарантированном наличии источника.
- В [TA-Bench, 2025, стр. 3–4](https://link.springer.com/content/pdf/10.1134/S1064562425700395.pdf#page=3) указан SberQuAD validation. В таблице приведены, в частности, ROUGE и BERTScore. Их значения нельзя переносить в колонку токенного F1.
- В [Little Brains, Big Feats, 2026, табл. 1](https://arxiv.org/pdf/2606.30062#page=8) взято 100 примеров SberQuAD в составе смешанного набора для проверки моделей-оценщиков. Это другой объём и другая целевая задача.

### Прямой эксперимент с открытыми весами

Проверили [MilyaShams/rubert-russian-qa-sberquad](https://huggingface.co/MilyaShams/rubert-russian-qa-sberquad/tree/e91859a0f4e34ce2208074dd14b94d7c932614cf), 177 264 386 параметров. Карточка указывает обучение на SberQuAD, без точного списка ID. Нельзя считать эту модель обученной с тем же фильтром пересечения абзацев, который используется в проекте. Метрики ниже получены заново.

| Вход RuBERT | Вопросов | Дословное совпадение, % | EM, % | F1, % |
|---|---:|---:|---:|---:|
| Эталонный абзац | 5 036 | 49,48 | 63,32 | 83,43 |
| Тот же абзац, первые 128 слов | 5 036 | 48,69 | 62,31 | 82,11 |
| Эталонный абзац, выборка Qwen | 512 | 48,44 | 59,38 | 82,46 |
| Первый результат каскада | 512 | 47,27 | 57,81 | 80,52 |
| Первый результат каскада, 128 слов | 512 | 45,90 | 56,45 | 78,75 |
| Эталонный абзац, новые вопросы | 64 | 67,19 | 68,75 | 81,57 |
| Те же новые вопросы, 128 слов | 64 | 67,19 | 68,75 | 81,57 |

В столбце дословных совпадений учитывается регистр, пунктуация и пробелы. [Метрики проекта](../src/experiment/metrics.py) приводят ответ к нижнему регистру, удаляют знаки пунктуации Unicode и выравнивают пробелы. При [нормализации DeepPavlov для SQuAD v1](https://github.com/deeppavlov/DeepPavlov/blob/5f9fbed0c7191466bc7621e604b810f66f254c03/deeppavlov/metrics/squad_metrics.py), где удаляется ASCII-пунктуация и английские артикли, получаем на полном validation **63,30 EM и 83,40 F1**. Именно эту строку разумно сопоставлять с результатом RuBERT из ноутбука Belladonna03.

[Прогон на MPS](../src/experiment/strong_qa.py) использует FP32, пакеты по 32, пары «вопрос, абзац» и окна по 512 токенов с перекрытием 96. Для ответа максимизируется сумма оценок начала и конца внутри абзаца, длина ограничена 30 токенами WordPiece. В коротком режиме до токенизации оставлен исходный префикс до конца 128-го непробельного слова, вопрос в лимит не входит. В режиме 128 слов [лучший по F1 вариант SynthLM на полном validation](../results/effdl/span_results.json) с Gated DeltaNet получил 34,39 EM и 56,65 F1. Различаются предобучение, входные признаки, выборка обучения и правила выбора границ ответа. Списывать этот разрыв на механизм внимания нельзя.

**Парная оценка.** На фиксированных 512 примерах взяты разности токенного F1 в процентных пунктах. 95%-е интервалы получены по 2 000 бутстреп-выборкам с возвращением по 493 группам эталонных абзацев. Поправка за множественные сравнения не применялась.

| Вход | RuBERT, % | Qwen, % | Разность | 95%-й интервал |
|---|---:|---:|---:|---:|
| Эталон, [Qwen3.8-27B](../results/qa.json) | 82,46 | 79,06 | +3,40 | от +0,58 до +6,20 |
| Эталон, [Qwen3.6-27B](../results/qwen36/qa.json) | 82,46 | 81,20 | +1,26 | от −1,44 до +3,91 |
| Каскад, [Qwen3.8-27B](../results/local_cascade_qa.json) | 80,52 | 77,48 | +3,04 | от +0,25 до +5,81 |
| Каскад, [Qwen3.6-27B](../results/qwen36/local_cascade_qa.json) | 80,52 | 79,52 | +1,01 | от −1,60 до +3,62 |

После каскада на 500 из 512 вопросов исходный абзац выбран верно. У RuBERT 125 побед и 90 поражений по F1 относительно Qwen3.8. Генератор может отказаться от ответа, а этот RuBERT всегда возвращает фрагмент. Все проверяемые вопросы в эталонном корпусе имеют ответ. Влияние отказов на запросах без ответа здесь оценить нельзя.

[Сводка и SHA-256](../results/strong_qa.json) и [массивы цитат](../results/strong_qa.npz) сохраняют результаты без исходных текстов. В каждой строке лежат индекс абзаца, начальное смещение в символах и длина. Два запуска с разным устройством или пакетом могут дать небольшие численные расхождения.

```bash
# Из корня репозитория в окружении экспериментов
python -m src.experiment.strong_qa --device mps
python -m pytest -q tests/test_strong_qa.py
python -m src.experiment.strong_qa --compare
```

Первый вызов загружает проверенные файлы модели, включая только веса в формате safetensors, и заново строит результаты. Для проверки уже опубликованных чисел достаточно данных SberQuAD, последних двух команд и сохранённых результатов. Доступны устройства `cpu`, `mps` и `cuda`.

## 3. Поиск по SberQuad-retrieval в RusBEIR

Здесь система ранжирует [17 474 исходных документа](https://huggingface.co/datasets/kaengreg/sberquad-retrieval) для [5 036 вопросов validation](https://huggingface.co/datasets/kaengreg/sberquad-retrieval-qrels). У каждого вопроса один положительный ID. Поэтому Recall@10 совпадает с долей вопросов, где правильный ID присутствует в первой десятке. Для nDCG@10 вклад ответа на месте *r* равен 1 / log₂(1 + *r*) до десятого места включительно и нулю за его пределами. Все числа в разделе даны в шкале 0–1.

| Источник | Метод | nDCG@10 | Recall@10 |
|---|---|---:|---:|
| [Ковалёв и соавт., 2025, табл. 3 и 5](https://arxiv.org/pdf/2504.12879#page=8) | BM25 | 0,68190 | 0,96470 |
| [Там же, Recall@10 в приложении](https://arxiv.org/pdf/2504.12879#page=11) | BGE-M3 | 0,68260 | 0,91940 |
| [Там же](https://arxiv.org/pdf/2504.12879#page=11), [повтор nDCG в табл. 8 другой статьи](https://arxiv.org/pdf/2511.05079#page=14) | BM25 + BGE-reranker-v2-m3 | 0,70340 | 0,97320 |
| [RusBEIR, слепок от 11.08.2026](https://huggingface.co/spaces/kaengreg/rusBEIR/resolve/2d78ee50b9e6b1d4075f18606dd0965686af3d81/data/results.jsonl) | BM25 + Qwen3-Reranker-8B | 0,70903 | 0,97419 |
| [RusBEIR-lite, слепок от 11.12.2026](https://huggingface.co/spaces/sergeyzh/rusBEIR-lite/resolve/a8fb7255285e52ef1eefbecd0399cb4a1517db2e/results.jsonl) | Giga-Embeddings-instruct | 0,72335 | 0,95770 |
| [Тот же слепок Lite](https://huggingface.co/spaces/sergeyzh/rusBEIR-lite/resolve/a8fb7255285e52ef1eefbecd0399cb4a1517db2e/results.jsonl) | Giga-Embeddings-instruct + BGE-reranker-v2-m3 | 0,70766 | 0,98411 |
| [Расчёт проекта](../results/rusbeir.json) | expanded | 0,71057 | 0,98491 |
| [Расчёт проекта](../results/rusbeir.json) | joint_expanded | 0,71156 | 0,98471 |

[Скрипт сверки](../scripts/check_tables.py) читает поле `scores.datasets.sberquad-retrieval` и выбирает максимумы **по каждой метрике отдельно**. В [выгрузке](../results/tables.json) авторов 24 записи. Лучшая по nDCG@10 строка датирована 29 июля 2026 года и помечена `verified=false`. В независимой таблице Lite 49 записей. Её лучшие строки по обеим метрикам датированы 11 августа и помечены `verified=true`. В двух таблицах совпадают пути к корпусу и разметке этой задачи.

Для `expanded` разница с лучшим nDCG@10 в таблице авторов равна +0,00154, с максимумом Lite — −0,01278. Превышение максимального Recall@10 Lite соответствует всего **четырём дополнительным попаданиям** при том же числе вопросов, если восстановить числитель из опубликованного округления. Для проверки значимости нужны результаты конкурентов по каждому вопросу. `expanded` использует готовые веса и эвристики, проверявшиеся на validation. В `joint_expanded` добавлен ранжировщик, обученный на отфильтрованных строках SberQuAD train. Эти экспериментальные результаты не подтверждают рекорд в режиме zero-shot.

### Почему в другой статье nDCG@10 превышает 0,86

В [препринте Dadas и соавт., версия 2 от 16.09.2026](https://arxiv.org/abs/2609.12913v2) есть отдельная строка SberQUAD-retrieval. В [описании русских задач](https://arxiv.org/pdf/2609.12913v2#page=16) упомянут RusBEIR. Ниже именно значения этой строки, делённые на 100. Средние по всем русским задачам и средние по языкам сюда не включены.

| Модель | nDCG@10 | Где приведено |
|---|---:|---|
| [Pplx-Embed-v1-0.6B](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b/tree/2c4d510dd4a732063c31a0f70193e35067b51fd8) | 0,8701 | [Таблица 7](https://arxiv.org/pdf/2609.12913v2#page=18) |
| [EuroDense-435M](https://huggingface.co/OPI-PIB/EuroDense-435M/tree/f85d99364d912ea5512dc9b629b27802b7caf564) | 0,8662 | [Таблицы 7 и 15](https://arxiv.org/pdf/2609.12913v2#page=24) |
| [Harrier-OSS-v1-0.6B](https://huggingface.co/microsoft/harrier-oss-v1-0.6b/tree/f9b9dc8d367d443f2479d27aa5d8d2850c0774ee) | 0,8642 | [Таблица 7](https://arxiv.org/pdf/2609.12913v2#page=18) |
| Giga-Embeddings-Instruct | 0,7943 | [Таблица 15](https://arxiv.org/pdf/2609.12913v2#page=24) |

Авторские таблицы не устанавливают для этой строки идентичность файлов, раздела, обработки копий и порядка при равных баллах с нашим запуском. Для сравнения важна [проверка дубликатов](literature.md). В корпусе 13 489 уникальных текстов, и у **каждого** размеченного абзаца есть копия. Если всем копиям присвоена одна оценка, они сохранены и упорядочены по убыванию строкового ID, как в [trec_eval](https://github.com/usnistgov/trec_eval/blob/master/form_res_rels.c#L273-L282), то даже при идеальном выборе текста nDCG@10 не выше 0,73320. Эта граница условная. Она перестаёт действовать при изменении хотя бы одного из перечисленных условий.

[Контрольный расчёт](../results/ties.json) меняет только порядок копий в уже полученной выдаче. Для `joint_expanded` получено 0,71156 при убывании строковых ID, 0,86919 при возрастании строковых ID и 0,96637 при убывании числовых ID. При оценке уникальных текстов получается 0,96939. Разница показывает масштаб эффекта. Приписывать авторам статьи какой-либо из этих вариантов без их исходных рангов нельзя. В основной таблице проекта сохранён исходный протокол [оценщика RusBEIR](https://github.com/kaengreg/rusBEIR/blob/a3de04ecb02bb5f4c136d8a04d8b8b569a41d501/beir/retrieval/evaluation.py#L66).

## 4. Сравнение на одном корпусе из 3 971 абзаца

В [публичном проекте DanilaLobanovv/rag-qa-ru](https://github.com/DanilaLobanovv/rag-qa-ru/tree/d328e69cee91b9a1a186d5176e458c823f06e552) опубликованы [результаты по каждой системе](https://github.com/DanilaLobanovv/rag-qa-ru/blob/d328e69cee91b9a1a186d5176e458c823f06e552/reports/retrieval_metrics.json) и достаточно кода для восстановления выборки. [Загрузчик](https://github.com/DanilaLobanovv/rag-qa-ru/blob/d328e69cee91b9a1a186d5176e458c823f06e552/src/rag.py#L23-L33) оставляет по одной копии каждого абзаца HF validation и выбирает 2 000 вопросов без возвращения с `random_state=42`. [Реранкер](https://github.com/DanilaLobanovv/rag-qa-ru/blob/d328e69cee91b9a1a186d5176e458c823f06e552/src/eval_retrieval.py) оценивается на первых 500 из этой последовательности.

Восстановили выборку из фиксированной версии Parquet. Первые 30 вопросов совпали дословно и в исходном порядке с [опубликованным CSV](https://github.com/DanilaLobanovv/rag-qa-ru/blob/d328e69cee91b9a1a186d5176e458c823f06e552/reports/generation_samples.csv). Остальные ID восстановлены из алгоритма. Полный внешний список ID и ранги по вопросам не опубликованы. При равных баллах внешний код засчитывает лучшую возможную позицию, у нас берётся фактическая позиция в сохранённой выдаче. Поэтому ниже сопоставляются числа из отчёта и повторный подсчёт наших метрик на восстановленных вопросах.

| Вопросов | Система | Recall@1 | Recall@3 | Recall@10 | MRR@10 |
|---:|---|---:|---:|---:|---:|
| 2 000 | Внешний RRF | 0,9025 | 0,9595 | 0,9880 | 0,9333 |
| 2 000 | Наш RRF | 0,8900 | 0,9650 | 0,9920 | 0,9302 |
| 2 000 | Наш линейный реранкер | 0,9540 | 0,9830 | 0,9920 | 0,9693 |
| 2 000 | Наш адаптивный каскад | 0,9690 | 0,9905 | 0,9950 | 0,9799 |
| 500 | Внешний RRF | 0,9160 | 0,9640 | 0,9900 | 0,9429 |
| 500 | Внешний RRF + BGE, 20 кандидатов | 0,9720 | 0,9940 | 0,9960 | 0,9823 |
| 500 | Наш адаптивный каскад | 0,9720 | 0,9880 | 0,9960 | 0,9802 |

На 500 вопросах у обеих систем с BGE по 486 попаданий на первом месте и по 498 в первой десятке. У внешнего реранкера выше Recall@3 и MRR@10. Наш каскад направил в BGE 126 вопросов и оценил 1 438 пар. Из кода внешнего метода следует 500 × 20 = 10 000 пар. **Каскад передал в BGE на 85,62% меньше пар.** В это сравнение не включены затраты на первую стадию и локальный линейный реранкер. Оно не измеряет время выполнения на разных машинах.

[Скрипт](../src/experiment/ods.py) пересчитывает [этот срез](../results/ods.json) из замороженной выдачи. Команда `python -m src.experiment.ods --check` работает локально при наличии данных SberQuAD. Дополнительный аргумент `--reference /путь/к/rag-qa-ru` проверяет SHA-256 пяти файлов из указанной ревизии, опубликованные метрики и список первых 30 вопросов. Принадлежность этой работы к определённому курсу не установлена.

### Что показывает замена реранкера

В [собственном прогоне](../results/frontier_rank.json) на 5 036 вопросах в тот же список из шести кандидатов для 1 295 запросов поочерёдно подставляли BGE и [Yuanbao-Reranker-0.6B](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B/tree/67ca28e610fd09986bd572cdf70b880e412a0be3). Затраты второго этапа в каждом случае составили 7 770 пар. Recall@1 по всем вопросам равен соответственно 0,96247 и 0,96505. Разница +0,26 процентного пункта с 95%-м интервалом от −0,08 до +0,59 допускает отсутствие выигрыша. [Адаптивный каскад](../results/local_cascade.json) дал 0,96962 при 16 272 парах. Его преимущество над вариантом с Yuanbao нельзя объяснять одной архитектурой, поскольку изменились бюджет и способ объединения оценок.

### Агентский пример из проекта NLP ODS

[hoshizora54/nlp-project-ods](https://github.com/hoshizora54/nlp-project-ods/tree/05203eb77bd244c29762701d194539837576c3da) сочетает BM25, плотный поиск, HyDE и LLM-реранкинг. В [ноутбуке оценки](https://github.com/hoshizora54/nlp-project-ods/blob/05203eb77bd244c29762701d194539837576c3da/notebooks/03_evaluation.ipynb) выбрано 100 строк **train** с `random_state=42`. В [индексе](https://github.com/hoshizora54/nlp-project-ods/blob/05203eb77bd244c29762701d194539837576c3da/notebooks/02_indexing_opensearch.ipynb) 13 489 абзацев. [CSV](https://github.com/hoshizora54/nlp-project-ods/blob/05203eb77bd244c29762701d194539837576c3da/notebooks/experiment_results.csv) и [JSON](https://github.com/hoshizora54/nlp-project-ods/blob/05203eb77bd244c29762701d194539837576c3da/notebooks/final_results.json) совпадают между собой, но расходятся с README. По выгрузкам Recall@10 вырос с 95% у BM25 до 97% у полной системы, MRR@10 снизился с 91,58% до 90,20%. Добавление HyDE к обычному гибриду сохранило 97% Recall@10 и снизило MRR@10 с 89,69% до 83,58%. Для нашей проверки это аргумент измерять влияние каждого действия агента отдельно. Срез из 100 вопросов на нашей validation не воспроизводился из-за различия и вопросов, и корпуса.

## 5. Приоритеты следующего эксперимента

1. **Зафиксировать закрытую проверку.** До нового прогона опубликовать правило отбора, бюджет пар и основную метрику. Нынешние 64 вопроса служат диагностикой на известных текстах. Для независимого контроля переноса нужны новые абзацы и разметка, недоступная при выборе системы.
2. **Проверить протокол внешних систем.** При локальном запуске [Harrier](../results/harrier.json) на полных ID nDCG@10 составил 0,64253, при сворачивании копий до уникальных текстов — 0,87213. [Сравнение шести правил](../results/ties.json) показывает эффект протокола. Определить способ разрешения ничьих в статье по одному агрегату нельзя. На [rus-XQuAD](xquad_external.md) все 240 текстов различны. Там же получены прямые результаты Harrier и Yuanbao.
3. **Для ответов контролировать обучение.** Сравнить экстрактивные модели, дообученные на едином отфильтрованном train, с одинаковыми правилами выбора границ и обработки пунктуации. Сохранить все предсказания по ID, чтобы сторонняя проверка могла оценить разницу попарно.

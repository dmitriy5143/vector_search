# Как воспроизвести результаты

[Отчёт ODS](../output/pdf/SberQuAD_RAG.pdf) · [GDN-2 и длинные цепочки](chain_reproduce.md) · [Время E5 и Qwen на Mac](final_pipeline.md) · [GPU и Triton](final_gpu.md) · [Ноутбук Colab с результатами](../output/ODS_RAG_GPU.ipynb)

## Установка в чистой копии

Распакуйте архив или клонируйте репозиторий. Все команды выполняйте из его корня в Python 3.11. Для проверки сохранённых результатов достаточно CPU и пакетов из `requirements-research.txt`. Для [демо SberQuAD](demo.md) нужны те же пакеты и локальные данные. [Сервис для своих документов](service.md) имеет отдельный набор зависимостей.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# Только для Linux x86_64 без CUDA, чтобы избежать установки библиотек NVIDIA
if [ "$(uname -sm)" = "Linux x86_64" ]; then
  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
fi
python -m pip install -r requirements-research.txt
python -m pip check
```

Для обучения на CUDA пропустите установку CPU-сборки.

В исходных экспериментах на Mac использовались Apple M5 Pro, 48 ГиБ, macOS 27 и Python 3.11.16. У E5 и BGE применяем FP16 на GPU и FP32 на CPU. Для Harrier и Yuanbao используем BF16 на GPU. RuBERT работает в FP32. Близкие оценки зависят от точности, разбиения на пакеты и версии ядра. Для каждой конфигурации используйте отдельную копию проекта с собственным каталогом `.cache`.

## Быстрая проверка без скачивания моделей

Первая команда требует только стандартной библиотеки Python 3.11. Для второй нужны установленные пакеты. Обе работают без исходных текстов, предварительного кэша, Qwen, Docker и CUDA. Измерить задержку на своей машине можно по инструкциям для [Mac](final_pipeline.md) и [GPU](final_gpu.md).

```bash
python -m scripts.verify_release
python -m pytest -q -rs
```

Первая команда проверяет контрольные суммы, локальные ссылки, результаты в ноутбуке и согласованность основных чисел по rus-XQuAD и ProofWriter. Ключ `-rs` показывает, каким тестам нужны дополнительные данные, CUDA, исходный код сторонних библиотек или пакеты сервиса.

## Пересчёт по сохранённым прогнозам

В [CI для Ubuntu и macOS](../.github/workflows/reproduce.yml) устанавливаются оба набора зависимостей одной командой `python -m pip install -r requirements-research.txt -r requirements.txt`. Сервис проверяется на встроенном Qdrant. Чтобы повторить все проверки экспериментов из CI локально, в исследовательском окружении запустите

```bash
python -m scripts.verify_release --full
```

Флаг `--list` выводит команды по отдельности. Для выборочной проверки результатов GDN-2, сквозного замера на T4 и парного эксперимента на Mac достаточно следующих команд.

```bash
python -m scripts.chain_scores --verify
python -m scripts.chain_holdout --verify
python -m scripts.final_graph_verify results/final_gpu/final_graph.json
python -m scripts.gpu_joint_verify results/final_gpu/gpu_joint_128.json
python -m scripts.final_pipeline_audit --verify
python -m scripts.final_pipeline_control --verify
```

[Проверка поиска EffDL и времени работы на CPU и Metal](effdl_native.md) включает повторный запуск с Qwen. Для [Triton и FLA](gdn_kernel.md) описано отдельное окружение с CUDA.

## Проверки с исходными данными

Команда `python -m src.experiment.verify` пересчитывает метрики ранжирования по первым десяти ID, агрегирует оценки ответов и проверяет согласованность выборок. Для проверки границ цитат нужны тексты SberQuAD и RusBEIR. Последняя команда дополнительно сверяет метрики поиска через trec_eval.

```bash
python -c 'from src.experiment.data import download; download(("sberquad",))'
python -m src.experiment.rusbeir
python -m src.experiment.verify --with-text
python -m pip install pytrec-eval-terrier==0.5.11
python scripts/trec_check.py
```

Расширенный аудит `python -m scripts.verify_release --with-data` требует `pytrec-eval-terrier==0.5.11`, других исходных наборов и локальных признаков, включая [XQuAD](xquad_challenge.md), [MultiQ и MuSiQue](associative_reproduce.md), [длинные цепочки](chain_reproduce.md) и [входы GPU](final_gpu.md). Он может обращаться к сети. Проверьте перечень команд через `python -m scripts.verify_release --with-data --list` перед подготовкой кэшей.

Внешние таблицы зафиксированы в [tables.json](../results/tables.json). Команда `python scripts/check_tables.py` заново находит максимумы для SberQuad-retrieval в тех же двух ревизиях. Она обращается к Hugging Face и не отправляет результаты.

## Сборка отчёта

Уже собранный [PDF](../output/pdf/SberQuAD_RAG.pdf) входит в архив. Для сборки из сохранённых результатов на macOS нужны стандартные Times New Roman и Arial. На Linux нужны Liberation Serif и Liberation Sans в `/usr/share/fonts/truetype/liberation2` или `/usr/share/fonts/truetype/liberation`. Если шрифты находятся в другом месте, задайте `REPORT_FONTS` с путём к каталогу, содержащему файлы `LiberationSerif-Regular.ttf`, `LiberationSans-Regular.ttf` и их варианты Bold, Italic, BoldItalic. Разные шрифты могут изменить переносы строк.

```bash
mkdir -p .tmp
python report/build.py --output .tmp/ODS.pdf
```

Параметр `--output` сохраняет отдельный файл. При запуске без него [скрипт](../report/build.py) заменит PDF в `output/pdf`. После новых экспериментов проверьте текст выводов и числа в пояснениях. Они относятся к опубликованным результатам.

### Проверка перед выпуском

[Список SHA-256](../report/SHA256SUMS) охватывает отслеживаемые Git файлы в `data`, `results` и `output` и оба генератора отчёта. В рабочей копии Git команды ниже покажут новые, удалённые и изменённые материалы. Сначала добавьте новые файлы в индекс. Команды читают содержимое рабочей копии. Вывод не заменяет проверку изменившихся результатов.

```bash
mkdir -p .tmp
python -m scripts.verify_release --print-checksums > .tmp/actual.sha256
diff -u report/SHA256SUMS .tmp/actual.sha256
```

При выпуске новой версии после проверки изменений обновите список и запустите аудит заново. Тест сборки сверяет текст первых восьми страниц с [редакторской проверкой](writing_review.md), проверяет нумерацию и число источников.

## Повторное обучение и поиск на SberQuAD и RusBEIR

Запускайте в отдельной копии. Скрипты замещают одноимённые файлы в results. При смене модели или аппаратной платформы сохраняйте разные каталоги результатов.

```bash
sh scripts/reproduce.sh
```

При обычном запуске обновляются только результаты поиска. Проверка `python -m src.experiment.verify --retrieval-only` отделяет их от сохранённых ответов. На другой платформе даже один изменившийся первый документ делает сравнение со старыми цитатами некорректным. Полную проверку сохранённых файлов запускайте на неизменённой копии.

Первый запуск загрузит SberQuAD, RusBEIR, multilingual-e5-small, две модели MiniLM и BGE-reranker-v2-m3 в .cache. Исследовательский контур работает без Docker и Qdrant. Диск под зависимости и кэши планируйте отдельно от GGUF.

Для повторения первоначальной сквозной оценки подключите Qwen3.8 и задайте `QWEN_MODEL=qwen3.8-27b RUN_QA=1 sh scripts/reproduce.sh`. Переменная QWEN_MODEL должна совпадать с псевдонимом сервера и с выбором в results/selection.json. Скрипт использует уже зафиксированное решение о читателе. Он повторяет основной прогон, включая 64 новых вопроса. Флаг --current-only исключает дополнительный архив Qwen3.6 из повторной проверки после переобучения. Для работы пользовательского сервиса дополнительно установите `python -m pip install -r requirements.txt`.

| Команда после python -m | Что сохраняется |
|---|---|
| src.experiment.retrieval | Списки кандидатов и два канала в .cache/train.npz и validation.npz |
| src.reranker.linear_train | Три ансамбля safetensors, потери, абляции, скорость и интервалы |
| src.experiment.legacy | Оба старых канала, гибрид, все 100 720 пар, аудит усечения |
| src.experiment.evaluate audit retrieval | Статистика данных, метрики, разрезы и ранги на 5 036 вопросах |
| src.experiment.benchmark --linear --cascade | Первая ступень RusBEIR, шесть пар на сложный запрос |
| src.experiment.compare | Совместный и раздельный вклад BGE и обученного реранкера |
| src.experiment.expand | Расширение поиска до 20 или 50 кандидатов по максимуму логитов |
| src.experiment.local_cascade | Перенос правил BGE на локальные 3 971 абзац после RusBEIR |
| src.experiment.local_cascade --qa | Дополнительное чтение с этим каскадом на тех же 512 вопросах |
| src.experiment.select_reader | Одна модель на 128 отложенных вопросах train |
| src.experiment.qa_cache legacy stem linear | Чтение эталонного и трёх найденных абзацев для 512 вопросов |
| src.experiment.evaluate qa | Метрики, попарные интервалы и смещения цитат SberQuAD |
| src.experiment.rus_qa | Ответы с источниками двух адаптивных систем на расширенном корпусе |

Для двух TREC-файлов выполните `python scripts/export_trec.py`. Балл в выгрузке монотонно убывает с присвоенным рангом. Порядок при равенстве оценок копий уже разрешён. Внутренние признаки и логиты отдельных этапов сохраняются в cascade_inputs.npz, blend_linear_logits.npy и expansion.npz. В колонках с суффиксом _text лежат представители уникальных текстов, без суффикса — исходные ID. Не сравнивайте эти две оценки напрямую. Набор отрицательных документов RusBEIR включает абзацы train, но обучающие вопросы и положительные абзацы реранкера отделены от validation.

### Контроль на исходном корпусе

Дополнительно перенесли адаптивный метод из RusBEIR на малый корпус после наблюдения результатов на 64 новых вопросах. Сохранили исходные пороги и алгоритм. При полном совпадении вопроса и текста кандидата повторно использовали логит BGE из эксперимента на RusBEIR. BM25, первые кандидаты, признаки и решения о глубине вычислены заново. Поле pairs отражает все логически проверенные пары независимо от кэша. В local_cascade.npz лежат первые 50 ID первичного поиска, оценки смеси, выходы компактного ранжирования, глубины и логиты BGE. Для непроверенных пар используется NaN. Проверка verify заново восстанавливает глубины и упорядочивает документы по этим массивам.

## Диагностическая проверка

[64 новых вопроса](../data/README.md) отделены от основных метрик. Для отдельного запуска используйте `python -m src.experiment.data` и `QWEN_MODEL=qwen3.8-27b python -m src.experiment.probe` с выбранной Qwen. В этом эксперименте сравниваются также адаптивный BGE и агент. Проверка разметки, ID и границ выполняется вместе с остальными проверками.

## Как выбирали Qwen

LLM используется для чтения. Во всех трёх запусках берём одни и те же 128 вопросов train после исключения совпадений с validation и текстами 15 000 обучающих вопросов. Вопросы калибровки относятся к 127 абзацам. У 126 вопросов абзац также был положительным примером для реранкера. На калибровке Qwen видит заданный абзац напрямую и её веса не меняются. На этом этапе ранжирование не участвует в выборе читателя. Сравниваем средний F1, при равенстве используем EM и число отказов. У версий разные схемы квантования, вывод относится к конкретным файлам. Модель не видит эталонный ответ. Запрос и параметры генерации заданы в [reader.py](../src/experiment/reader.py).

Файлы не входят в репозиторий. Чтобы проверить один вариант, задайте QWEN_MODEL одним из имён в таблице. С помощью --download можно восстановить пропущенный GGUF из закреплённой ревизии. Если файл уже есть, команда только проверит SHA-256. В аргументе --directory укажите его папку. Без него используется .cache/llm.

| QWEN_MODEL | Файл | Объём, ГБ |
|---|---|---:|
| qwen3-8b | Qwen3-8B-Q8_0.gguf | 8,71 |
| qwen3.6-27b | Qwen3.6-27B-Q4_K_M.gguf | 19,10 |
| qwen3.8-27b | Qwen3.8-27B-UD-IQ3_S.gguf | 12,04 |

```bash
# В первом терминале. Проверьте свободное место перед скачиванием.
python -m src.experiment.data
export QWEN_MODEL=qwen3.8-27b
export QWEN_GGUF="$(python scripts/qwen_weights.py "$QWEN_MODEL" --download)"
sh scripts/serve_qwen.sh
```

В другом терминале того же окружения запустите `QWEN_MODEL=qwen3.8-27b python -m src.experiment.select_reader`. При замене файла меняйте псевдоним в обоих терминалах. Остановите предыдущий процесс через Ctrl+C. Загрузка всех весов одновременно не нужна. Для каждой модели в results создаётся отдельный файл reader_qwen*.json. Для независимого повторения сравнения сначала перенесите поставленные reader_qwen*.json из каталога results в резервную папку, затем запустите select_reader по очереди для каждой из трёх моделей. После проверки трёх вариантов команда `python -m src.experiment.choice` пересчитает выбор и интервалы по 128 вопросам. В сквозной оценке роль основного читателя выполняет выбранная модель. Повторные запросы с идентичной моделью, вопросом и контекстом кэшируются. Для воспроизведения с нуля используйте чистую копию репозитория.

Кроме основного прогона сохранены результаты Qwen3.6 на тех же первых документах и вопросах в results/qwen36. Команда `python -m src.experiment.reader_delta` сравнивает их с results/qa_spans.jsonl. Она проверяет тождество документов для каждой пары, затем вычисляет парный интервал по 493 уникальным эталонным абзацам. Для нового сравнения на своей платформе сначала запустите qa_cache, evaluate qa и rus_qa для Qwen3.6, скопируйте четыре файла qa.json, qa_spans.jsonl, rusbeir_qa.json, rusbeir_spans.jsonl в results/qwen36 и повторите три команды для выбранной модели. Между прогонами не меняйте поиск.

### Выбор модели для демо

Файл [selection.json](../results/selection.json) фиксирует выбор для основного эксперимента на основании 128 вопросов. [deployment.json](../results/deployment.json) отдельно фиксирует решение для использования на этом компьютере после проверки двух 27B на 512 вопросах. Сравнение на validation участвовало в последнем решении, поэтому это не независимая оценка выбранной конфигурации. Воспроизвести его можно после выполнения local_cascade и подготовки обоих прогонов. Для каждого вызова должен работать сервер с соответствующим псевдонимом.

```bash
QWEN_MODEL=qwen3.8-27b python -m src.experiment.local_cascade --qa
# После смены сервера
QWEN_MODEL=qwen3.6-27b python -m src.experiment.local_cascade --archive36
python -m src.experiment.reader_delta
python -m src.experiment.deploy
# После подготовки RuBERT из раздела дополнительных экспериментов
python -m src.experiment.strong_qa --compare > results/strong_comparison.json
python -m src.experiment.verify --with-text
```

Команда deploy сравнивает F1 финальных ответов при одном и том же адаптивном поиске. При равенстве применяются EM и число отказов. Парные интервалы считаются по одинаковым источникам, как и для линейной модели. По умолчанию локальный сервис и демо используют Qwen3.6-27B Q4_K_M.

Для сервера использована сборка llama.cpp b10809 с Metal, --reasoning off, контекст 32 768 и четыре слота. Путь к исполняемому файлу задаётся переменной LLAMA_SERVER. При настройке QWEN_PORT согласуйте QWEN_BASE_URL. Клиент принимает только адреса loopback. Замеры секунд у Qwen включают очередь и параллельную нагрузку. Они не использовались для рейтинга качества.

## Автономный просмотр ошибок

При загруженном SberQuAD команда `python -m scripts.export_review --output "../Разбор ответов.html"` создаёт страницу из сохранённых результатов. Она открывается без запущенных серверов и сети. Файл содержит фрагменты исходного корпуса, поэтому держите его вне публикуемого архива. В архив входит только генератор.

## Дополнительные эксперименты

В отдельной копии после базового поиска `sh scripts/reproduce.sh` выполните команды ниже. Они меняют файлы с результатами. Для сверки опубликованных значений достаточно `python -m scripts.verify_release --full`. Большую часть диска при полном повторении занимают промежуточные векторы EffDL и кэши обученных моделей. Данные и веса загружаются по закреплённым ссылкам с проверкой SHA-256.

```bash
sh scripts/effdl.sh
python -m src.experiment.frontier_rank
python -m src.experiment.harrier
python -m src.experiment.ties
python -m src.experiment.comparison
python -m src.experiment.strong_qa --device mps
python -m src.experiment.ods --check
python -m src.experiment.comparison --verify --with-text
```

[Перенос EffDL](effdl_port.md) описывает подготовку признаков, обучение, замеры, синтетические задачи и проверку. Для RuBERT можно заменить mps на cpu или cuda. `python -m src.experiment.strong_qa --compare` восстанавливает парные разности с Qwen по сохранённым координатам цитат. Запускайте последний шаг после обоих прогонов Qwen на тех же документах. В strong_qa.json хранится хеш всего local_cascade.npz. При изменении этого архива нужно пересчитать результаты RuBERT.

### Перенос без обучения на русскую часть XQuAD

```bash
python -m src.experiment.xquad
python -m src.experiment.xquad_controls
python -m src.experiment.xquad_budget
python -m src.effdl.transfer
python -m src.experiment.xquad --verify --with-text
python -m src.effdl.transfer --verify --with-text
python -m scripts.xquad_trec --trec-eval --tables
```

Достаточно готовых моделей SberQuAD из results и загруженных E5 и SberQuAD. Первая команда загружает русскую часть [XQuAD](https://github.com/google-deepmind/xquad/tree/7d30520c717524000f0d9d2f9c10a069acd9d285) и использует тот же каскад. Документы отсортированы по тексту. Модели и пороги не зависят от ответов XQuAD. Вторая команда заново запускает Harrier и Yuanbao. Третья досчитывает логиты BGE до общей глубины 20. Четвёртая запускает все варианты чтения EffDL на заданном абзаце. Для финальной сверки с pytrec_eval установите pytrec-eval-terrier как в начале инструкции. Подробности в [проверке внешних оценок](xquad_external.md) и [эксперименте с извлечением](transfer_span.md).

Для всех сравнений с фиксированной глубиной используется первая ступень Blend. В `plain` учитываются только логиты BGE. В `fusion` при глубине 5 и 6 добавляется логит реранкера списка из первой десятки, при глубине 20 добавляются четыре балла Blend на единицу оценки смеси. Варианты с заданной глубиной рассчитаны дополнительно после первого переноса. Они позволяют оценить, стоит ли тратить бюджет на все запросы. Подбор лучшего порога на XQuAD не проводился.


### Дополнительная проверка rus-XQuAD с локальной Qwen

[Порядок запуска и артефакты](xquad_challenge.md) для повторного ранжирования, контроля mini-FRIDA и сравнения с публичными таблицами. Для сверки всех 35 выдач TREC с зафиксированной таблицей выполните `python scripts/audit_xquad.py --verify`. Скрипт загружает официальные данные по сети. Чтобы использовать локальные файлы `queries.jsonl`, `corpus.jsonl`, `dev.tsv`, добавьте `--directory /путь/к/данным`. Полностью локальную проверку из сохранённых оценок выполняет `python -m src.experiment.xquad_challenge --verify`. Для просмотра примеров с исходными текстами выполните `python -m scripts.export_xquad --output "../Разбор XQuAD.html"`.

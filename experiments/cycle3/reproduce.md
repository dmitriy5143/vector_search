# Как проверить расширенный поиск

Команды выполняются из корня проекта в Python 3.11. Зафиксированная версия [базового каскада](../cycle2/transfer/README.md) нужна и для парных сравнений, и для объединения списков в варианте A. На этапе поиска из файла test.tsv берём только множество идентификаторов запросов.

## По сохранённым прогнозам

```bash
python -m pip install -r requirements-research.txt
python -m experiments.cycle3.cases.audit
python -m experiments.cycle3.evaluate
python -m experiments.cycle3.diagnostics
python -m pytest -q experiments/cycle3
python -m experiments.cycle3.cases.dashboard
```

Первая проверка восстанавливает 64 случая по исходным прогнозам. Вторая пересобирает выдачи по оценкам моделей, проверяет TREC-файлы, [339 пар](outcomes.tsv), групповые интервалы и [сводку](summary.json). Полученная [панель](cases/index.html) открывается в браузере локально. Для этих операций достаточно CPU. Отдельно можно сверить метрики на каждом запросе с реализацией trec_eval.

```bash
python -m pip install pytrec-eval-terrier==0.5.11
python -m experiments.cycle3.evaluate --official
python -m experiments.cycle3.diagnostics --official
```

## Пересчёт моделей

Выполняйте в отдельной копии. Команды заменяют файлы прогнозов этого цикла. Для первичного списка BM25 и E5, общих логитов BGE и исходных десяток Qwen используем архив предыдущего опыта. [Инструкция для исходного каскада](../cycle2/transfer/README.md) позволяет получить их заново. Полный повтор на другом устройстве может дать иные логиты и порядок почти равных статей. По умолчанию функции выбора устройства на Apple Silicon используют MPS.

```bash
python -c 'from src.experiment.data import download; download(("e5", "bge"))'
python -m experiments.cycle3.search retrieve
python -m experiments.cycle3.search rerank
python -m experiments.cycle3.lengths
```

Первый шаг сверяет десятки E5 и BM25 с архивом. Если не совпали, проверьте версии моделей, платформу и источник архива. Результат второго шага содержит первые 100 статей каждого поиска, общий список и оценки BGE. Внутренние индексы начинаются с нуля, -1 обозначает дополнение коротких строк. Поле snippets хранит номера пар предложений внутри статьи. Порядок документов и запросов задан в [infer.py](../cycle2/transfer/infer.py).

Для локальной Qwen укажите в QWEN_DIR каталог с готовой моделью. В первом терминале проверьте GGUF и запустите llama.cpp b10809. В эксперименте использовали сборку 5266f24da.

```bash
python -m scripts.qwen_weights qwen3.6-27b --directory "$QWEN_DIR"
llama-server -m "$QWEN_DIR/Qwen3.6-27B-Q4_K_M.gguf" --alias qwen3.6-27b \
  --host 127.0.0.1 --port 18099 --ctx-size 49152 --parallel 3 --gpu-layers 99 \
  --flash-attn on --cache-ram 512 --jinja --reasoning off --offline --no-webui \
  --no-slots --cors-origins localhost
```

Во втором терминале задайте тот же QWEN_DIR. Ключ запроса учитывает хеш GGUF и тело запроса. Для измерения времени начните с пустым каталогом `.cache/cycle3/listwise`. В архив попадают только оценки букв, маски их наличия, счётчики токенов, признаки валидного первого токена и хеши.

```bash
export QWEN_GGUF="$QWEN_DIR/Qwen3.6-27B-Q4_K_M.gguf"
export QWEN_BASE_URL="http://127.0.0.1:18099/v1"
python -m experiments.cycle3.listwise --workers 3
```

После окончания остановите локальный сервер. [Giga](https://huggingface.co/ai-sage/Giga-Embeddings-instruct-3B-0826/tree/b71168088212f0a13688514e4fc288a86106c4e4) требует ещё 6,30 ГБ на диске для весов. Загрузчик сверяет SHA-256. Мы используем локальный Qwen3Model из transformers с двунаправленным вниманием. Веса загружаются из safetensors без выполнения стороннего кода. Документы включают заголовок и аннотацию через пробел без усечения. Запросы используют [инструкцию для SciFact](https://aclanthology.org/2025.repl4nlp-1.13.pdf#page=15) в шаблоне Instruct/Query. Усредняем состояния по токенам с учётом маски и нормируем по L2. В архиве сохранены позиции и косинусные сходства 100 ближайших статей, сами векторы остаются в локальном кэше. Запуск на CUDA или CPU возможен с параметром `--device`.

```bash
python -m experiments.cycle3.weights .cache/cycle3/giga
python -m experiments.cycle3.giga .cache/cycle3/giga
shasum -a 256 experiments/cycle3/{giga,candidates,qwen}.npz
python -m experiments.cycle3.evaluate --write --official --verify-text
python -m experiments.cycle3.diagnostics --write --official
python -m experiments.cycle3.cases.dashboard
```

Флаг `--verify-text` заново собирает все запросы Qwen из корпуса и сверяет хеши. Флаг `--write` обновляет результаты, поэтому для независимой проверки опубликованных чисел его нужно опустить. Время и условия опубликованного запуска относятся только к исходному оборудованию.

## Анализ пересечений и PDF

Для среза по общим статьям сохранён только [список идентификаторов](shared.txt). Первая команда проверяет его по зафиксированной версии train.tsv и требует сети. Отдельно можно собрать приложение с двумя страницами. Требуются шрифты из [инструкции основного отчёта](../../docs/reproduce.md).

```bash
python -m experiments.cycle3.overlap
python -m experiments.cycle3.brief
```

[Выдача без Giga](after.trec.gz) и [дополнительная перестановка](anchor.trec.gz) приведены в формате TREC с исходными идентификаторами. Ранги в outcomes.tsv начинаются с 1. Пустая ячейка означает отсутствие в сохранённой выдаче. В поле union единица означает присутствие в пуле. Столбцы bm25, e5, windows и terms показывают позиции до 100, mix50 до 50, before и after весь пул, giga_local до 100. Остальные ранги ограничены десяткой.

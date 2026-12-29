# Повторение экспериментов с памятью

[Результаты и выводы](associative.md) · [Интерактивная панель](../output/associative_dashboard.html) · [Исходный протокол](associative_protocol.md) · [Дополнительные серии](associative_followup.md)

## Сверка готовых результатов

Все команды выполняются из корня проекта в [исследовательском окружении](reproduce.md). Для проверки прогнозов, сводных таблиц и разбора ошибок не нужны GPU, исходные тексты или доступ к сети.

```bash
python -m scripts.assoc_scores --verify
python -m scripts.assoc_followup --verify
for series in primary online semantic no_links
do
  python -m scripts.assoc_alternatives --verify --variant "$series"
done
python -m scripts.assoc_dashboard
python -m pytest -q -rs tests/test_assoc*.py
```

Архивы содержат числовые идентификаторы, маски допустимых и релевантных документов, разбиения, последовательности выбранных позиций, конфигурации, веса и параметры нормировки. Для каждой архитектуры первые три строки по оси запусков соответствуют инициализациям 42, 43 и 44. Последняя содержит прогноз совместного выбора. Значения позиций и номеров строк начинаются с нуля.

| Серия | История и признаки | Метрики | Аудит всех 1056 вопросов |
|---|---|---|---|
| primary | Учебные траектории | [JSON](../results/associative/scores.json) | [CSV](../results/associative/multiq_audit.csv) |
| online | Собственные решения | [JSON](../results/associative/online/scores.json) | [CSV](../results/associative/online/multiq_audit.csv) |
| semantic | Собственные решения и расширенные признаки, только MultiQ | [JSON](../results/associative/semantic/scores.json) | [CSV](../results/associative/semantic/multiq_audit.csv) |
| no_links | Повторное обучение без связей с ранее выбранными текстами | [JSON](../results/associative/no_links/scores.json) | [CSV](../results/associative/no_links/multiq_audit.csv) |

В CSV поле `initial_status` принимает значения `correct` для 714 успешных ответов исходного поиска, `fixable` для 251 ошибки отбора и `missing` для 91 неполного пула. Поля `*_selected` содержат ID текстов общего индекса. В каждой серии в файле `alternatives.json` отдельно приведено число возможных альтернативных цитат. Для проверки их наличия по текстам доступен режим `--with-texts` вместо `--verify`.

## Подготовка признаков и повторный вывод

Внешние данные и кэш эмбеддингов в Git не входят. Для MuSiQue-Ans v1.0 нужен [архив авторов](https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view?usp=sharing) в `.cache/bridge/data.zip`. Контрольные суммы исходных частей сверяются автоматически. Для MultiQ используется фиксированная [версия MERA](https://huggingface.co/datasets/MERA-evaluation/MERA/blob/15c0e5b8e27551b50aa27f5497074810c8740661/data/multiq/train.jsonl). Модель E5 и файл MultiQ при отсутствии скачиваются из кода подготовки данных. Устройство исходного запуска — Apple M5 Pro с MPS. На других устройствах возможны различия округления и порядка при близких оценках.

```bash
python -m scripts.assoc_multiq --device mps
python -m scripts.assoc_semantic --device mps
python -m scripts.assoc_musique --build --device mps
for series in primary online semantic no_links
do
  python -m scripts.assoc_fit --variant "$series" --device mps --replay
done
python -m scripts.assoc_scores --verify --with-cache
```

Повторный вывод сравнивает все решения из сохранённых весов с архивом, в том числе контрольные режимы. Для обучения с нуля уберите `--replay`, затем пересчитайте `scripts.assoc_scores` и `scripts.assoc_followup` без флага проверки. Для обновления аудита цитат используется `scripts.assoc_alternatives --build --variant` с именем каждой серии. Эти действия перезаписывают соответствующие результаты. Сведения о признаках приведены отдельно для [MultiQ](assoc_multiq.md), [семантических связей](assoc_semantic.md) и [MuSiQue](assoc_musique.md).

## Выбор без разметки

[DocumentSelector](../scripts/assoc_select.py) принимает числовые признаки `x[B,N,D]`, связи `edges[B,N,N,E]` от документа i к j и булеву маску `valid[B,N]`. Имена признаков и их порядок указаны в файлах `*.training.json`. Выход — пять разных позиций на каждый вопрос. При передаче файла через CLI проверяются имена признаков. Воспроизведение оценки MultiQ требует выбрать блок, в который попал вопрос. Сверка всех блоков выполняется командой с `--replay`. Пример для отложенной строки MuSiQue

```bash
python -m scripts.assoc_select .cache/assoc_musique_dev.npz --task musique --arch gdn2 --variant online --row 0
```

## Измерение времени

[Автономный ноутбук](../output/associative_gpu.ipynb) содержит необходимые числовые данные и модули. В Jupyter или Colab выполните все ячейки. На устройстве с CUDA требуются PyTorch, NumPy и Triton. При отсутствии CUDA ячейка измерения ядра пропускается. Итоговый JSON сохраняется в рабочей папке ноутбука. Архивов данных для этого запуска не требуется. Генератор `python -m scripts.assoc_notebook` пересобирает ноутбук после подготовки локальных признаков и весов online.

Проверки на CUDA и методика измерения одного шага описаны в [протоколе Triton](assoc_triton.md). Выводы об ускорении GPU допустимы только после фактического запуска в соответствующей среде.

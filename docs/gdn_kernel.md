# Подготовка Q, K и β в Gated DeltaNet

**Для подключения к GDN выбран `fused_strided`.** Он читает Q и K непосредственно из общего буфера после свёртки. В исходных измерениях на RTX 4090 это дало ускорение **1,017–1,074× для прямого прохода слоя** в CUDA Graph по 13 конфигурациям. Самая короткая последовательность там содержала 1 024 токена. Эти измерения не устанавливают ускорения поиска, коротких контекстов QA, генерации Qwen или работы на Apple Silicon.

## Происхождение

Перенесён эксперимент из авторского репозитория [dmitriy5143/EffDL_AttentionBenchmark](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/83e4564654dab90d5edc5f6f6a20c35c74144451/experiments/gdn_prep), ветка `work/gdn-strided-prep`, коммит [83e4564 от 3 декабря 2026](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/commit/83e4564654dab90d5edc5f6f6a20c35c74144451). В [основной ветке](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/a4d30c0de965e82f933afe4046013d19b8398b64/experiments/gdn_prep/kernel.py) был только первый вариант, требующий непрерывные входы. Вторая версия содержит оба варианта и парные измерения на одних входах.

- [Локальный kernel.py](../experiments/gdn_prep/kernel.py) побайтно совпадает с [исходным файлом](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/experiments/gdn_prep/kernel.py). [Манифест](../results/gdn_prep/upstream.json) фиксирует SHA-256 ядра, сетки форм, времён до сжатия и двух файлов с качеством. Внешние библиотеки устанавливаются как зависимости.
- [Обвязка слоя](../experiments/gdn_prep/adapter.py) выделена из исходных `adapter.py` и [layerbench/fla_layers.py](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/layerbench/fla_layers.py). В отдельном процессе бенчмарка она меняет только подготовку на пути `chunk_gated_delta_rule`. [Читатель](../src/effdl/kernel_bridge.py) вызывает ядро напрямую.
- [CPU-эталон](../experiments/gdn_prep/reference.py), [сверка CUDA](../experiments/gdn_prep/verify_cuda.py), [измерение](../experiments/gdn_prep/paired_speed.py) и [анализ](../experiments/gdn_prep/analyze_paired.py) адаптированы для запуска без полного EffDL. Добавлены отдельная функция подготовки, проверка SHA-256 в тестах, проверка квантилей, чтение gzip и сводка диапазонов.
- [Архив автора](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/83e4564654dab90d5edc5f6f6a20c35c74144451/results/gdn_prep/rtx4090/v2) содержит четыре полных прогона и один остановленный. Здесь сохранены все полные прогоны. Файл `paired_eager_run2_hung.jsonl` обрывается при обучении и исключён. Инцидент и повтор описаны в [исходном отчёте](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/results/gdn_prep/rtx4090/v2/REPORT.md#L162-L165).

## Что вычисляет ядро

После свёртки входы Q и K имеют форму `[B, T, H, D]`. На одну строку приходится один логит β формы `[B, T, H]`. Вызов выполняется до перестановки осей голов и времени. Следующий фрагмент рассчитан на CUDA с установленным Triton.

```python
from experiments.gdn_prep.kernel import fused_qk_beta_strided
from experiments.gdn_prep.reference import prepare_qk_beta

qn, kn, beta = fused_qk_beta_strided(q, k, beta_raw, beta_scale=1.0)
reference = prepare_qk_beta(q, k, beta_raw, beta_scale=1.0)
```

Один запуск вычисляет для каждой строки Q и K `x / sqrt(sum(x²) + 1e-6)` и для логита `beta_scale × sigmoid(beta_raw)`. Входы находятся на одной CUDA-карте. Типы Q и K совпадают, допустимы FP16, BF16 и FP32. Суммы, обратные нормы и активированная β вычисляются в FP32. Q и K возвращаются в исходном типе. Масштаб равен 2 при разрешённых отрицательных собственных значениях. Обратный проход использует [fla-core 0.6.0](https://pypi.org/project/fla-core/0.6.0/) для двух L2-нормализаций и сигмоиды.

`fused_prep` вызывает `fused_qk_beta` после приведения срезов к непрерывному виду через `.contiguous()`. В `fused_strided` головы одного токена должны лежать подряд, а шаг между соседними токенами должен быть постоянным. Тогда два среза общего буфера QKV читаются без копирования. Для других раскладок ядро сначала получает непрерывные копии. Выходы непрерывны. Настройки запуска выбраны по [профилированию автора на RTX 4090](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/experiments/gdn_prep/tune_prep_ncu.py). На другом GPU оптимальные параметры могут отличаться.

В исходном переносимом читателе `F.normalize` делит на `max(norm(x), eps)`. У FLA добавка находится под корнем. Для малых векторов это существенно. Для проверки численной точности Triton нужно сравнивать его с `prepare_qk_beta` или штатной FLA. Влияние самой замены формулы на обученный читатель оценивается отдельно.

## Что показывают исходные замеры

RTX 4090, WSL2, драйвер 610.88, PyTorch 2.14.1+cu130, Triton 3.8.0, FLA 0.6.0, BF16. [Сетка](../experiments/gdn_prep/paired.yaml) охватывает B от 1 до 8, T от 1 024 до 32 768 и головы 4×32, 16×64, 16×128. Все три реализации получают одинаковые входы и веса. На один режим и форму приходится 30 прогревочных и 200 измеряемых циклов в каждом из двух запусков. Порядок трёх реализаций чередуется.

Сначала для каждого цикла делим время штатной FLA на время варианта. Затем берём медиану отношений внутри прогона, после чего медиану двух прогонов. В таблице минимум и максимум по 13 формам. Значение выше 1 означает ускорение. CUDA Graph сокращает влияние запуска из Python, eager включает ожидание подачи операций с CPU.

| Режим | CUDA Graph, с копиями | CUDA Graph, strided | Eager, strided |
|---|---:|---:|---:|
| Подготовка Q/K/β | 0,745–1,157× | 1,093–2,250× | 1,468–3,082× |
| Прямой проход без кеша | 0,998–1,028× | 1,017–1,074× | 1,037–1,136× |
| Прямой и обратный проходы | 0,998–1,009× | 1,006–1,021× | 1,012–1,047× |
| Prefill с сохранением состояния | 0,998–1,027× | 0,997–1,027× | 0,999–1,084× |

**Поправка к источнику.** В [тексте отчёта](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/results/gdn_prep/rtx4090/v2/REPORT.md#L83-L86) минимум подготовки указан как 1,26×. Полная [таблица измерений](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/results/gdn_prep/rtx4090/v2/summary_graph_fused_strided.md) и пересчёт [первого](../results/gdn_prep/paired_graph_run1.jsonl.gz) и [второго](../results/gdn_prep/paired_graph_run2.jsonl.gz) прогонов дают 1,093× при H=4, D=32, B=1, T=1 024.

При H=16, D=64, B=8, T=8 192 время подготовки в CUDA Graph снизилось с 1,187 до 0,607 мс. Время слоя без кеша снизилось с 11,190 до 10,643 мс, ускорение по парам 1,053×. Прирост пиковых аллокаций при прямом проходе в первом прогоне сократился с 1 812 до 1 548 МиБ. Память всегда измерялась в eager. На B=1, T=4 096 при тех же головах prefill стал чуть медленнее, с 0,784 до 0,786 мс. За ускорение всего RAG эти величины принимать нельзя.

В исторических проверках [MQAR](../results/gdn_prep/quality_mqar_strided.json) и [selective copy](../results/gdn_prep/quality_selective_copy_strided.json) предсказания BF16 совпали с FLA на 32 768 целевых позициях **в каждой задаче**. При T=2 048 максимальные расхождения логитов составили соответственно 0,125 и 0,0625. Для повтора с весами автора нужны [исходный сценарий](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/blob/83e4564654dab90d5edc5f6f6a20c35c74144451/experiments/gdn_prep/quality_noise.py) и [чекпойнты](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/83e4564654dab90d5edc5f6f6a20c35c74144451/results/gdn_prep/rtx4090/synth/weights). Они не входят в этот стенд.

## Независимая проверка на CPU

Из корня проекта в исследовательском окружении. Для анализа времён достаточно NumPy, эталон требует PyTorch. Сеть и загрузка весов не нужны.

```bash
python -m experiments.gdn_prep.reference
python -m pytest -q -rs tests/test_gdn_kernel.py
python -m experiments.gdn_prep.analyze_paired results/gdn_prep/paired_graph_run*.jsonl.gz --ranges
python -m experiments.gdn_prep.analyze_paired results/gdn_prep/paired_graph_run*.jsonl.gz --impl fused_prep --ranges
python -m experiments.gdn_prep.analyze_paired results/gdn_prep/paired_eager_run*.jsonl.gz --ranges
```

Без `--ranges` анализатор выводит p50, медиану парной разницы и её 95%-й bootstrap-интервал по 10 000 перевыборкам в каждом прогоне. Галочка требует положительной нижней границы в обоих прогонах. Эти интервалы описывают разброс повторов на одной машине. Они не оценивают перенос на другую карту или качество ответов.

При локальной проверке 28 декабря 2026 года на CPU, PyTorch 2.16.0, 12 случаев с длинами 63–65 и 127–129 прошли проверку FP64. Максимальное расхождение пошаговой и блочной рекурсии составило 2,55·10⁻¹⁵ на выходах и состоянии, 1,42·10⁻¹⁴ на градиентах. Проверены причинность и перезапись. Пересчёт всех четырёх таблиц по сырым временам совпал с исходными таблицами. На этом Mac CUDA недоступна, поэтому два CUDA-теста пропущены. Исполнение Triton и обучение на NVIDIA здесь не повторялись.

## Повтор на NVIDIA

Для стенда слоя нужен Linux с CUDA, поддержка BF16 и отдельное окружение Python 3.12. [Flash Linear Attention 0.6.0](https://pypi.org/project/flash-linear-attention/0.6.0/) требует `transformers>=5.6.2,<6`. Основное окружение проекта использует 4.57.6. Для прямого вызова ядра достаточно CUDA-сборки PyTorch и совместимого Triton. Для обратного прохода нужен ещё `fla-core`. Адаптер слоя требует полной FLA.

```bash
python3.12 -m venv .tmp/gdn-venv
source .tmp/gdn-venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
python -m pip install -r experiments/gdn_prep/requirements-cuda.txt
python -m pip check
python -m pytest -q -rs tests/test_gdn_kernel.py
python -m experiments.gdn_prep.verify_cuda
python -m experiments.gdn_prep.paired_speed --quick --samples 20 --warmup 3 --out .tmp/gdn/short.jsonl
```

Сверка CUDA проверяет градиенты подготовки и слоя, форму с пропусками между токенами, копирование при несовместимых шагах, состояние prefill и следующий шаг декодирования. Вариант `--quick` запускает отдельную пробу на B=1, T=128, H=4, D=32. В этом режиме замеряется слой FLA. Для измерения обученного читателя используется [мост EffDL](../src/effdl/kernel_bridge.py).

Полный повтор сетки для каждой пары запусков можно выполнить так. Выходные файлы создаются только по новым путям.

```bash
for run in 1 2; do
  python -m experiments.gdn_prep.paired_speed --samples 200 --warmup 30 \
    --out ".tmp/gdn/eager_${run}.jsonl"
  python -m experiments.gdn_prep.paired_speed --samples 200 --warmup 30 --graph \
    --out ".tmp/gdn/graph_${run}.jsonl"
done
python -m experiments.gdn_prep.analyze_paired .tmp/gdn/graph_*.jsonl --impl fused_strided
python -m experiments.gdn_prep.analyze_paired .tmp/gdn/eager_*.jsonl --impl fused_prep
```

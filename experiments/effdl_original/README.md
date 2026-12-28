# Исходный стенд для сравнения механизмов внимания

Здесь сохранены 18 файлов из [EffDL_AttentionBenchmark, ревизия a4d30c0](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/a4d30c0de965e82f933afe4046013d19b8398b64). Скрипты запуска, конфигурации и зависимости совпадают с авторским репозиторием. [Проверка](../../tests/test_effdl_evidence.py) сопоставляет SHA-256 исходных файлов, 32 сочетания слоя и реализации и имена 54 запусков обучения с сохранёнными журналами. [Отдельный стенд ядра Triton](../../docs/gdn_kernel.md) использует более новую ревизию.

## Что можно проверить на Mac

Из корня проекта в окружении Python 3.11 с PyYAML выполните команды ниже. Планы используют временный каталог, выделенный pytest. Обучение и замеры CUDA не запускаются.

```bash
python -m pytest -q tests/test_effdl_evidence.py
python -m scripts.effdl_evidence --check
python -m scripts.effdl_dashboard --output "../Бенчмарк EffDL.html"
```

[Сводные таблицы и ограничения](../../docs/effdl_evidence.md) построены из [архивных журналов](../../results/effdl_evidence/raw.zip). Для измерений на коротких русских текстах используйте [отдельный протокол](../../docs/effdl_native.md).

## Как заново измерить слои и обучить модели

Для исходного прогона использовались RTX 4090, BF16, Python 3.12 и CUDA 13.0. Используйте отдельное окружение, версии перечислены в [requirements.txt](requirements.txt). Установите сборку PyTorch с CUDA и соберите под sm89 перечисленные в комментариях flash-attn, mamba-ssm и causal-conv1d по [инструкции автора](https://github.com/dmitriy5143/EffDL_AttentionBenchmark/tree/a4d30c0de965e82f933afe4046013d19b8398b64#запуск). Зависимости основного RAG-проекта отличаются.

Выполните из корня проекта на машине с NVIDIA. Серия обучения затратна, в архиве для неё зафиксировано 1 027 500 шагов. Для просмотра списка добавьте `--plan` к обеим командам `train_synth.py`.

```bash
cd experiments/effdl_original
shasum -a 256 -c SHA256SUMS
python check_layers.py
python bench_layers.py --config configs/layers/rtx4090.yaml
python train_synth.py --config configs/synth/synth_v2.yaml --regimes params --stage sweep
python train_synth.py --config configs/synth/synth_v2.yaml --regimes params --stage final --only selective_copy
```

Первая стадия даёт 39 запусков MQAR. Для каждой из 13 архитектур сравниваются три скорости обучения. Вторая использует выбор по валидации для 15 моделей на Selective Copy. GQA и MQA берут скорость обучения MHA. Полный план без фильтров содержит ещё три запуска MQAR и шесть опытов с выравниванием состояния. Для них в основной серии v2 нет журналов. В шести дополнительных диагностических опытах по вниманию использовалась другая конфигурация. В выбор GDN они не входят.

Результаты записываются в локальный подкаталог `results/`. Файлы времён и траекторий обучения при повторении могут отличаться от оригинала. Сверка `scripts.effdl_evidence --check` предназначена для неизменённого архива. Для анализа нового прогона используйте отчёты, которые формируют исходные скрипты, или добавьте к ним `--report-only` для пересборки.

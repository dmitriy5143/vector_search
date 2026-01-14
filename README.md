# Hybrid Vector Search (Qdrant + Dense Embeddings + BM25 + LLM Query Expansion)

Это небольшой **микросервис** на FastAPI для:

- **ингеста** (загрузки) текстовых чанков в Qdrant
- **гибридного поиска** по документам: **dense эмбеддинги + sparse (BM25)**
- **опционального расширения запроса** для BM25 с помощью **LLM** (локально или через API)

## Архитектура (как это работает)

- **Хранилище**: Qdrant, коллекция с именованными векторами:
  - `dense`: плотный вектор эмбеддинга текста
  - `sparse`: разреженный вектор (BM25-like), построенный на глобальном словаре
- **Поиск**:
  - dense-вектор строится **по исходному запросу**
  - BM25-часть строится **по расширенному запросу** (если включено LLM-расширение)
  - результаты объединяются на стороне Qdrant через **Fusion/RRF**

## Требования

- Python 3.10+
- Запущенный Qdrant (`http://localhost:6333` по умолчанию)

## Быстрый старт (Windows / PowerShell)

Установить зависимости:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Поднять Qdrant через Docker (рекомендуется):

```powershell
docker run -p 6333:6333 -p 6334:6334 --name qdrant -d qdrant/qdrant:latest
```

Или через docker-compose:

```powershell
docker compose up -d
```

Создать `.env` из примера:

```powershell
copy env.example .env
```

Запустить API:

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Swagger UI: `http://localhost:8000/docs`

## Переменные окружения

Смотри `env.example`. Основные:

- **Qdrant**
  - `QDRANT_URL` (по умолчанию `http://localhost:6333`)
  - `QDRANT_COLLECTION` (по умолчанию `hybrid_docs`)
- **Dense эмбеддинги**
  - `EMBEDDING_PROVIDER=local|api`
  - для `local`: `EMB_MODEL_ID` (например `sentence-transformers/all-MiniLM-L6-v2`)
  - для `api`: `OPENROUTER_API_KEY`, `DENSE_BASE_URL`, `DENSE_MODEL`
  - `DENSE_DIMENSION` **должна соответствовать модели**
- **Расширение запроса (BM25)**
  - `QUERY_EXPANSION_PROVIDER=none|api|local`
  - `QE_MODEL`, `QE_BASE_URL`, `QE_API_KEY` (или `OPENROUTER_API_KEY`)
- **Режим LOCAL и прогрев моделей**
  - `LOCAL=true|false`
  - `WARMUP_LOCAL_MODELS=true|false`
- **Стратегия идентификаторов при ingestion**
  - `INGEST_ID_MODE=deterministic|uuid`
  - `RECREATE_COLLECTION_ON_START=true|false` (опасно, только dev/debug)

### Про LOCAL

Если выставить `LOCAL=true`:

- по умолчанию используется `EMBEDDING_PROVIDER=local`
- если `QUERY_EXPANSION_PROVIDER` не задан, он будет **по умолчанию `local`**
- если `WARMUP_LOCAL_MODELS=true` (или не задано и `LOCAL=true`), то на старте сервиса произойдёт **прогрев/скачивание локальных моделей** (может занять время на первом запуске)

## API

### Health

```bash
curl http://localhost:8000/health
```

Даже если Qdrant недоступен, эндпоинт вернёт `degraded` (но ingestion/search, конечно, работать не будут).

### Ingest

Пример из `tests/ingest_sample.json`:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  --data @tests/ingest_sample.json
```

#### Важно про дубликаты при повторном ingest

По умолчанию `INGEST_ID_MODE=deterministic`: сервис генерирует **стабильный ID** из `(filename, page_number, chunk_id, text)`.
Это значит, что повторный ingest тех же чанков **не размножает** точки в Qdrant, а делает overwrite.

Если тебе нужно всегда создавать новые точки — выставь `INGEST_ID_MODE=uuid` (это может приводить к дублям при повторной загрузке одного и того же файла).

Если дубли уже накопились (например, ты раньше ингестил с `uuid`), проще всего один раз сбросить коллекцию:
- выставь `RECREATE_COLLECTION_ON_START=true` и перезапусти сервис (dev/debug)
- верни `RECREATE_COLLECTION_ON_START=false`

Формат:
- `chunks[]`: список чанков
  - `text` (обязателен)
  - `filename` (обязателен)
  - `page_number`, `chunk_id` (опционально)
  - `payload` (любой JSON-словарь; например `source_url`, `tags`, и т.п.)

### Search

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  --data '{"query":"гибридный поиск qdrant", "top_k": 5}'
```

Опционально можно фильтровать:

- `filename_filter`: точное совпадение по `filename`
- `payload_filter`: точные совпадения по произвольным полям payload

Пример с `payload_filter`:

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  --data '{"query":"qdrant", "top_k": 5, "payload_filter": {"source_url": "https://qdrant.tech"}}'
```

## Замечания по качеству поиска

- **BM25 индекс** хранится локально в `TEMP_DIR` (по умолчанию `.tmp`) и пополняется при ingestion.
- Если spaCy-модель `en_core_web_sm` не установлена, токенизация будет fallback’ом (поддерживает RU/EN).
- LLM-расширение намеренно применяется **только** к BM25-запросу; dense-вектор строится по исходному запросу для устойчивости семантики.


# Реранкер (Reranker)

Дополнительный модуль для улучшения качества поиска путем переранжирования результатов.

## Что делает реранкер?

Реранкер анализирует **пары "запрос-документ"** и переупорядочивает результаты поиска, выдвигая наиболее релевантные документы на первые позиции.

### Как это работает:
1. **Первый этап**: Гибридный поиск находит N × top_k документов
2. **Второй этап**: Реранкер оценивает каждый документ относительно запроса
3. **Результат**: Топ-k наиболее релевантных документов

## Быстрое использование

```bash
# Включить реранкер в поиске
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  --data '{
    "query": "ваш запрос",
    "top_k": 5,
    "use_reranker": true
  }'

  # Посмотреть все модели
  curl http://localhost:8000/reranker/models
```




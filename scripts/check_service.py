"""Run from the repository root with python -m scripts.check_service."""

import asyncio
import json
import os
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Как называется векторная база данных для масштабируемого семантического поиска?"


async def main():
    e5, bge = (ROOT / ".cache" / name for name in ("e5", "bge"))
    for folder in (e5, bge):
        if not (folder / "model.safetensors").is_file():
            raise SystemExit(f"Missing weights in {folder}. See docs/service.md")

    # Isolate this process from any persistent index, remote providers and .env.
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1",
        HF_HUB_OFFLINE="1",
        NO_PROXY="127.0.0.1,localhost,::1",
        QDRANT_PATH="",
        QDRANT_URL=":memory:",
        RECREATE_COLLECTION_ON_START="false",
        INGEST_ID_MODE="deterministic",
        QUERY_EXPANSION_PROVIDER="none",
        EMBEDDING_PROVIDER="local",
        EMB_MODEL_ID=str(e5),
        EMB_E5_PREFIX="true",
        DENSE_DIMENSION="384",
        RERANKER_PATH=str(bge),
    )
    from src.api.main import app
    from src.experiment.reader import QwenReader

    reader = QwenReader()
    async with httpx.AsyncClient(trust_env=False) as local:
        info = (await local.get(f"{reader.base}/models")).raise_for_status().json()
        if reader.model not in {model["id"] for model in info["data"]}:
            raise SystemExit(f"Local model {reader.model} not found at {reader.base}")

    sample = json.loads((ROOT / "tests/ingest_sample.json").read_text(encoding="utf-8"))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api,
    ):
        batches = [
            (await api.post("/ingest", json=sample)).raise_for_status().json() for _ in range(2)
        ]
        inserted = [batch["inserted"] for batch in batches]
        if inserted != [12, 0] or batches[0]["ids"] != batches[1]["ids"]:
            raise AssertionError(f"Unexpected repeated ingest: {inserted}")

        runs = []
        for enabled in (False, True):
            body = {"question": QUESTION, "top_k": 1, "use_reranker": enabled, "reranker_top_k": 5}
            result = (await api.post("/answer", json=body)).raise_for_status().json()
            source = result["source"]
            start, end = result["start"], result["end"]
            if not (
                source
                and (source["filename"], source["page_number"], source["chunk_id"])
                == ("manual_ru_en.txt", 1, 0)
                and source["source_url"] == "https://qdrant.tech"
                and (start, end) == (0, 6)
                and source["text"][start:end] == result["answer"] == "Qdrant"
                and ("rerank_score" in source["metadata"]) == enabled
            ):
                raise AssertionError(f"Unexpected answer, reranking={enabled}: {result}")
            runs.append({"use_reranker": enabled, **result})

    print(
        json.dumps({"model": reader.model, "inserted": inserted, "runs": runs}, ensure_ascii=False)
    )


if __name__ == "__main__":
    asyncio.run(main())

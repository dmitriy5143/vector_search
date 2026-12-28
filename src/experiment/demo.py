"""Loopback-only interactive SberQuAD demo. Run from the repository root."""

from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .reader import QwenReader

SAMPLES = ((1196, "Кино"), (25593, "География"), (15659, "Спорт"))


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=700)]


class Passage(Question):
    doc_id: int = Field(ge=0, strict=True)


def elapsed(start):
    return round((perf_counter() - start) * 1000, 1)


class Demo:
    def __init__(self, index, reranker, reader, examples, gold):
        self.index = index
        self.reranker = reranker
        self.reader = reader
        self.agent = None
        self.historical = {}
        self.adaptive = None
        self.lock = Lock()
        self.references = {
            row["question"].strip(): {"doc_id": int(doc), "answers": row["answers"]["text"]}
            for row, doc in zip(examples, gold, strict=True)
        }
        by_id = {row["id"]: row["question"] for row in examples}
        self.info = {
            "size": len(index.docs),
            "model": reader.model,
            "samples": [
                {"topic": label, "question": by_id[q]} for q, label in SAMPLES if q in by_id
            ],
        }

    @classmethod
    def load(cls):
        import numpy as np

        from src.reranker.linear import LinearReranker

        from .data import CACHE, partition
        from .encoder import Encoder
        from .retrieval import HybridIndex

        docs, examples, gold = partition("validation")
        demo = cls(
            HybridIndex(docs, Encoder(), raw=True),
            LinearReranker(docs),
            QwenReader(),
            examples,
            gold,
        )

        archive = Path("results/legacy_top10.npz")
        if archive.exists():
            with np.load(archive) as ranks:
                if [x["id"] for x in examples] == ranks["qid"].tolist() and np.array_equal(
                    gold, ranks["gold"]
                ):
                    demo.historical = {
                        row["question"].strip(): ids
                        for row, ids in zip(examples, ranks["legacy"], strict=True)
                    }
        if (CACHE / "bge" / "model.safetensors").exists():
            from .ask import AdaptiveSearch

            demo.adaptive = AdaptiveSearch(docs, supervised=True, index=demo.index)
        demo.info["adaptive"] = demo.adaptive is not None
        return demo

    def search(self, question):
        start = perf_counter()
        ranks, bm25, dense = next(self.index.batches([question], cache=False))
        ranks["linear"] = self.reranker.rank([question], ranks["rrf"], bm25, dense)
        spent = None
        if self.adaptive is not None:
            ids, spent = self.adaptive.search(question)
            ranks["adaptive"] = self.adaptive.groups.first[ids][None, :]
        if question in self.historical:
            ranks["legacy"] = self.historical[question][None, :]
        # Gold labels are joined after inference and are never passed to a model.
        ref = self.references.get(question)
        methods = {}
        for name, result in ranks.items():
            top = [int(i) for i in result[0]]
            position = top.index(ref["doc_id"]) + 1 if ref and ref["doc_id"] in top else None
            methods[name] = {"doc_id": top[0], "position": position}
        sources = {row["doc_id"]: self.index.docs[row["doc_id"]] for row in methods.values()}
        return {
            "methods": methods,
            "pairs": spent,
            "reference": ref,
            "milliseconds": elapsed(start),
            "sources": sources,
        }

    def citation(self, doc_id, answer, start, steps=()):
        if not 0 <= doc_id < len(self.index.docs):
            raise HTTPException(502, "Не удалось определить источник ответа.")
        text = self.index.docs[doc_id]
        checked = answer if answer and answer in text else ""
        return {
            "doc_id": int(doc_id),
            "text": text,
            "answer": checked,
            "milliseconds": elapsed(start),
            "steps": list(steps),
        }

    def read(self, question, doc_id):
        if doc_id >= len(self.index.docs):
            raise HTTPException(404, "Абзац не найден.")
        start = perf_counter()
        text = self.index.docs[doc_id]
        try:
            answer = self.reader.extract(question, text)
        except requests.RequestException:
            # Search and the original passage remain accessible with the LLM offline.
            return dict(self.citation(doc_id, "", start), offline=True)
        return self.citation(doc_id, answer, start)

    def ask_agent(self, question):
        from .agent import TopicAgent

        start = perf_counter()
        if self.agent is None:
            self.agent = TopicAgent(self.index, self.reader)
        try:
            result = self.agent.ask(question)
        except requests.RequestException as exc:
            raise HTTPException(503, "Проверьте, запущен ли локальный сервер Qwen.") from exc
        return self.citation(result["doc_id"], result["answer"], start, result["steps"])


def create_app(factory=Demo.load):
    @asynccontextmanager
    async def lifespan(app):
        app.state.demo = factory()
        yield

    app = FastAPI(lifespan=lifespan, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/")
    def page():
        return FileResponse(
            Path(__file__).with_suffix(".html"), headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/info")
    def info():
        return app.state.demo.info

    @app.post("/api/search")
    def search(body: Question):
        demo = app.state.demo
        with demo.lock:
            return demo.search(body.question)

    @app.post("/api/read")
    def read(body: Passage):
        demo = app.state.demo
        with demo.lock:
            return demo.read(body.question, body.doc_id)

    @app.post("/api/agent")
    def agent(body: Question):
        demo = app.state.demo
        with demo.lock:
            return demo.ask_agent(body.question)

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=18090, access_log=False)

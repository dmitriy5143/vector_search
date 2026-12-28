"""Lazy cross-encoders. Listing available models never downloads weights."""

import math
from threading import Lock

from src.reranker.base import BaseReranker

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
MODELS = (
    DEFAULT_MODEL,
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "cross-encoder/ms-marco-MiniLM-L12-v2",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "BAAI/bge-reranker-base",
    "BAAI/bge-reranker-large",
)


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str = DEFAULT_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.model.to(self.device, dtype=dtype).eval()
        self.lock = Lock()

    def _scores(self, query: str, texts: list[str]) -> list[float]:
        import torch

        scores = []
        with self.lock, torch.inference_mode():
            for offset in range(0, len(texts), 16):
                batch = texts[offset : offset + 16]
                features = self.tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**features).logits
                if logits.shape != (len(batch), 1):
                    raise ValueError("Expected one relevance logit per document")
                scores.extend(logits[:, 0].float().cpu().tolist())
        return scores

    def rerank(self, query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
        if not documents or top_k <= 0:
            return []
        scores = self._scores(query, [doc["text"] for doc in documents])
        if len(scores) != len(documents) or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid relevance scores")
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [
            {**documents[i], "rerank_score": float(scores[i]), "original_rank": i + 1}
            for i in order[:top_k]
        ]

    @staticmethod
    def available_models() -> list[str]:
        return list(MODELS)

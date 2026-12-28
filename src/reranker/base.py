from abc import ABC, abstractmethod
from typing import Any


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict]:
        """Return copies of the top candidates with their original ranks and new scores."""

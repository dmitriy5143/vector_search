from threading import Lock

from src.core.config import settings
from src.reranker.cross_encoder import DEFAULT_MODEL, MODELS, CrossEncoderReranker


class RerankerFactory:
    """Keep only the most recently used model resident."""

    def __init__(self):
        self._lock = Lock()
        self._name = None
        self._model = None

    def get_reranker(self, model_name: str = DEFAULT_MODEL) -> CrossEncoderReranker:
        if model_name not in MODELS:
            raise ValueError("Unsupported reranker")
        with self._lock:
            if model_name != self._name:
                path = settings.reranker_path if model_name == DEFAULT_MODEL else None
                self._model = CrossEncoderReranker(path or model_name)
                self._name = model_name
            return self._model

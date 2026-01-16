import logging
from typing import Optional, Dict, Any
from .cross_encoder import CrossEncoderReranker

_log = logging.getLogger(__name__)

class RerankerFactory:
    """Фабрика для создания реранкеров"""
    
    _instance = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = RerankerFactory()
        return cls._instance
    
    def __init__(self):
        self._rerankers: Dict[str, CrossEncoderReranker] = {}
    
    def get_reranker(
        self, 
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ) -> CrossEncoderReranker:
        """Получить или создать реранкер"""
        if model_name not in self._rerankers:
            _log.info(f"Creating new reranker: {model_name}")
            self._rerankers[model_name] = CrossEncoderReranker(model_name)
        return self._rerankers[model_name]
    
    def clear_cache(self):
        """Очистить кэш реранкеров (для перезагрузки моделей)"""
        self._rerankers.clear()
from abc import ABC, abstractmethod
from typing import List, Dict, Any

class BaseReranker(ABC):
    """Базовый класс для всех реранкеров"""
    
    @abstractmethod
    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]], 
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Переранжировать наши документики"""
        pass
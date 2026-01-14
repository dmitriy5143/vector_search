# src/reranker/cross_encoder.py
import torch
import logging
from typing import List, Dict, Any
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import numpy as np

_log = logging.getLogger(__name__)

def convert_numpy_types(obj):
    """Рекурсивно преобразует numpy типы в Python типы"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log.info(f"Loading cross-encoder: {model_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            _log.info(f"Model {model_name} loaded successfully")
        except Exception as e:
            _log.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not documents:
            return []
        
        # Извлекаем тексты документов
        texts = [doc.get("text", "") for doc in documents]
        
        # Создаем пары запрос-документ
        pairs = [(query, text) for text in texts]
        
        try:
            # Токенизация
            features = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512
            ).to(self.device)
            
            # Вычисление скоров
            with torch.no_grad():
                scores = self.model(**features).logits.squeeze(-1).cpu().numpy()
        except Exception as e:
            _log.error(f"Error during reranking: {e}")
            # Fallback: возвращаем оригинальные документы
            return documents[:top_k]
        
        # Преобразуем numpy типы в Python типы
        scores = convert_numpy_types(scores)
        
        # Сортировка по убыванию скоров
        if isinstance(scores, list):
            ranked_indices = np.argsort(scores)[::-1]
        else:
            ranked_indices = scores.argsort()[::-1]
        
        # Обновление результатов
        reranked_results = []
        for idx in ranked_indices[:top_k]:
            doc = documents[idx].copy()
            # Преобразуем все numpy типы в документе
            doc = convert_numpy_types(doc)
            
            # Добавляем скор и оригинальный ранг
            if isinstance(scores, (list, np.ndarray)):
                doc["rerank_score"] = float(scores[idx])
            else:
                doc["rerank_score"] = float(scores)
            
            doc["original_rank"] = int(idx)  # Преобразуем в int
            reranked_results.append(doc)
        
        _log.info(f"Reranked {len(documents)} documents, top score: {reranked_results[0]['rerank_score']:.4f}")
        return reranked_results
    
    @staticmethod
    def available_models() -> List[str]:
        return [
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "cross-encoder/ms-marco-MiniLM-L-12-v2",
            "cross-encoder/stsb-roberta-base",
            "BAAI/bge-reranker-base",
            "BAAI/bge-reranker-large",
        ]
"""
Sparse Embeddings using BM25 (rank-bm25).
Global BM25 index with STABLE vocabulary across all documents.
"""
import logging
import pickle
import hashlib
import threading
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from collections import Counter
from rank_bm25 import BM25Okapi

from src.core.config import settings

_log = logging.getLogger(__name__)

_thread_local = threading.local()

def _get_thread_nlp():
    if not hasattr(_thread_local, 'nlp'):
        try:
            import spacy
            _thread_local.nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except (OSError, ImportError):
            _log.warning("spaCy model 'en_core_web_sm' not found. Using simple tokenization.")
            _thread_local.nlp = "fallback"
    return _thread_local.nlp

class SparseEmbedder:
    def __init__(self) -> None:
        self.bm25: Optional[BM25Okapi] = None
        self.corpus: List[List[str]] = []
        self.vocabulary: Dict[str, int] = {}
        self._needs_rebuild = False

    def _tokenize(self, text: str) -> List[str]:
        nlp = _get_thread_nlp()
        if nlp and nlp != "fallback":
            doc = nlp(text.lower())
            tokens = [
                token.text
                for token in doc
                if not token.is_stop and not token.is_punct and len(token.text) > 2
            ]
        else:
            import re
            text = text.lower()
            # Unicode-friendly fallback that works for Cyrillic as well (RU/EN/mixed).
            # Match "word characters" excluding underscore, keep numbers, drop very short tokens.
            tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
            tokens = [t for t in tokens if len(t) > 2]
        return tokens

    @property
    def is_fitted(self) -> bool:
        return self.bm25 is not None and len(self.corpus) > 0

    def add_documents(self, documents: List[str], defer_rebuild: bool = False) -> None:
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        self.corpus.extend(tokenized_docs)
        for doc_tokens in tokenized_docs:
            for token in set(doc_tokens):
                if token not in self.vocabulary:
                    self.vocabulary[token] = len(self.vocabulary)
        if defer_rebuild:
            self._needs_rebuild = True
        else:
            self.bm25 = BM25Okapi(self.corpus)
        _log.debug(
            "BM25 corpus updated: %d documents, %d unique tokens (rebuild=%s)",
            len(self.corpus),
            len(self.vocabulary),
            not defer_rebuild,
        )

    def rebuild_index(self) -> None:
        if self.corpus:
            self.bm25 = BM25Okapi(self.corpus)
            self._needs_rebuild = False
            _log.info(
                "BM25 index rebuilt: %d documents, %d unique tokens",
                len(self.corpus),
                len(self.vocabulary),
            )

    def ensure_index_ready(self) -> None:
        if self._needs_rebuild:
            self.rebuild_index()

    def encode_document_for_qdrant(self, doc_index: int) -> Tuple[List[int], List[float]]:
        self.ensure_index_ready()
        if not self.is_fitted or doc_index >= len(self.corpus):
            return [], []
        tokens = self.corpus[doc_index]
        term_freq = Counter(tokens)
        sparse_indices: List[int] = []
        sparse_values: List[float] = []
        for term, freq in term_freq.items():
            if term in self.vocabulary:
                idx = self.vocabulary[term]
                idf = self.bm25.idf.get(term, 0.0) if hasattr(self.bm25, 'idf') else 1.0
                score = freq * idf
                sparse_indices.append(idx)
                sparse_values.append(float(score))
        return sparse_indices, sparse_values

    def encode_query(self, query: str) -> Tuple[List[int], List[float]]:
        self.ensure_index_ready()
        if not self.is_fitted:
            return [], []
        tokens = self._tokenize(query)
        term_freq = Counter(tokens)
        sparse_indices: List[int] = []
        sparse_values: List[float] = []
        for term, freq in term_freq.items():
            if term in self.vocabulary:
                idx = self.vocabulary[term]
                idf = self.bm25.idf.get(term, 0.0) if hasattr(self.bm25, 'idf') else 1.0
                score = freq * idf
                sparse_indices.append(idx)
                sparse_values.append(float(score))
        return sparse_indices, sparse_values

    def save(self, path: Path) -> None:
        self.ensure_index_ready()
        state = {
            'bm25': self.bm25,
            'corpus': self.corpus,
            'vocabulary': self.vocabulary,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        _log.info("BM25 saved to %s: %d docs, %d tokens", path, len(self.corpus), len(self.vocabulary))

    def load(self, path: Path) -> None:
        with open(path, 'rb') as f:
            state = pickle.load(f)
        self.bm25 = state['bm25']
        self.corpus = state['corpus']
        self.vocabulary = state.get('vocabulary', {})
        self._needs_rebuild = False
        if not self.vocabulary and self.corpus:
            _log.warning("Vocabulary not found in saved model, rebuilding...")
            for doc_tokens in self.corpus:
                for token in set(doc_tokens):
                    if token not in self.vocabulary:
                        self.vocabulary[token] = len(self.vocabulary)
        _log.info("BM25 loaded from %s: %d docs, %d tokens", path, len(self.corpus), len(self.vocabulary))

_global_bm25_manager: Optional["BM25Manager"] = None
_bm25_manager_lock = threading.Lock()

def get_bm25_manager() -> "BM25Manager":
    global _global_bm25_manager
    if _global_bm25_manager is None:
        with _bm25_manager_lock:
            if _global_bm25_manager is None:
                _global_bm25_manager = BM25Manager()
                _log.info("Created global BM25Manager singleton")
    return _global_bm25_manager

class BM25Manager:
    def __init__(self, index_path: Optional[Path] = None) -> None:
        self.index_path = index_path or settings.temp_dir / "bm25_index.pkl"
        self.embedder = SparseEmbedder()
        self._document_indices: Dict[str, int] = {}
        self._write_lock = threading.Lock()
        self._batch_mode = False
        self._batch_count = 0
        self._active_ingestions = 0
        self._auto_batch_threshold = 2

        if self.index_path.exists():
            try:
                self._load_full_state()
                _log.info("Loaded existing BM25 index from %s", self.index_path)
            except Exception as e:
                _log.warning("Failed to load BM25 index: %s. Will create new one.", e)

    def _hash_document(self, text: str) -> str:
        import hashlib
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def start_batch(self) -> None:
        with self._write_lock:
            self._batch_mode = True
            self._batch_count = 0
            self._active_ingestions = 0

    def end_batch(self, auto_save: bool = True) -> None:
        with self._write_lock:
            if self._batch_mode:
                self.embedder.rebuild_index()
                self._batch_mode = False
                _log.info("BM25 batch mode ended: %d documents added, index rebuilt", self._batch_count)
                if auto_save:
                    self._save_unlocked()

    def begin_ingestion(self) -> None:
        with self._write_lock:
            self._active_ingestions += 1
            if self._active_ingestions >= self._auto_batch_threshold and not self._batch_mode:
                self._batch_mode = True
                self._batch_count = 0
                _log.info("Auto-enabled BM25 batch mode: %d parallel ingestions detected", self._active_ingestions)

    def end_ingestion(self, force_rebuild: bool = False) -> None:
        with self._write_lock:
            self._active_ingestions = max(0, self._active_ingestions - 1)
            should_rebuild = self._batch_mode and self._active_ingestions == 0 and self._batch_count > 0
            if should_rebuild or force_rebuild:
                self.embedder.rebuild_index()
                self._batch_mode = False
                self._save_unlocked()

    def add_documents(self, documents: List[str], auto_save: bool = True) -> None:
        tokenized_docs = [self.embedder._tokenize(doc) for doc in documents]
        doc_hashes = [self._hash_document(doc) for doc in documents]
        with self._write_lock:
            start_idx = len(self.embedder.corpus)
            defer_rebuild = self._batch_mode
            self.embedder.corpus.extend(tokenized_docs)
            for doc_tokens in tokenized_docs:
                for token in set(doc_tokens):
                    if token not in self.embedder.vocabulary:
                        self.embedder.vocabulary[token] = len(self.embedder.vocabulary)
            if defer_rebuild:
                self.embedder._needs_rebuild = True
            else:
                self.embedder.bm25 = BM25Okapi(self.embedder.corpus)
            for i, doc_hash in enumerate(doc_hashes):
                self._document_indices[doc_hash] = start_idx + i
            if self._batch_mode:
                self._batch_count += len(documents)
            elif auto_save:
                self._save_unlocked()
            _log.debug(
                "BM25 corpus updated: %d documents, %d unique tokens",
                len(self.embedder.corpus),
                len(self.embedder.vocabulary),
            )

    def get_sparse_vectors(self, documents: List[str]) -> List[Tuple[List[int], List[float]]]:
        self.embedder.ensure_index_ready()
        vectors: List[Tuple[List[int], List[float]]] = []
        for doc in documents:
            doc_hash = self._hash_document(doc)
            if doc_hash not in self._document_indices:
                _log.warning("Document not found in BM25 index: %s...", doc[:80])
                vectors.append(([], []))
                continue
            doc_idx = self._document_indices[doc_hash]
            indices, values = self.embedder.encode_document_for_qdrant(doc_idx)
            vectors.append((indices, values))
        return vectors

    def save(self) -> None:
        with self._write_lock:
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder.save(self.index_path)
        indices_path = self.index_path.with_suffix('.indices.pkl')
        with open(indices_path, 'wb') as f:
            pickle.dump(self._document_indices, f)

    def _load_full_state(self) -> None:
        self.embedder.load(self.index_path)
        indices_path = self.index_path.with_suffix('.indices.pkl')
        if indices_path.exists():
            with open(indices_path, 'rb') as f:
                self._document_indices = pickle.load(f)
        else:
            _log.warning("Document indices file not found, index tracking will be incomplete")

    def encode_query(self, query: str) -> Tuple[List[int], List[float]]:
        return self.embedder.encode_query(query)
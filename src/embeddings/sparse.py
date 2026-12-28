"""Stateless BM25 for Qdrant sparse vectors, k1=1.2 and b=0.

Qdrant's Modifier.IDF multiplies *query* coordinates by current corpus IDF.
Document weights never depend on the batch size or previous ingestion order.
"""

import hashlib
import re
import unicodedata
from collections import Counter

K1 = 1.2
_WORD = re.compile(r"[^\W_]+")
Vector = tuple[list[int], list[float]]


def _frequencies(text: str) -> Counter[int]:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    # Qdrant requires uint32 coordinates. Count by coordinate to merge collisions.
    return Counter(
        int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big")
        for token in _WORD.findall(normalized)
    )


def encode_document(text: str) -> Vector:
    counts = _frequencies(text)
    indices = sorted(counts)
    return indices, [(K1 + 1) * counts[i] / (K1 + counts[i]) for i in indices]


def encode_query(query: str) -> Vector:
    counts = _frequencies(query)
    indices = sorted(counts)
    return indices, [float(counts[i]) for i in indices]

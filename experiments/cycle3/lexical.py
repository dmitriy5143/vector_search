"""Fixed BM25F / subword retrieval. Fit statistics only on article text."""

import re
import unicodedata
from functools import lru_cache

import numpy as np
import snowballstemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Lexical variants, not a document- or query-specific vocabulary.
_ALIASES = {
    "днк": "dna",
    "рнк": "rna",
    "мрнк": "mrna",
    "мирнк": "mirna",
    "вич": "hiv",
    "спид": "aids",
    "впч": "hpv",
    "пцр": "pcr",
    "ил": "il",
    "интерлейкин": "il",
    "interleukin": "il",
    "фно": "tnf",
    "ифн": "ifn",
    "иммуноглобулин": "ig",
    "мрт": "mri",
    "атф": "atp",
    "альфа": "alpha",
    "бета": "beta",
    "гамма": "gamma",
    "дельта": "delta",
    "каппа": "kappa",
    "эпсилон": "epsilon",
    "лямбда": "lambda",
}
_GREEK = str.maketrans(
    {
        k: " " + v + " "
        for k, v in zip(
            "αβγδεκλ",
            ("alpha", "beta", "gamma", "delta", "epsilon", "kappa", "lambda"),
            strict=True,
        )
    }
)
_HOMOGLYPHS = str.maketrans("авекмнорстух", "abekmhopctyx")
_WORD = re.compile(r"[a-zа-я]+|\d+")
_BEFORE_DIGIT = re.compile(
    r"\b([a-z]{1,6}|ил|интерлейкин|interleukin|р|сd|фно|вич|впч|ифн)(?:[-‐‑‒–—−]|\s)+(?=\d)"
)
_STEMMER = snowballstemmer.stemmer("russian")


@lru_cache(maxsize=131072)
def _canonical(word, adjacent_number):
    token = _ALIASES.get(word, word)
    if adjacent_number or re.search("[a-z]", token):
        # Map visual lookalikes only in identifiers, never in ordinary Russian prose.
        candidate = token.translate(_HOMOGLYPHS)
        return candidate if candidate.isascii() else token
    return token


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = text.replace("\u0301", "").translate(_GREEK)
    text = _BEFORE_DIGIT.sub(r"\1", text)
    parts = []
    end = -1
    for m in _WORD.finditer(text):
        w = m.group()
        if w.isdigit() and end == m.start() and parts:
            parts[-1] += w
        else:
            adjacent_number = text[m.end() : m.end() + 1].isdigit()
            parts.append(_canonical(w, adjacent_number))
        end = m.end()
    return " ".join(parts)


@lru_cache(maxsize=131072)
def _stem(token):
    if token.isascii():
        return token
    return _STEMMER.stemWord(token)


def _terms(text):
    return [_stem(w) for w in text.split() if len(w) > 1]


def _bm25f(titles, bodies, queries):
    # Each document contributes at most once to document frequency.
    cv = CountVectorizer(analyzer=_terms, dtype=np.float32)
    docs = cv.fit_transform(titles + bodies).tocsr()
    n = len(titles)

    def field(m, b):
        lengths = np.asarray(m.sum(axis=1)).ravel()
        norm = (1 - b) + b * lengths / max(float(lengths.mean()), 1e-6)
        return m.multiply((1 / norm)[:, None])

    tf = (2.0 * field(docs[:n], 0.3) + field(docs[n:], 0.75)).tocsr()
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log1p((n - df + 0.5) / (df + 0.5))
    tf.data *= 2.2 / (1.2 + tf.data)
    tf.data *= idf[tf.indices]
    q = cv.transform(queries)
    q.data.fill(1)
    return (q @ tf.T.tocsr()).toarray().astype(np.float32, copy=False)


def _characters(titles, bodies, queries):
    # Use one shared article-level IDF. Compute each field in a separate pass.
    cv = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=False, dtype=np.float32
    )
    all_docs = cv.fit_transform([t + " " + b for t, b in zip(titles, bodies, strict=True)])
    q = cv.transform(queries)
    out = (q @ all_docs.T.tocsr()).toarray()
    del all_docs
    return 0.75 * out + 0.25 * (q @ cv.transform(titles).T.tocsr()).toarray()


def _scale(x):
    return x / np.maximum(x.max(axis=1, keepdims=True), np.float32(1e-7))


def score(titles: list[str], bodies: list[str], queries: list[str]) -> np.ndarray:
    """Return scores [queries, documents] in the original order; no qrels or fitted weights."""
    if len(titles) != len(bodies):
        raise ValueError("Mismatched title and body counts")
    zeros = np.zeros((len(queries), len(titles)), dtype=np.float32)
    if not titles or not queries:
        return zeros
    t, b, q = ([normalize(x) for x in field] for field in (titles, bodies, queries))
    if not (any(t) or any(b)):
        return zeros
    words = _bm25f(t, b, q) if any(re.search(r"[a-zа-я0-9]{2}", v) for v in t + b) else zeros
    chars = _characters(t, b, q)
    return (0.6 * _scale(words) + 0.4 * _scale(chars)).astype(np.float32, copy=False)

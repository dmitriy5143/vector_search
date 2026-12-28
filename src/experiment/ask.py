"""One-question version of the adaptive pipeline. No labels or qrels used."""

import argparse
import json
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from src.reranker.linear import LinearReranker

from .benchmark import Copies
from .cascade import GAP
from .data import CACHE, download
from .encoder import Encoder
from .expand import depths
from .reader import QwenReader
from .retrieval import BM25, scale, top


class AdaptiveSearch:
    def __init__(self, documents, supervised=False, *, index=None):
        self.groups = Copies(documents)
        self.docs = self.groups.docs
        if index is None:
            self.encoder = Encoder()
            self.vectors = self.encoder.encode(self.docs, "passage")
            self.lexical = BM25(documents)
        else:
            if index.docs != documents:
                raise ValueError("The provided index is from a different corpus")
            self.encoder = index.encoder
            self.vectors = index.vectors[self.groups.first]
            self.lexical = index.bm25
        self.ranker = LinearReranker(self.docs) if supervised else None

    @cached_property
    def cross_encoder(self):
        from src.reranker.cross_encoder import CrossEncoderReranker

        download(("bge",))
        return CrossEncoderReranker(str(CACHE / "bge"))

    @torch.inference_mode()
    def search(self, question):
        bm = self.lexical.score([question])[:, self.groups.first]
        vec = self.encoder.encode([question], "query", cache=False)
        dense = vec @ self.vectors.T
        blend = 0.6 * scale(bm, top(bm, 100)) + 0.4 * scale(dense, top(dense, 100))
        ids = top(blend, 50)[0]
        if len(ids) < 2:
            return ids, 0
        scores = blend[0, ids]
        ordered = ids[:10].copy()
        learned = None
        if self.ranker:
            pool = ids[:10]
            features = self.ranker.features([question], pool[None, :], bm[:, pool], dense[:, pool])
            learned = (
                torch.stack([model(features) for model in self.ranker.models]).mean(0)[0].numpy()
            )
            ordered = pool[np.argsort(-learned, kind="stable")]
        if scores[0] - scores[1] >= GAP:
            return ordered, 0
        first = self.cross_encoder._scores(question, [self.docs[j] for j in ids[:6]])
        count = min(int(depths(np.array(first)[None, :])[0]), len(ids))
        logits = list(first)
        if count > 6:
            logits.extend(
                self.cross_encoder._scores(question, [self.docs[j] for j in ids[6:count]])
            )
        adjusted = learned[:count] if count <= 6 and learned is not None else 4 * scores[:count]
        order = np.argsort(-(np.array(logits) + adjusted), kind="stable")
        return np.concatenate([ids[order], ids[count:]])[:10], count

    def ask(self, question, reader):
        ids, pairs = self.search(question)
        first = int(ids[0])
        paragraph = self.docs[first]
        answer = reader.extract(question, paragraph)
        start = paragraph.index(answer) if answer else None
        return {
            "source_ids": self.groups.groups[first],
            "passage": paragraph,
            "answer": answer,
            "start": start,
            "end": start + len(answer) if answer else None,
            "pairs": pairs,
            "model": reader.model,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=CACHE / "rusbeir" / "corpus.jsonl",
        help='One {"text": "..."} per line. Source IDs are zero-based row indices.',
    )
    parser.add_argument(
        "--supervised", action="store_true", help="also use the SberQuAD-trained ranker"
    )
    args = parser.parse_args()
    with args.corpus.open(encoding="utf-8") as file:
        documents = [json.loads(line)["text"] for line in file]
    if not documents or not all(isinstance(d, str) and d.strip() for d in documents):
        parser.error("Corpus must contain nonempty strings")
    system = AdaptiveSearch(documents, args.supervised)
    print(json.dumps(system.ask(args.question, QwenReader()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

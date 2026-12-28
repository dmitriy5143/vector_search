"""Exact multilingual E5 embeddings with a content-addressed local cache."""

import hashlib
import sqlite3

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .data import CACHE, partition


class Encoder:
    def __init__(self, device=None):
        self.device = device or (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(CACHE / "e5", local_files_only=True)
        self.model = AutoModel.from_pretrained(CACHE / "e5", local_files_only=True).eval()
        self.model.to(self.device, dtype=torch.float32 if self.device == "cpu" else torch.float16)

    @torch.inference_mode()
    def encode(self, texts, role, batch_size=48, cache=True):
        if role not in ("passage", "query"):
            raise ValueError(role)
        data = [f"{role}: {x}" for x in texts]
        keys = [hashlib.sha256((self.device + x).encode()).digest() for x in data]
        vectors = np.empty((len(data), 384), dtype=np.float32)
        db = sqlite3.connect(CACHE / "e5-614241f-v1.db" if cache else ":memory:", timeout=60)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS embeddings (key BLOB PRIMARY KEY, vec BLOB)")
            missing = []
            for i, key in enumerate(keys):
                row = db.execute("SELECT vec FROM embeddings WHERE key=?", (key,)).fetchone()
                if row:
                    vectors[i] = np.frombuffer(row[0], dtype=np.float32)
                else:
                    missing.append(i)
            missing.sort(key=lambda i: len(data[i]))
            for start in range(0, len(missing), batch_size):
                indices = missing[start : start + batch_size]
                batch = self.tokenizer(
                    [data[i] for i in indices],
                    max_length=512,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                vectors[indices] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
                if not np.isfinite(vectors[indices]).all():
                    raise ValueError("Non-finite embedding")
                if cache:
                    with db:
                        db.executemany(
                            "INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                            [(keys[i], vectors[i].tobytes()) for i in indices],
                        )
                if start % (batch_size * 20) == 0 and len(missing) > 100:
                    print(f"{role} {start}/{len(missing)} new vectors", flush=True)
            return vectors
        finally:
            db.close()


if __name__ == "__main__":
    encoder = Encoder()
    print(encoder.device, flush=True)
    for split in ("validation", "train"):
        docs, questions, _ = partition(split)
        encoder.encode(docs, "passage")
        encoder.encode([q["question"] for q in questions], "query")

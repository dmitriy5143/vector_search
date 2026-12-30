"""Warm paired end-to-end XQuAD runs. No QA labels or saved ranks at inference."""

import argparse
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts import pipeline_time as live
from scripts.xquad_blind import sources
from scripts.xquad_infer import expansion, validate_stage
from src.effdl.documents import relevance
from src.effdl.features import boundaries
from src.effdl.native_scan import accelerate
from src.effdl.train import SEEDS
from src.effdl.transfer import encode
from src.effdl.xquad_route import document_model
from src.experiment import xquad_listwise as lw
from src.experiment.data import CACHE
from src.experiment.retrieval import BM25, scale, top
from src.experiment.rusbeir import trec_order
from src.experiment.select_reader import check_model

OUT = Path("results/final_pipeline")
SIZE = 16
BLOCKS = 4
MODES = ("standard", "compressed")


def schedule():
    indices = np.sort(np.random.default_rng(live.SEED).choice(live.N, SIZE * BLOCKS, replace=False))
    for block, idx in enumerate(indices.reshape(BLOCKS, SIZE)):
        for mode in MODES[:: (-1 if block % 2 else 1)]:
            yield block, mode, idx


class Pipeline:
    def __init__(self):
        self.docs, _, self.questions, self.qids = sources()
        self.encoder = live.FreshEncoder()
        self.order = trec_order(len(self.docs))
        self.vectors = self.encoder.encode([self.docs[i] for i in self.order], "passage")
        self.lexical = BM25(self.docs)
        self.tokenizer = AutoTokenizer.from_pretrained(CACHE / "bge", local_files_only=True)
        self.lengths = self.sizes(self.docs) + self.tokenizer.num_special_tokens_to_add(pair=True)
        self.device = self.encoder.device
        self.cross = AutoModelForSequenceClassification.from_pretrained(
            CACHE / "bge", local_files_only=True
        ).eval()
        self.cross.to(self.device, dtype=torch.float32 if self.device == "cpu" else torch.float16)
        self.gdns = [accelerate(document_model("gated_deltanet", seed)) for seed in SEEDS]
        llm = lw.QwenReader()
        if llm.model != lw.MODEL:
            raise ValueError("Unexpected Qwen model")
        check_model(llm)

    def sizes(self, texts):
        return np.array(
            [len(row) for row in self.tokenizer(texts, add_special_tokens=False)["input_ids"]]
        )

    def retrieve(self, queries):
        vectors = self.encoder.encode(queries, "query")
        dense = vectors @ self.vectors.T
        lexical = self.lexical.score(queries)[:, self.order]
        mix = 0.6 * scale(lexical, top(lexical, 100)) + 0.4 * scale(dense, top(dense, 100))
        pool = top(mix, 50)
        return self.order[pool], np.take_along_axis(mix, pool, 1)

    @torch.inference_mode()
    def bge(self, queries, ids, mix):
        z = np.full(ids.shape, np.nan, dtype=np.float32)
        pos = np.arange(ids.shape[1])

        def score(selected, limit=512, batch=24):
            i, j = np.where(selected)
            pairs = [(queries[a], self.docs[ids[a, b]]) for a, b in zip(i, j, strict=True)]
            order = np.argsort([len(q) + len(p) for q, p in pairs])
            for start in range(0, len(order), batch):
                idx = order[start : start + batch]
                inputs = self.tokenizer(
                    [pairs[k] for k in idx],
                    padding=True,
                    truncation=True,
                    max_length=limit,
                    return_tensors="pt",
                ).to(self.device)
                z[i[idx], j[idx]] = self.cross(**inputs).logits.flatten().float().cpu().numpy()

        score(np.broadcast_to(pos < 20, ids.shape))
        score(expansion(mix, z)[:, None] & (pos >= 20))
        validate_stage(mix, z)
        sizes = self.sizes(queries)[:, None] + self.lengths[ids]
        if sizes.max() > 1024:
            raise ValueError("Unexpected BGE length")
        long = np.isfinite(z) & (sizes > 512)
        score(long, 1024, 12)
        return z, long.sum()

    @torch.inference_mode()
    def compact(self, queries, data):
        rows = data["rows"]
        if not len(rows):
            return rows, {}, {"features": 0.0, "selector": 0.0}
        start = clock()
        docs = [self.docs[i] for i in data["top"][rows, :5].ravel()]
        qs = [queries[i] for i in np.repeat(rows, 5)]
        x, bounds = encode(self.encoder, qs, docs)
        ready = clock()
        x = torch.from_numpy(x).float()
        mask = torch.from_numpy(bounds[:, :, 1] > 0)
        predictions = [model(x) for model in self.gdns]
        z = np.stack([relevance(logits, mask).numpy().reshape(-1, 5) for logits in predictions])
        logits = torch.stack(predictions).mean(0)
        pivot = (
            (logits[..., 0] - logits[..., 1])
            .masked_fill(~mask, -torch.inf)
            .argmax(1)
            .numpy()
            .reshape(-1, 5)
        )
        used, keep = live.budget(rows, data["scores"], z)
        short = {}
        for i in used:
            texts = docs[5 * i : 5 * i + 5]
            short[rows[i]] = [
                text if j in keep[i] else live.crop(text, boundaries(text, 128), pivot[i, j])
                for j, text in enumerate(texts)
            ]
        return (
            rows[used],
            short,
            {
                "gdn": z,
                "kept": keep,
                "pivots": pivot,
                "features": ready - start,
                "selector": clock() - ready,
            },
        )

    def run(self, idx, mode):
        if mode not in MODES:
            raise ValueError(mode)
        t0 = clock()
        queries = [self.questions[i] for i in idx]
        ids, mix = self.retrieve(queries)
        t1 = clock()
        z, nlong = self.bge(queries, ids, mix)
        order, scores, rows = lw.prepare(ids, z[:, :20], z)
        t2 = clock()
        data = {
            "idx": idx,
            "top": order,
            "scores": scores,
            "rows": rows,
            "counts": np.isfinite(z).sum(1),
            "qids": [self.qids[i] for i in idx],
        }
        if mode == "compressed":
            active, short, extra = self.compact(queries, data)
        else:
            active, short, extra = rows, None, {"features": 0.0, "selector": 0.0}
        t3 = clock()
        result = live.rerank(data, active, short)
        t4 = clock()
        reading = live.answer(data, result)
        t5 = clock()
        return {
            **{"start_" + k: v for k, v in data.items()},
            **extra,
            **result,
            **{"qa_" + k: v for k, v in reading.items()},
            "long_pairs": nlong,
            "blend": t1 - t0,
            "bge": t2 - t1,
            "gdn_stage": t3 - t2,
            "qwen_rank": t4 - t3,
            "qwen_answer": t5 - t4,
            "wall": t5 - t0,
        }


def benchmark(output):
    output.mkdir(exist_ok=True, parents=True)
    t = clock()
    pipe = Pipeline()
    print("Initialization", clock() - t, flush=True)
    # Disjoint inputs. Force all components through one representative invocation.
    warm = np.array([0, 1, 2])
    if set(warm) & set(np.concatenate([ix for _, _, ix in schedule()])):
        raise ValueError("Warm-up selection overlaps")
    qs = [pipe.questions[i] for i in warm]
    ids, mix = pipe.retrieve(qs)
    logits, _ = pipe.bge(qs, ids, mix)
    order, scores, _ = lw.prepare(ids, logits[:, :20], logits)
    data = {"idx": warm, "top": order, "scores": scores, "rows": np.arange(3)}
    active, short, _ = pipe.compact(qs, data)
    result = live.rerank(data, active, short)
    live.answer(data, result)
    print("Warm-up complete", clock() - t, flush=True)
    for block, mode, idx in schedule():
        t = clock()
        payload = pipe.run(idx, mode)
        np.savez_compressed(output / f"{block}_{mode}.npz", **payload)
        print(
            block,
            mode,
            "rank calls",
            len(payload["active"]),
            "uncertain",
            len(payload["start_rows"]),
            "seconds",
            round(clock() - t, 2),
            "cached",
            int(payload["qa_cached"].sum() + payload["cached"].sum()),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    benchmark(args.output)

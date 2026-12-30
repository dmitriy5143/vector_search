"""Local, bidirectional Giga retrieval on the frozen rus-SciFact split."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from experiments.cycle2.transfer.infer import texts
from experiments.cycle3 import weights
from src.experiment.retrieval import top
from src.experiment.rusbeir import trec_order

OUTPUT = Path(__file__).with_name("giga.npz")
CACHE = Path(".cache/cycle3/embeddings")
# Giga's query-only template with the SciFact instruction in
# https://aclanthology.org/2025.repl4nlp-1.13.pdf#page=15
QUERY = (
    "Instruct: Given a scientific claim, retrieve documents that support or refute the claim"
    "\nQuery: {}"
)


def bidirectional(model):
    if set(model.config.layer_types) != {"full_attention"}:
        raise ValueError("Expected full attention throughout")
    for layer in model.layers:
        layer.self_attn.is_causal = False
    return model.eval()


def load(folder, device):
    for name in weights.DIGEST:
        weights.verify(folder / name)
    print("Verified", weights.REPO, weights.REVISION, flush=True)
    # Use only the installed Qwen3 implementation. The checkpoint has the same keys.
    config = Qwen3Config(**json.loads((folder / "config.json").read_text()))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(folder, local_files_only=True)
    if config.pad_token_id != tokenizer.pad_token_id:
        raise ValueError("Inconsistent padding token")
    model, info = Qwen3Model.from_pretrained(
        folder,
        config=config,
        use_safetensors=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"Incomplete checkpoint load: {info}")
    return bidirectional(model).to(device), tokenizer


def batches(lengths, budget):
    """Keep the padded token count bounded. Preserve the row numbers for scatter."""
    order = np.argsort(-lengths, kind="stable")
    pos = 0
    while pos < len(order):
        width = int(lengths[order[pos]])
        if not 0 < width <= budget:
            raise ValueError(f"Sequence of length {width} cannot fit budget {budget}")
        rows = order[pos : pos + budget // width]
        yield rows
        pos += len(rows)


def hidden(model, ids, keep):
    # A dict bypasses Qwen3Model's automatic causal mask. Mask only padding
    # keys, broadcasting over all heads and query positions in SDPA.
    mask = torch.zeros_like(keep, dtype=model.dtype).masked_fill_(~keep, -torch.inf)
    return model(
        input_ids=ids,
        attention_mask={"full_attention": mask[:, None, None, :]},
        use_cache=False,
    ).last_hidden_state


@torch.inference_mode()
def embed(model, tokens):
    lengths = np.array(list(map(len, tokens)))
    width = lengths.max()
    ids = np.full((len(tokens), width), model.config.pad_token_id, dtype=np.int64)
    for i, row in enumerate(tokens):
        ids[i, : len(row)] = row
    # EOS and PAD have the same ID. The real EOS must participate in pooling.
    keep = torch.from_numpy(np.arange(width) < lengths[:, None]).to(model.device)
    states = hidden(model, torch.from_numpy(ids).to(model.device), keep)
    mask = keep.unsqueeze(-1)
    means = (states.float() * mask).sum(1) / mask.float().sum(1)
    return torch.nn.functional.normalize(means, dim=-1).cpu().numpy()


def cache_key(model, inputs, budget):
    config = {
        "revision": weights.REVISION,
        "digests": weights.DIGEST,
        "encoder": "qwen3-bidirectional-sdpa-mean-l2-fp32-v1",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(model.device),
        "dtype": str(model.dtype),
        "budget": budget,
        "texts": inputs,
    }
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def encode(model, tokenizer, inputs, name, budget, cache=CACHE):
    folder = cache / f"{name}-{cache_key(model, inputs, budget)}"
    folder.mkdir(parents=True, exist_ok=True)
    tokens = tokenizer(
        inputs,
        truncation=False,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )["input_ids"]
    lengths = np.array(list(map(len, tokens)))
    if lengths.max() > model.config.max_position_embeddings:
        raise ValueError("Full text exceeds the context limit")
    vectors = np.empty((len(inputs), model.config.hidden_size), dtype=np.float32)
    steps = list(batches(lengths, budget))
    print(name, "tokens", lengths.sum(), "max", lengths.max(), "batches", len(steps), flush=True)
    done = reused = ntokens = 0
    elapsed = 0.0
    for i, rows in enumerate(steps, 1):
        target = folder / f"{i:04d}.npz"
        if target.is_file():
            with np.load(target) as saved:
                np.testing.assert_array_equal(saved["rows"], rows)
                batch, seconds = saved["vectors"], float(saved["seconds"])
            reused += len(rows)
        else:
            start = perf_counter()
            batch = embed(model, [tokens[j] for j in rows])
            seconds = perf_counter() - start
        if batch.shape != (len(rows), vectors.shape[1]) or batch.dtype != vectors.dtype:
            raise ValueError(f"Unexpected embeddings in {target}")
        if not np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5):
            raise ValueError(f"Non-unit or non-finite embeddings in {target}")
        if not target.is_file():
            tmp = target.with_suffix(".tmp.npz")
            np.savez(tmp, rows=rows, vectors=batch, seconds=seconds)
            tmp.replace(target)
        vectors[rows] = batch
        done += len(rows)
        ntokens += int(lengths[rows].sum())
        elapsed += seconds
        if i <= 2 or i % 10 == 0 or i == len(steps):
            print(
                name,
                f"{i}/{len(steps)}",
                "rows",
                done,
                "reused",
                reused,
                "encode_seconds_incl_cached",
                round(elapsed, 3),
                "tokens/s",
                round(ntokens / elapsed),
                flush=True,
            )
    return vectors


def rank(qvecs, dvecs):
    scores = qvecs @ dvecs.T
    ids = top(scores, 100, trec_order(len(dvecs)))
    return ids.astype(np.int16), np.take_along_axis(scores, ids, axis=1).astype(np.float32)


def run(folder, device, budget):
    start = perf_counter()
    model, tokenizer = load(folder, device)
    print("Loaded", model.device, model.dtype, "seconds", round(perf_counter() - start, 3))
    docs, dids, qs, qids = texts()
    qvecs = encode(model, tokenizer, [QUERY.format(q) for q in qs], "queries", budget)
    dvecs = encode(model, tokenizer, docs, "documents", budget)
    before_search = perf_counter()
    ids, sims = rank(qvecs, dvecs)
    print("Search seconds", round(perf_counter() - before_search, 4))
    tmp = OUTPUT.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids, sims=sims, qids=qids, dids=dids)
    tmp.replace(OUTPUT)
    print("Saved", OUTPUT, ids.shape, "wall seconds", round(perf_counter() - start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--budget", type=int, default=5120)
    args = parser.parse_args()
    run(args.folder, args.device, args.budget)

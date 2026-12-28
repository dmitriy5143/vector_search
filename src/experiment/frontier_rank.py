"""Frozen first stage and equal shortlist comparison against Yuanbao-Reranker-0.6B."""

import hashlib
import json
from time import perf_counter

import numpy as np
import requests
import torch

from .data import CACHE, partition
from .evaluate import OUT, write
from .metrics import paired, per_question

MODEL = "Yuanbao-Search/Yuanbao-Reranker-0.6B"
REV = "67ca28e610fd09986bd572cdf70b880e412a0be3"
FOLDER = CACHE / "yuanbao"
FILES = {
    "config.json": "48d60f3a8b44c23dc5fc76a247ccfc3876cf011472eda340bc5d1588620c5938",
    "tokenizer_config.json": "397bdca5697f44ab70a567f196203e396fc904b1891bb79fc107e304fb3d8f2c",
    "config_sentence_transformers.json": "bc01df2fc4b0d06577658aa3f747ade90193237e6dcd10e4448d3cff728da97e",
    "additional_chat_templates/reranker.jinja": "40eaecdc49bab7c253cbf00c6baca1c046f11dc429964c1ad5c9ccaa44c6cad6",
    "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    "model.safetensors": "5518577ec411e854485f0424a67dd93729a17c1f9f500200f4ce3438ee3477e1",
}


def download(model=MODEL, revision=REV, folder=FOLDER, files=FILES):
    for name, digest in files.items():
        dest = folder / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            with requests.get(
                f"https://huggingface.co/{model}/resolve/{revision}/{name}",
                stream=True,
                timeout=240,
            ) as r:
                r.raise_for_status()
                with tmp.open("wb") as file:
                    for part in r.iter_content(2**20):
                        file.write(part)
            with tmp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(name)
            tmp.replace(dest)
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(name)
        print(name, flush=True)


def encode(tokenizer, pairs):
    # Read the official template as text. No external Python or template code is run.
    source = (FOLDER / "additional_chat_templates/reranker.jinja").read_text()
    prompt = json.loads((FOLDER / "config_sentence_transformers.json").read_text())["prompts"][
        "web_search"
    ]
    prefix = source.split("<Instruct>")[0]
    suffix = "<|im_end|>" + source.rsplit("<|im_end|>", 1)[1].split("{{")[0] + "\n\n"
    texts = [f"{prefix}<Instruct>: {prompt}\n\n<Query>: {q}\n\n<Document>: {d}" for q, d in pairs]
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    return [x[:8192] + suffix_ids for x in tokenizer(texts, add_special_tokens=False)["input_ids"]]


@torch.inference_mode()
def score(pairs, batch_size=12):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.effdl.train import device_name

    device = device_name()
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        FOLDER, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            FOLDER,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    yes, no = [tokenizer.encode(s, add_special_tokens=False)[0] for s in ("yes", "no")]
    head = model.get_output_embeddings().weight[[yes, no]].float()
    encoded = encode(tokenizer, pairs)
    sizes = np.array([len(row) for row in encoded])
    order = np.argsort(sizes, kind="stable")
    values = np.full(len(order), np.nan, dtype=np.float32)
    started = perf_counter()
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        # With causal attention, right-padding is invisible at every real position.
        data = np.full((len(idx), int(sizes[idx].max())), tokenizer.pad_token_id, dtype=np.int64)
        for t, j in enumerate(idx):
            data[t, : sizes[j]] = encoded[j]
        ids = torch.from_numpy(data).to(device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        last = hidden[
            torch.arange(len(idx), device=device), torch.tensor(sizes[idx] - 1, device=device)
        ]
        logits = last.float() @ head.T
        values[idx] = (logits[:, 0] - logits[:, 1]).cpu().numpy()
        if i == 0:
            single = (
                model(input_ids=ids[:1, : sizes[idx[0]]], use_cache=False, logits_to_keep=1)
                .logits[0, -1, [yes, no]]
                .float()
            )
            torch.testing.assert_close(logits[0], single, atol=0.25, rtol=0.02)
        if not np.isfinite(values[idx]).all():
            raise FloatingPointError(i)
        if i % (batch_size * 20) == 0:
            print(i, len(order), round(perf_counter() - started, 1), flush=True)
    return values, sizes


def rankings(data, rows, scores, learned=False):
    # Bypass and tail are identical. In the first six replace the scoring rule only.
    top = data["ids"][:, :10]
    result = np.take_along_axis(top, np.argsort(-data["learned"], kind="stable"), 1)
    values = scores + data["learned"][rows, :6] if learned else scores
    picked = np.argsort(-values, kind="stable")
    result[rows, :6] = np.take_along_axis(top[rows, :6], picked, 1)
    result[rows, 6:] = top[rows, 6:]
    return result


def summarize(data, rows, candidates):
    ref = np.load(OUT / "retrieval_top10.npz")
    gold = ref["gold"]
    np.testing.assert_array_equal(rows, np.flatnonzero(data["depth"] > 0))
    systems = {"blend": data["blend"][rows, :6], "BGE": data["logits"][rows, :6], **candidates}
    orders = {name: rankings(data, rows, scores) for name, scores in systems.items()}
    for key in ("BGE", "Yuanbao"):
        orders[key + "+linear"] = rankings(data, rows, systems[key], True)
    orders["adaptive"] = data["ordered"]
    orders["linear"] = ref["linear"]
    stats = {"n": len(gold), "routed": len(rows), "pairs": len(rows) * 6, "methods": {}}
    base = orders["BGE"][:, 0] == gold
    for name, run in orders.items():
        stats["methods"][name] = {
            "hit1": float(np.mean(run[:, 0] == gold)),
            "routed_hit1": float(np.mean(run[rows, 0] == gold[rows])),
            "mrr10": float(per_question(run, gold)["mrr10"].mean()),
            "hit1_minus_bge": paired(run[:, 0] == gold, base, gold),
        }
    stats["adaptive_minus_yuanbao"] = paired(
        data["ordered"][:, 0] == gold, orders["Yuanbao"][:, 0] == gold, gold
    )
    return stats


def material():
    data = dict(np.load(OUT / "local_cascade.npz"))
    subset = np.flatnonzero(data["depth"] > 0)
    docs, questions, _ = partition("validation")
    pairs = [(questions[i]["question"], docs[d]) for i in subset for d in data["ids"][i, :6]]
    return data, subset, pairs


def main():
    download()
    data, rows, pairs = material()
    logits, sizes = score(pairs)
    np.savez_compressed(OUT / "yuanbao.npz", rows=rows, logits=logits.reshape(-1, 6), sizes=sizes)
    report = summarize(data, rows, {"Yuanbao": logits.reshape(-1, 6)})
    write("frontier_rank.json", report)
    print(report)


if __name__ == "__main__":
    main()

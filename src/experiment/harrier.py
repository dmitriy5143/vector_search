"""Independent reproduction under the same corpus and tie protocol as our runs."""

import json
from time import perf_counter

import numpy as np
import torch

from . import rusbeir
from .benchmark import Copies
from .data import CACHE, partition
from .evaluate import OUT, write
from .frontier_rank import download
from .metrics import paired, per_question
from .retrieval import top

MODEL = "microsoft/harrier-oss-v1-0.6b"
REV = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"
FOLDER = CACHE / "harrier"
FILES = {
    "config.json": "eb15983a1c7f53ecf3d3f1880e676a56967650b0c3c4ed2387c3851133f2d7ef",
    "tokenizer_config.json": "443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0",
    "config_sentence_transformers.json": "ad2096929147368b5d0ba5322ea394d50911be4d348091c9f3b0ad06c3763d91",
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    "model.safetensors": "6bb124227f33c3dbf7fbbd38119b2afa8be959e93666d3c9be7142b66708b66c",
}


@torch.inference_mode()
def encode(texts, model, tokenizer):
    encoded = tokenizer(texts, truncation=True, max_length=8192)["input_ids"]
    size = np.array(list(map(len, encoded)))
    order = np.argsort(size, kind="stable")
    vec = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    started = perf_counter()
    start = 0
    while start < len(order):
        # Sort by token length, right pad. No real token attends to its future.
        indices = order[start : start + 32]
        while len(indices) > 1 and size[indices[-1]] * len(indices) > 6144:
            indices = indices[: len(indices) // 2]
        data = np.full((len(indices), size[indices[-1]]), tokenizer.pad_token_id, dtype=np.int64)
        for i, j in enumerate(indices):
            data[i, : size[j]] = encoded[j]
        batch = torch.from_numpy(data).to(model.device)
        result = model(input_ids=batch, use_cache=False).last_hidden_state
        last = result[
            torch.arange(len(batch), device=model.device),
            torch.tensor(size[indices] - 1, device=model.device),
        ].float()
        vec[indices] = torch.nn.functional.normalize(last, dim=1).cpu().numpy()
        if start == 0:
            view = batch[:1, : size[indices[0]]]
            sample = (
                model(input_ids=view, attention_mask=torch.ones_like(view), use_cache=False)
                .last_hidden_state[0, -1]
                .float()
            )
            if torch.nn.functional.cosine_similarity(sample, last[0], dim=0).item() < 0.999:
                raise ValueError("Pooling discrepancy")
        if start % 512 == 0:
            print(start, len(order), round(perf_counter() - started, 1), flush=True)
        start += len(indices)
    if not np.isfinite(vec).all():
        raise FloatingPointError()
    return vec


def summarize(artifact):
    local = np.load(OUT / "retrieval_top10.npz")
    rus = np.load(OUT / "rusbeir_top10.npz")
    adaptive = np.load(OUT / "local_cascade.npz")["ordered"]
    results = {}
    for key, ref, reference, metric in [
        ("local", local, adaptive, "hit1"),
        ("rus", rus, rus["joint_expanded"], "ndcg10"),
    ]:
        values = per_question(artifact[key], ref["gold"])
        base = per_question(reference, ref["gold"])
        results[key] = {k: float(v.mean()) for k, v in values.items()}
        results[key]["adaptive_minus_" + metric] = paired(base[metric], values[metric], ref["gold"])
    return results


def load_model():
    from transformers import AutoModel, AutoTokenizer

    from src.effdl.train import device_name

    download(MODEL, REV, FOLDER, FILES)
    device = device_name()
    model = (
        AutoModel.from_pretrained(
            FOLDER,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=torch.bfloat16 if device != "cpu" else torch.float32,
            attn_implementation="sdpa",
        )
        .eval()
        .to(device)
    )
    tokenizer = AutoTokenizer.from_pretrained(
        FOLDER, local_files_only=True, trust_remote_code=False
    )
    prompt = json.loads((FOLDER / "config_sentence_transformers.json").read_text())["prompts"][
        "web_search_query"
    ]
    return model, tokenizer, prompt


def main():
    model, tokenizer, prompt = load_model()
    docs, queries, _ = rusbeir.load()
    smaller, questions, _ = partition("validation")
    assert [row["question"] for row in questions] == queries
    copies = Copies(docs)
    mapping = {d: i for i, d in enumerate(copies.docs)}
    select = np.asarray([mapping[d] for d in smaller])
    q = encode([prompt + x for x in queries], model, tokenizer)
    d = encode(copies.docs, model, tokenizer)
    shared = q @ d.T
    chosen = top(shared, 10)
    artifact = {
        "local": top(shared[:, select], 10),
        "rus": copies.expand(chosen),
        "rus_text": copies.first[chosen],
    }
    np.savez_compressed(OUT / "harrier.npz", **artifact)
    summary = summarize(artifact)
    write("harrier.json", summary)
    print(summary)


if __name__ == "__main__":
    main()

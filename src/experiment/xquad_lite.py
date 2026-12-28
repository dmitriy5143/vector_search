"""Reproduce the mini-FRIDA + BGE top-100 configuration locally, without labels."""

import argparse
import json

import numpy as np
import torch

from .data import CACHE
from .evaluate import OUT
from .frontier_rank import download

MODEL = "sergeyzh/rubert-mini-frida"
REV = "bca23f9a824edac256234f60193345cf299356e1"
FOLDER = CACHE / "mini_frida"
FILES = {
    "config.json": "f50373ed9239505d535398ccba70e3e7185ccbe3f32831cc9aa56051c4c9c772",
    "model.safetensors": "4f7f7e9866e57e7f19f76d3960373177f30c6ac627a8c6a677472d526f44d1cd",
    "1_Pooling/config.json": "36e2c194613cbe453d4c0f84dcaf15c924f13ec594979646529efd06ba044e9c",
    "config_sentence_transformers.json": "f97fc3afd1237bea5d6d14204d2aa069426c0018231afb515ee198a1aa242367",
    "modules.json": "e7989e94b5b809d895a9521b708312c1ccd333e183effebaf3838908da2acd53",
    "sentence_bert_config.json": "9cc1f4535f4c1680eeee8ab6dfda2faf04526d8df9873accccd6576f18740bf3",
    "special_tokens_map.json": "5aa43c2f985a25296d5a5ce621c2f77376ca8091a47993c492fd5460b895b140",
    "tokenizer.json": "139995a730139fb2158226e69c5879159c020a71c33c87d65124914663f618ad",
    "tokenizer_config.json": "3e741fa769b1f026ea1752f224a73c78d74053c2de6871155c8d54d94b5c0894",
    "vocab.txt": "922e683050fe99b6c458e2cde448bd7e090846afe5f4a66db5207b139d5a226f",
}
DEPTH = 100
ARCHIVE = OUT / "xquad_lite.npz"


@torch.inference_mode()
def encode(model, tokenizer, texts, batch=24):
    result = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = np.argsort(list(map(len, texts)), kind="stable")
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        token = tokenizer(
            [texts[i] for i in idx],
            truncation=True,
            max_length=2048,
            padding=True,
            return_tensors="pt",
        )
        hidden = model(**token).last_hidden_state
        mask = token["attention_mask"].unsqueeze(-1)
        mean = (hidden * mask).sum(1) / mask.sum(1)
        result[idx] = torch.nn.functional.normalize(mean, dim=1).numpy()
    if not np.isfinite(result).all():
        raise ValueError("Invalid mini-FRIDA vectors")
    return result


def retrieve(docs, questions):
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    download(MODEL, REV, FOLDER, FILES)
    model = AutoModel.from_pretrained(
        FOLDER, local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).eval()
    tok = AutoTokenizer.from_pretrained(FOLDER, local_files_only=True, trust_remote_code=False)
    prompt = json.loads((FOLDER / "config_sentence_transformers.json").read_text())["prompts"]
    q = encode(model, tok, [prompt["query"] + x for x in questions])
    d = encode(model, tok, [prompt["passage"] + x for x in docs])
    return q @ d.T


def pool(sims):
    return np.argsort(-sims, axis=1, kind="stable")[:, :DEPTH]


def reuse(ids, old, short):
    """Reuse only the exact same (question, passage) pairs from BGE."""
    full = np.concatenate((short, old["logits"][:, 20:]), axis=1)
    known = np.full((len(ids), 240), np.nan, dtype=np.float32)
    np.put_along_axis(known, old["ids"], full, axis=1)
    return np.take_along_axis(known, ids, axis=1)


def sort(ids, logits):
    if ids.shape != logits.shape or not np.isfinite(logits).all():
        raise ValueError("Missing or invalid pair scores")
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :10]
    return np.take_along_axis(ids, idx, axis=1)


def run():
    from .cascade import score_pairs
    from .xquad import corpus

    docs, examples, _ = corpus()
    questions = [q["question"] for q in examples]
    assert len(docs) == 240
    sims = retrieve(docs, questions)
    ids = pool(sims)
    with np.load(OUT / "xquad.npz") as old:
        np.testing.assert_array_equal(old["qid"], [row["id"] for row in examples])
        logits = reuse(ids, old, np.load(OUT / "xquad_budget.npy"))
    i, j = np.where(~np.isfinite(logits))
    print("BGE", logits.size, "reused", logits.size - len(i), "new", len(i), flush=True)
    logits[i, j] = score_pairs([(questions[a], docs[ids[a, b]]) for a, b in zip(i, j, strict=True)])
    np.savez_compressed(ARCHIVE, sims=sims, logits=logits, top=sort(ids, logits))
    print("Saved", ARCHIVE, flush=True)


def verify():
    with np.load(ARCHIVE) as x, np.load(OUT / "xquad.npz") as old:
        assert x["sims"].shape == (1190, 240) and np.isfinite(x["sims"]).all()
        ids = pool(x["sims"])
        known = reuse(ids, old, np.load(OUT / "xquad_budget.npy"))
        mask = np.isfinite(known)
        np.testing.assert_array_equal(known[mask], x["logits"][mask])
        np.testing.assert_array_equal(sort(ids, x["logits"]), x["top"])
        return int(mask.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        print(verify(), "previously computed pair scores verified")
    else:
        run()

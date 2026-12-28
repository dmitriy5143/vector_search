"""Reproduce the external SberQuAD reader baseline without using the Qwen server."""

import argparse
import hashlib
import json
import re
import string
from collections import Counter
from itertools import islice

import numpy as np
import requests

from .data import CACHE, download, partition
from .evaluate import OUT, write
from .metrics import paired, qa_metrics
from .probe import LABELS, labels
from .qa_cache import sample

MODEL = "MilyaShams/rubert-russian-qa-sberquad"
REVISION = "e91859a0f4e34ce2208074dd14b94d7c932614cf"
SHA256 = {
    "config.json": "cfee5ec82c22a636c3f049847d011ccd971d9f112954f5ed687f603e737cf6f8",
    "tokenizer.json": "aa68ce2535cea6f63667df615622150c10a72aae14e5ec44285edc4d1c88708a",
    "tokenizer_config.json": "66a1a94b8a89c49d8fdfb486c0b0d2cd3e237efae4c89ce877d7661ff919e088",
    "special_tokens_map.json": "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6",
    "vocab.txt": "78106a3d3ae8600d1ba573b967b9bb731d2c2282957cbc6e26ab20935c3da02b",
    "model.safetensors": "914ea4c6ed9ad12f0e7483d2568a9e88161a4b42c18ba1b1f3710ba0282bc576",
}
WINDOW, OVERLAP, MAX_ANSWER = 512, 96, 30
CASCADE = OUT / "local_cascade.npz"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch():
    root = CACHE / "strong_qa"
    root.mkdir(exist_ok=True, parents=True)
    for name, checksum in SHA256.items():
        path = root / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with requests.get(url, stream=True, timeout=120) as response, tmp.open("wb") as file:
                response.raise_for_status()
                for block in response.iter_content(2**20):
                    file.write(block)
            if digest(tmp) != checksum:
                raise ValueError(f"Bad download: {name}")
            tmp.replace(path)
        elif digest(path) != checksum:
            raise ValueError(f"Checksum mismatch: remove {path}")
    return root


def prefix(text):
    ends = [w.end() for w in islice(re.finditer(r"\S+", text), 128)]
    return text[: ends[-1]] if ends else ""


def best_span(start, end, offsets, sequence_ids):
    """Choose a contiguous context span by the sum of its boundary logits."""
    valid = np.flatnonzero([i == 1 for i in sequence_ids])
    if not len(valid):
        raise ValueError("No context tokens in this window")
    right = np.arange(len(valid))[:, None] + np.arange(MAX_ANSWER)
    scores = start[valid, None] + end[valid[np.minimum(right, len(valid) - 1)]]
    scores[right >= len(valid)] = -np.inf
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    a, b = offsets[valid[i]][0], offsets[valid[i + j]][1]
    return float(scores[i, j]), a, b - a


def predict(pairs, device, batch_size):
    import torch
    from transformers import BertForQuestionAnswering, BertTokenizerFast

    root = fetch()
    tokenizer = BertTokenizerFast.from_pretrained(root, local_files_only=True)
    model = (
        BertForQuestionAnswering.from_pretrained(root, local_files_only=True, use_safetensors=True)
        .eval()
        .to(device)
    )
    questions, contexts = zip(*pairs, strict=True)
    batch = tokenizer(
        list(questions),
        list(contexts),
        truncation="only_second",
        max_length=WINDOW,
        stride=OVERLAP,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    order = sorted(range(len(batch.input_ids)), key=lambda i: len(batch.input_ids[i]))
    best = [(-np.inf, -1, 0)] * len(pairs)
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            ids = order[offset : offset + batch_size]
            # Pad groups of similarly sized examples to a small set of MPS tensor shapes.
            width = (len(batch.input_ids[ids[-1]]) + 31) // 32 * 32
            inputs = {}
            for key in ("input_ids", "token_type_ids", "attention_mask"):
                padded = np.zeros((len(ids), width), dtype=np.int64)
                for row, i in enumerate(ids):
                    padded[row, : len(batch[key][i])] = batch[key][i]
                inputs[key] = torch.from_numpy(padded).to(device)
            output = model(**inputs)
            starts = output.start_logits.cpu().numpy()
            ends = output.end_logits.cpu().numpy()
            for j, i in enumerate(ids):
                pred = best_span(starts[j], ends[j], batch.offset_mapping[i], batch.sequence_ids(i))
                k = batch.overflow_to_sample_mapping[i]
                if pred[0] > best[k][0]:
                    best[k] = pred
            if offset % (batch_size * 20) == 0:
                print(offset + len(ids), "/", len(order), flush=True)
    return {pair: item[1:] for pair, item in zip(pairs, best, strict=True)}, len(order)


def inputs():
    docs, rows, gold = partition("validation")
    ids = sample(len(gold))
    with np.load(CASCADE) as f:
        selected = f["ordered"][:, 0]
    if len(selected) != len(gold) or not np.all((0 <= selected) & (selected < len(docs))):
        raise ValueError("Missing or invalid top-1 passages")
    diagnostic = labels(docs)
    q64 = []
    for row in diagnostic:
        a = row["start"]
        text = docs[row["doc"]][a : a + row["length"]]
        q64.append({"question": row["question"], "answers": {"text": [text]}})
    gold64 = np.array([x["doc"] for x in diagnostic])
    subset = [rows[i] for i in ids]
    short = [prefix(doc) for doc in docs]
    # Each tuple contains questions, reference IDs, actual passage IDs, and input passages.
    return {
        "oracle": (rows, gold, gold, docs),
        "oracle128": (rows, gold, gold, short),
        "oracle512": (subset, gold[ids], gold[ids], docs),
        "cascade512": (subset, gold[ids], selected[ids], docs),
        "cascade512_128": (subset, gold[ids], selected[ids], short),
        "questions64": (q64, gold64, gold64, docs),
        "questions64_128": (q64, gold64, gold64, short),
    }


def pairs_for(group):
    rows, _, selected, docs = group
    return [(row["question"], docs[i]) for row, i in zip(rows, selected, strict=True)]


def squad_v1(prediction, references):
    """DeepPavlov squad_v1 normalization, for the nonempty references in this benchmark."""

    def tokens(text):
        stripped = "".join(c for c in text.lower() if c not in string.punctuation)
        return re.sub(r"\b(a|an|the)\b", " ", stripped).split()

    pred = tokens(prediction)
    em = f1 = 0.0
    for reference in references:
        gold = tokens(reference)
        common = sum((Counter(pred) & Counter(gold)).values())
        em = max(em, float(pred == gold))
        if common:
            f1 = max(f1, 2 * common / (len(pred) + len(gold)))
    return em, f1


def summarize(group, spans):
    rows, gold, selected, docs = group
    np.testing.assert_array_equal(spans[:, 0], selected)
    metrics = []
    for row, (idx, start, size) in zip(rows, spans, strict=True):
        if not 0 <= start < start + size <= len(docs[idx]):
            raise ValueError("Citation outside the given context")
        prediction = docs[idx][start : start + size]
        answers = row["answers"]["text"]
        metrics.append(
            (
                prediction in answers,
                *qa_metrics(prediction, answers),
                *squad_v1(prediction, answers),
            )
        )
    raw, em, f1, v1_em, v1_f1 = np.mean(metrics, axis=0)
    return {
        "n": len(rows),
        "hit1": float(np.mean(gold == selected)),
        "raw_accuracy": float(raw),
        "em": float(em),
        "f1": float(f1),
        "squad_v1_em": float(v1_em),
        "squad_v1_f1": float(v1_f1),
    }


def compare_qwen():
    """Cluster bootstrap of differences on the same passages, using stored predictions."""
    groups = inputs()
    comparisons = {}
    runs = [("oracle512", OUT), ("oracle512", OUT / "qwen36"), ("cascade512", OUT)]
    if (OUT / "qwen36" / "local_cascade_qa.json").is_file():
        runs.append(("cascade512", OUT / "qwen36"))
    with np.load(OUT / "strong_qa.npz") as archive:
        for key, directory in runs:
            rows, gold, selected, docs = groups[key]
            spans = archive[key]
            np.testing.assert_array_equal(spans[:, 0], selected)
            if key == "oracle512":
                model = json.loads((directory / "qa.json").read_text())["model"]
                data = [
                    json.loads(s) for s in (directory / "qa_spans.jsonl").read_text().splitlines()
                ]
                scores = [item["methods"]["oracle"] for item in data]
            else:
                report = json.loads((directory / "local_cascade_qa.json").read_text())
                model, data = report["model"], report["records"]
                scores = data
            np.testing.assert_array_equal([x["id"] for x in data], [r["id"] for r in rows])
            np.testing.assert_array_equal([x["doc"] for x in scores], selected)
            f1 = [
                qa_metrics(docs[d][s : s + n], row["answers"]["text"])[1]
                for (d, s, n), row in zip(spans, rows, strict=True)
            ]
            comparisons[f"{key}_minus_{model}"] = paired(f1, [x["f1"] for x in scores], gold)
    return comparisons


def run(device, batch_size):
    import torch
    import transformers

    download(("sberquad",))
    groups = inputs()
    pairs = {key: pairs_for(group) for key, group in groups.items()}
    unique = list(dict.fromkeys(pair for block in pairs.values() for pair in block))
    predictions, windows = predict(unique, device, batch_size)
    spans = {}
    for key, group in groups.items():
        spans[key] = np.asarray(
            [(d, *predictions[p]) for d, p in zip(group[2], pairs[key], strict=True)],
            dtype=np.int32,
        )
    summary = {k: summarize(v, spans[k]) for k, v in groups.items()}
    print(summary)
    np.savez_compressed(OUT / "strong_qa.npz", **spans)
    write(
        "strong_qa.json",
        {
            "model": MODEL,
            "revision": REVISION,
            "sha256": SHA256,
            "labels_sha256": digest(LABELS),
            "cascade_sha256": digest(CASCADE),
            "spans_sha256": digest(OUT / "strong_qa.npz"),
            "columns": ["doc", "start", "length"],
            "device": device,
            "dtype": "float32",
            "batch_size": batch_size,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "window": WINDOW,
            "overlap": OVERLAP,
            "max_answer": MAX_ANSWER,
            "unique_inputs": len(unique),
            "windows": windows,
            "summary": summary,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--compare", action="store_true", help="compare saved spans offline")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare_qwen(), indent=2))
    else:
        run(args.device, args.batch_size)

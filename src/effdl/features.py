"""Word-level extractive QA inputs. Cache only frozen multilingual E5 features locally."""

import argparse
import re
import unicodedata
from time import perf_counter

import numpy as np
import torch

from src.experiment.data import CACHE, download, partition
from src.experiment.encoder import Encoder
from src.experiment.evaluate import OUT
from src.experiment.metrics import normalize
from src.experiment.qa_cache import sample

DIR = CACHE / "effdl"
WORDS = 128
WIDTH = 384 + 8


def boundaries(text, limit):
    spans = []
    for word in re.finditer(r"\S+", text):
        a, b = word.span()
        while a < b and unicodedata.category(text[a]).startswith("P"):
            a += 1
        while b > a and unicodedata.category(text[b - 1]).startswith("P"):
            b -= 1
        spans.append((a, b, word.end()))
        if len(spans) >= limit:
            break
    return spans


def examples(name):
    docs, rows, gold = partition("train" if name in ("train", "negative") else "validation")
    if name == "negative":
        with np.load(CACHE / "train.npz") as pool:
            np.testing.assert_array_equal(pool["qids"], [x["id"] for x in rows])
            np.testing.assert_array_equal(pool["gold"], gold)
            first = pool["ids"][:, :2]
        ids = np.where(first[:, 0] == gold, first[:, 1], first[:, 0])
        assert (ids != gold).all()
        return rows, [docs[d] for d in ids], ids
    if name == "routed":
        with np.load(OUT / "local_cascade.npz") as scores:
            routed = np.flatnonzero(scores["depth"] > 0)
            ids = scores["ids"][routed, :6].ravel()
        return [rows[i] for i in np.repeat(routed, 6)], [docs[i] for i in ids], ids
    if name == "adaptive":
        ids = sample(len(gold))
        chosen = np.load(OUT / "local_cascade.npz")["ordered"][:, 0]
        return [rows[i] for i in ids], [docs[chosen[i]] for i in ids], chosen[ids]
    if name == "new":
        from src.experiment.probe import labels
        from src.experiment.verify import span

        marks = labels(docs)
        return (
            [
                {
                    "id": i + 1,
                    "question": x["question"],
                    "answers": {"text": [span(docs[x["doc"]], x)]},
                }
                for i, x in enumerate(marks)
            ],
            [docs[x["doc"]] for x in marks],
            np.array([x["doc"] for x in marks]),
        )
    return rows, [docs[i] for i in gold], gold


def inputs(encoder, questions, docs, limit):
    # The answer is not passed to this function. Trim BEFORE the frozen encoder.
    spans = [boundaries(d, limit) for d in docs]
    contexts = [d[: s[-1][-1]] for d, s in zip(docs, spans, strict=True)]
    batch = encoder.tokenizer(
        questions,
        contexts,
        return_offsets_mapping=True,
        return_tensors="pt",
        padding=True,
        max_length=512,
        truncation="only_second",
    )
    offsets = batch.pop("offset_mapping").numpy()
    sequences = [batch.sequence_ids(i) for i in range(len(docs))]
    with torch.inference_mode():
        hidden = encoder.model(**batch.to(encoder.device)).last_hidden_state.cpu().float().numpy()
    data = np.zeros((len(docs), limit, WIDTH), dtype=np.float16)
    bounds = np.zeros((len(docs), limit, 2), dtype=np.int32)
    for i, words in enumerate(spans):
        q = set(normalize(questions[i]).split())
        idxs = np.array([j for j, s in enumerate(sequences[i]) if s == 1])
        offsets_i = offsets[i, idxs]
        bounds[i, : len(words)] = np.array(words)[:, :2]
        starts, _ends = bounds[i, : len(words)].T
        ptr = np.searchsorted(offsets_i[:, 1], starts, side="right")
        for t, (a, b, _) in enumerate(words):
            if a >= b or ptr[t] == len(idxs) or b > offsets_i[-1, 1]:
                bounds[i, t] = 0
                continue
            idx = idxs[ptr[t]]
            data[i, t, :384] = hidden[i, idx]
            token = docs[i][a:b]
            data[i, t, 384:] = [
                normalize(token) in q,
                token[0].isupper(),
                any(c.isdigit() for c in token),
                token.isupper(),
                min(len(token) / 12, 2),
                int(t == 0),
                int(t > 0 and docs[i][words[t - 1][2] - 1] in ".!?"),
                int(docs[i][b : b + 1] in (".", "!", "?", ",", ";", ":")),
            ]
    return data, bounds


def target(text, bounds, row):
    """Align training targets only. Drop examples with no exact normalized word span."""
    target = normalize(row["answers"]["text"][0])
    offset = row["answers"]["answer_start"][0]
    if not target:
        return (-1, -1)
    first, size = target.split()[0], len(target.split())
    matches = []
    for j, (a, b) in enumerate(bounds):
        if b > a and normalize(text[a:b]) == first:
            for k in range(j, min(len(bounds), j + size + 5)):
                last = bounds[k, 1]
                if last > b - 1 and normalize(text[a:last]) == target:
                    matches.append((abs(a - offset), j, k))
    return min(matches)[1:] if matches else (-1, -1)


def prepare(name, encoder, limit, batch_size=48):
    started = perf_counter()
    rows, docs, ids = examples(name)
    DIR.mkdir(exist_ok=True, parents=True)
    file = DIR / f"{name}_{limit}"
    data = np.lib.format.open_memmap(
        str(file) + ".npy", mode="w+", dtype=np.float16, shape=(len(rows), limit, WIDTH)
    )
    spans = np.zeros((len(rows), limit, 2), np.int32)
    order = sorted(
        range(len(docs)), key=lambda i: len(docs[i][: limit * 8]) + len(rows[i]["question"])
    )
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        x, pos = inputs(
            encoder, [rows[i]["question"] for i in indices], [docs[i] for i in indices], limit
        )
        assert np.isfinite(x).all()
        data[indices] = x
        spans[indices] = pos
        if start % (batch_size * 20) == 0:
            print(name, limit, start, len(rows), round(perf_counter() - started, 1), flush=True)
    data.flush()
    y = (
        np.array([target(d, s, r) for d, s, r in zip(docs, spans, rows, strict=True)])
        if name == "train"
        else np.zeros((0, 2), int)
    )
    np.savez_compressed(
        str(file) + ".npz", doc=ids, qid=[r["id"] for r in rows], bounds=spans, target=y
    )
    print(
        "prepared",
        name,
        limit,
        len(rows),
        len(y[y[:, 0] >= 0]),
        round(perf_counter() - started, 1),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--short",
        action="store_true",
        help="also encode validation at 32/64/256 words, hard negatives and routed candidates",
    )
    args = parser.parse_args()
    download()
    encoder = Encoder()
    for name in ("train", "validation", "adaptive", "new"):
        prepare(name, encoder, WORDS)
    if args.short:
        for limit in (32, 64, 256):
            prepare("validation", encoder, limit)
        for name in ("negative", "routed"):
            prepare(name, encoder, WORDS)


if __name__ == "__main__":
    main()

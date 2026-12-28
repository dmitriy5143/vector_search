"""Exploratory length sensitivity. Keep the candidate pools, change BGE truncation."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from scripts.xquad_blind import sources
from scripts.xquad_infer import STAGE, trec
from scripts.xquad_trec import verify_scores

from . import xquad_listwise as lw
from . import xquad_lite as mini
from .cascade import score_pairs
from .data import CACHE
from .evaluate import OUT, write
from .metrics import per_question
from .verify import read

PAIRS = OUT / "xquad_length.npz"
CALLS = OUT / "xquad_length_llm.npz"
FILENAME = "xquad_length.json"


def pools():
    with np.load(STAGE) as s, np.load(mini.ARCHIVE) as x:
        return {"wide": (s["ids"], s["logits"]), "mini100": (mini.pool(x["sims"]), x["logits"])}


def lengths(docs, questions):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CACHE / "bge", local_files_only=True)

    def sizes(texts):
        return np.array([len(row) for row in tok(texts, add_special_tokens=False)["input_ids"]])

    return (
        sizes(questions)[:, None] + sizes(docs)[None, :] + tok.num_special_tokens_to_add(pair=True)
    )


def select(length, inputs):
    mask = np.zeros(length.shape, dtype=bool)
    for ids, scores in inputs.values():
        hits = np.zeros_like(mask)
        np.put_along_axis(hits, ids, np.isfinite(scores), axis=1)
        mask |= hits
    return np.where(mask & (length > 512))


def run_pairs():
    docs, _, questions, qs = sources()
    with np.load(STAGE) as s:
        np.testing.assert_array_equal(s["qids"], qs)
    lens = lengths(docs, questions)
    assert lens.max() <= 1024
    i, j = select(lens, pools())
    print("rescoring", len(i), flush=True)
    values = score_pairs(
        [(questions[a], docs[b]) for a, b in zip(i, j, strict=True)], batch=12, max_length=1024
    )
    np.savez_compressed(PAIRS, length=lens.astype(np.int16), scores=values)


def extended_pools():
    data = pools()
    with np.load(PAIRS) as p:
        length = p["length"]
        i, j = select(length, data)
        assert np.isfinite(p["scores"]).all() and p["scores"].shape == i.shape
        full = np.full(length.shape, np.nan, dtype=np.float32)
        full[i, j] = p["scores"]
    counts = {}
    for k, (ids, scores) in data.items():
        new = np.take_along_axis(full, ids, axis=1)
        replace = np.isfinite(new) & np.isfinite(scores)
        counts[k] = int(replace.sum())
        scores[replace] = new[replace]
    return data, counts


def prepare():
    data, counts = extended_pools()
    ids, scores = data["wide"]
    return lw.prepare(ids, scores[:, :20], scores), mini.sort(*data["mini100"]), counts


def run_calls():
    from .select_reader import check_model

    server = lw.QwenReader()
    if server.model != lw.MODEL:
        raise ValueError("Unexpected reader")
    check_model(server)
    docs, _, questions, _ = sources()
    (base, _, rows), _, _ = prepare()
    jobs = list(lw.prompts(docs, questions, base, rows))
    with np.load(lw.TARGET) as c:
        index = {key: i for i, key in enumerate(c["keys"])}
        raw = c["raw"].reshape(-1, 5)
    keys = [lw.cache_key(p) for p in jobs]
    extra = [p for p, key in zip(jobs, keys, strict=True) if key not in index]
    print("calls", len(jobs), "new", len(extra), flush=True)
    with ThreadPoolExecutor(2) as ex:
        other = {r["key"]: r["scores"] for r in ex.map(lambda p: lw.request(p, server.base), extra)}
    new = np.array([raw[index[key]] if key in index else other[key] for key in keys]).reshape(
        -1, 2, 5
    )
    np.savez_compressed(CALLS, keys=keys, raw=new, rows=rows)


def evaluate(verify=False, official=False):
    import gzip

    (base, scores, rows), mini100, counts = prepare()
    with np.load(CALLS) as d, np.load(PAIRS) as p, np.load(lw.TARGET) as c:
        np.testing.assert_array_equal(rows, d["rows"])
        systems = lw.rerank(base, scores, rows, d["raw"])
        first = {k: i for i, k in enumerate(c["keys"])}
        shared = [i for i, k in enumerate(d["keys"]) if k in first]
        np.testing.assert_array_equal(
            d["raw"].reshape(-1, 5)[shared],
            c["raw"].reshape(-1, 5)[[first[d["keys"][i]] for i in shared]],
        )
        if official:
            docs, _, questions, _ = sources()
            np.testing.assert_array_equal(p["length"], lengths(docs, questions))
            jobs = lw.prompts(docs, questions, base, rows)
            np.testing.assert_array_equal(d["keys"], [lw.cache_key(j) for j in jobs])
        stats = {
            "max_tokens": int(p["length"].max()),
            "changed_length": counts,
            "unique_rescored": len(p["scores"]),
            "calls": len(d["keys"]),
            "reused": len(shared),
        }
        with np.load(OUT / "xquad.npz") as x:
            g = x["gold"]
            qs = x["qid"]
        stats["truncated_gold_pairs"] = int((p["length"][np.arange(len(g)), g] > 512).sum())
        names = read("xquad_document_ids.json")
        refs = {q: (names[i], 1) for q, i in zip(qs, g, strict=True)}
        if official:
            from scripts.xquad_trec import rusbeir_mapping

            from .xquad import corpus

            assert rusbeir_mapping(*corpus()) == (names, refs)
        systems["mini100"] = mini100
        methods = {}
        with np.load(mini.ARCHIVE) as x:
            for k in ("mini100", "wide", "forward", "primary"):
                v = systems[k]
                old = x["top"] if k == "mini100" else c[k]
                r = per_question(v, g)
                oldscore = per_question(old, g)["ndcg10"]
                m = {name: float(y.mean()) for name, y in r.items()}
                m["correct"] = int(r["hit1"].sum())
                m["higher"] = int((r["ndcg10"] > oldscore).sum())
                m["lower"] = int((r["ndcg10"] < oldscore).sum())
                m["delta"] = float((r["ndcg10"] - oldscore).mean())
                payload = trec(qs, names, v, k + "_full")
                verify_scores(payload, refs, m, trec_eval=official)
                path = OUT / f"xquad_{k}_full.trec.gz"
                if verify:
                    assert gzip.decompress(path.read_bytes()) == payload
                else:
                    path.write_bytes(gzip.compress(payload, mtime=0))
                methods[k] = m
        return {**stats, "methods": methods}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--official", action="store_true")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute all truncated pairs and changed LLM prompts",
    )
    args = parser.parse_args()
    if args.recompute:
        run_pairs()
        run_calls()
    result = evaluate(args.verify, args.official)
    if args.verify:
        assert result == read(FILENAME)
    else:
        write(FILENAME, result)
    print(result)

"""Audit an independently generated trace and TREC run from an empty cache."""

import argparse
import gzip
import hashlib

import numpy as np

from scripts.xquad_infer import STAGE, trec, validate_stage
from scripts.xquad_trec import rusbeir_mapping, verify_scores

from . import xquad_listwise as lw
from .evaluate import OUT, write
from .metrics import per_question
from .verify import read

FILENAME = "xquad_repeat.json"
TRACE = OUT / "xquad_repeat.npz"
RUN = OUT / "xquad_repeat.trec.gz"


def rebuild(t):
    validate_stage(t["scores"], t["logits"])
    initial, scores, rows = lw.prepare(t["ids"], t["logits"][:, :20], t["logits"])
    np.testing.assert_array_equal(rows, t["rows"])
    assert t["observed"].shape == t["raw"].shape
    assert t["observed"].any(2).all() and (t["tokens"] > 0).all()
    assert t["keys"].shape == t["tokens"].shape == (2 * len(rows),)
    outputs = lw.rerank(initial, scores, rows, t["raw"])
    for k, out in outputs.items():
        np.testing.assert_array_equal(t[k], out)
    return outputs


def evaluate(official=False):
    with np.load(TRACE) as t, np.load(STAGE) as s, np.load(lw.TARGET) as c:
        np.testing.assert_array_equal(t["qids"], s["qids"])
        rankings = rebuild(t)
        info = {
            "unchanged_candidate_positions": int((s["ids"] == t["ids"]).sum()),
            "candidate_positions": t["ids"].size,
            "pairs": int(np.isfinite(t["logits"]).sum()),
            "calls": len(t["keys"]),
            "unchanged_prompts": len(set(c["keys"]) & set(t["keys"])),
            "input_tokens": int(t["tokens"].sum()),
            "missing_digit_logits": int((~t["observed"]).sum()),
        }
        ids = read("xquad_document_ids.json")
        with np.load(OUT / "xquad.npz") as x:
            gold = x["gold"]
            np.testing.assert_array_equal(t["qids"], x["qid"])
        refs = {q: (ids[g], 1) for q, g in zip(t["qids"], gold, strict=True)}
        if official:
            from .xquad import corpus

            docs, qs, g = corpus()
            assert rusbeir_mapping(docs, qs, g) == (ids, refs)
            jobs = lw.prompts(docs, [q["question"] for q in qs], rankings["wide"], t["rows"])
            np.testing.assert_array_equal(t["keys"], [lw.cache_key(job) for job in jobs])
        for name in ("primary", "forward"):
            top = rankings[name]
            m = per_question(top, gold)
            payload = trec(t["qids"], ids, top, name)
            if name == "primary":
                assert gzip.decompress(RUN.read_bytes()) == payload
            info[name] = {
                **{k: float(v.mean()) for k, v in m.items()},
                "uncompressed_sha256": hashlib.sha256(payload).hexdigest(),
                "changed_top1": int((c[name][:, 0] != top[:, 0]).sum()),
                "changed_top10": int(np.any(c[name] != top, axis=1).sum()),
                "correct": int(m["hit1"].sum()),
            }
            verify_scores(payload, refs, info[name], trec_eval=official)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    info = evaluate(args.official)
    if args.verify:
        assert read(FILENAME) == info
    else:
        write(FILENAME, info)
    print(info)

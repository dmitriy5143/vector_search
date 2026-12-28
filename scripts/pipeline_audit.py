"""Recompute retrieval and QA metrics from the fresh runs, separately from prediction."""

import argparse
import gzip
import json

import numpy as np

from scripts.effdl_infer import sort_selected
from scripts.pipeline_time import OUT, SEED, WORK, N, budget, read_npz
from scripts.xquad_infer import trec
from src.effdl.xquad_route import stats
from src.experiment.metrics import paired, per_question, qa_metrics
from src.experiment.reader import extract_span

SUMMARY = OUT / "pipeline.json"


def qa_scores(generations, refs):
    if len(generations) != len(refs):
        raise ValueError("Incomplete outputs")
    return np.array([qa_metrics(x, r) for x, r in zip(generations, refs, strict=True)])


def rescore(data, gold):
    return per_question(data, gold)["ndcg10"]


def verify_stages(d, base):
    rows = np.flatnonzero(base["scores"][:, 0] - base["scores"][:, 1] < 3)
    np.testing.assert_array_equal(rows, base["rows"])
    if "gdn" in d:
        selected, keep = budget(rows, base["scores"], d["gdn"])
        np.testing.assert_array_equal(d["kept"], keep)
        rows = rows[selected]
    np.testing.assert_array_equal(d["active"], rows)
    np.testing.assert_array_equal(d["top"], sort_selected(base["top"], rows, d["raw"]))
    assert np.isin(base["counts"], [20, 50]).all()
    assert len(d["tokens"]) == len(rows) and (d["tokens"] > 0).all()
    assert len(d["elapsed"]) == len(rows) and np.all(d["elapsed"] > 0)
    assert np.all(d["elapsed"] <= d["rerank"])
    assert np.all(np.isfinite(d["top"])) and d["top"].shape == (len(base["idx"]), 10)
    return rows


def clock_parts(d, base):
    return {k: float(base[k]) for k in ("blend", "bge", "full_window")} | {
        k: float(d.get(k, 0)) for k in ("features", "selector", "rerank")
    }


def retrieval(verify, gold, qids):
    prefix, standard, compressed = [
        read_npz((OUT if verify else WORK) / f"{name}_{N}.npz")
        for name in ("prefix", "baseline", "compact")
    ]
    np.testing.assert_array_equal(qids, prefix["qids"])
    np.testing.assert_array_equal(prefix["idx"], np.arange(N))
    out = {}
    for name, d in [("standard", standard), ("compressed", compressed)]:
        used = verify_stages(d, prefix)
        times = clock_parts(d, prefix)
        assert all(t >= 0 for t in times.values())
        out[name] = {
            **stats(d["top"], gold),
            "calls": len(used),
            "tokens": int(d["tokens"].sum()),
            "cached": int(d["cached"].sum()),
            "seconds": sum(times.values()),
            "timings": times,
        }
    used = compressed["active"]
    sub = np.searchsorted(standard["active"], used)
    np.testing.assert_array_equal(standard["active"][sub], used)
    raw = standard["raw"][sub]
    compact = compressed["top"]
    same = sort_selected(prefix["top"], used, raw)
    ensemble = sort_selected(prefix["top"], used, (raw + compressed["raw"]) * 0.5)
    no_llm = prefix["top"]
    with np.load(OUT / "linear_live.npz") as prev:
        linear = prev["top"]
    with np.load(OUT / "xquad_route.npz") as prev:
        np.testing.assert_array_equal(prefix["rows"], prev["rows"])
        gdn_diff = float(np.max(np.abs(prev["document_gated_deltanet"] - compressed["gdn"])))
        np.testing.assert_allclose(
            prev["document_gated_deltanet"], compressed["gdn"], atol=0.005, rtol=0
        )
    info = {
        "same_budget_full": stats(same, gold),
        "joint": stats(ensemble, gold),
        "bge": stats(no_llm, gold),
        "same_budget_full_tokens": int(standard["tokens"][sub].sum()),
        "gdn_difference": gdn_diff,
        "pairs": int(prefix["counts"].sum()),
        "groups": len(np.unique(gold)),
    }
    from src.effdl.xquad_route import baseline

    wide, forward, rows = baseline()
    np.testing.assert_array_equal(prefix["top"], wide)
    np.testing.assert_array_equal(prefix["rows"], rows)
    info["full_ranks_equal_to_saved"] = bool(np.array_equal(forward, standard["top"]))
    info["fresh_vs_saved_differ"] = int((standard["top"] != forward).sum())
    info["changes"] = {}
    for k, m in [
        ("same_budget", same),
        ("standard", standard["top"]),
        ("linear", linear),
        ("bge", no_llm),
    ]:
        info["changes"][k] = paired(rescore(compact, gold), rescore(m, gold), gold)
    names = json.loads((OUT.parent / "xquad_document_ids.json").read_text())
    for name, run in [
        ("gdn_compact", compact),
        ("gdn_full", same),
        ("gdn_joint", ensemble),
        ("fresh_forward", standard["top"]),
    ]:
        content = trec(qids, names, run, name)
        dest = OUT / f"{name}.trec.gz"
        if verify:
            assert gzip.decompress(dest.read_bytes()) == content
        else:
            dest.write_bytes(gzip.compress(content, mtime=0))
    if not verify:
        for name, d in [("prefix", prefix), ("baseline", standard), ("compact", compressed)]:
            np.savez_compressed(OUT / f"{name}_{N}.npz", **d)
    return out, info


def answers(gold, qids, with_text):
    idx = np.sort(np.random.default_rng(SEED).choice(N, 64, replace=False))
    if with_text:
        from src.experiment.xquad import corpus

        docs, examples, _ = corpus()
        by_id = {x["id"]: x for x in examples}
        refs = [by_id[qids[i]]["answers"]["text"] for i in idx]
        assert all(docs[gold[i]] == by_id[qids[i]]["context"] for i in idx)
    out = {}
    pairs = {}
    for mode in ("standard", "compressed", "memory"):
        d = read_npz(OUT / f"qa_{mode}.npz")
        np.testing.assert_array_equal(idx, d["start_idx"])
        assert len(d["qa_answer"]) == 64 and np.isfinite(d["qa_seconds"]).all()
        assert np.all(d["qa_seconds"] > 0) and np.all(d["qa_seconds"] <= d["qa_reading"])
        if mode != "memory":
            prefix = {k[6:]: v for k, v in d.items() if k.startswith("start_")}
            np.testing.assert_array_equal(qids[idx], prefix["qids"])
            active = verify_stages(d, prefix)
            if with_text:
                for ans, free, top in zip(d["qa_answer"], d["qa_free"], d["top"], strict=True):
                    assert ans == extract_span(free, docs[top[0]])
            times = clock_parts(d, prefix)
            score = stats(d["top"], gold[idx])
        else:
            np.testing.assert_array_equal(d["qa_free"], d["qa_answer"])
            times, score, active = {}, {}, []
        times["reading"] = float(d["qa_reading"])
        elapsed = float(d["wall"])
        times["other"] = elapsed - sum(times.values())
        assert times["other"] >= -1e-6 and np.isfinite(elapsed)
        if with_text:
            for field in ("answer", "free"):
                pairs[mode + "_" + field] = qa_scores(d["qa_" + field], refs)
        else:
            with np.load(OUT / "qa_metrics.npz") as m:
                for field in ("answer", "free"):
                    key = mode + "_" + field
                    pairs[key] = m[key]
                    assert m[key].shape == (64, 2) and np.all((m[key] >= 0) & (m[key] <= 1))
        em, f1 = pairs[mode + "_answer"].mean(0)
        out[mode] = {
            **score,
            "em": float(em),
            "f1": float(f1),
            "free_f1": float(pairs[mode + "_free"][:, 1].mean()),
            "seconds": elapsed,
            "empty": sum(1 for a in d["qa_answer"] if not a),
            "timings": times,
            "calls": len(active),
            "answer_calls": 64,
            "tokens_ranking": int(np.sum(d.get("tokens", 0))),
            "tokens_in": int(d["qa_prompt"].sum()),
            "tokens_out": int(d["qa_completion"].sum()),
            "cached": int(d["qa_cached"].sum() + np.sum(d.get("cached", 0))),
        }
    diffs = {
        k: paired(pairs["compressed_answer"][:, 1], pairs[k + "_answer"][:, 1], gold[idx])
        for k in ("standard", "memory")
    }
    return out, diffs, pairs


def audit(verify, with_text):
    with np.load(OUT.parent / "xquad.npz") as x:
        gold, qids = x["gold"], x["qid"]
    r, c = retrieval(verify, gold, qids)
    a, d, pairs = answers(gold, qids, with_text or not verify)
    payload = {
        "retrieval": r,
        "controls": c,
        "answers": a,
        "delta_f1": d,
        "retrieval_n": N,
        "answer_n": 64,
        "seed": SEED,
        "parallel": 3,
    }
    for k, v in (("retrieval", r), ("answers", a)):
        payload[k + "_speedup"] = v["standard"]["seconds"] / v["compressed"]["seconds"]
    if verify:
        np.testing.assert_equal(payload, json.loads(SUMMARY.read_bytes()))
        if with_text:
            with np.load(OUT / "qa_metrics.npz") as m:
                np.testing.assert_equal(dict(m), pairs)
    else:
        np.savez_compressed(OUT / "qa_metrics.npz", **pairs)
        SUMMARY.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--with-text", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.verify, args.with_text), indent=2))

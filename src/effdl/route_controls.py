"""Exploratory compute-matched controls. Retain all policies and the independent live run."""

import argparse
import gzip
import json

import numpy as np

from scripts.effdl_infer import sort_selected, unanimous
from scripts.xquad_infer import trec
from scripts.xquad_trec import rusbeir_mapping, verify_scores
from src.experiment import xquad, xquad_length
from src.experiment.metrics import paired, per_question
from src.experiment.verify import read

from .train import ARCHS, RUN
from .xquad_route import RAW, baseline, stats

REPORT = RUN / "route_controls.json"


def by_budget(wide, forward, routed, gaps, n):
    if not 0 <= n <= len(routed) or gaps.shape != (len(routed),):
        raise ValueError("Invalid budget")
    selected = routed[np.argsort(gaps, kind="stable")[:n]]
    out = wide.copy()
    out[selected] = forward[selected]
    return out, selected


def policy(wide, forward, rows, z, mode):
    if mode == "unanimous":
        use = unanimous(z)
    elif mode == "mean":
        use = z.mean(0).argmax(1) != 0
    else:
        raise ValueError(mode)
    actual = rows[use]
    top = wide.copy()
    top[actual] = forward[actual]
    return top, actual


def controls():
    wide, forward, rows = baseline()
    (_, s, _), _, _ = xquad_length.prepare()
    gaps = s[rows, 0] - s[rows, 1]
    with np.load(xquad_length.CALLS) as x:
        keys = x["keys"][::2]
    with np.load(RAW) as d, np.load(RUN.parent / "xquad.npz") as x:
        g = x["gold"]
        qids = x["qid"]
        np.testing.assert_array_equal(qids, d["qid"])
        np.testing.assert_array_equal(rows, d["rows"])
        all_stats = {}
        orders = {}
        for arch in ARCHS:
            z = d["document_" + arch]
            for mode in ("mean", "unanimous"):
                name = arch + "_" + mode
                top, used = policy(wide, forward, rows, z, mode)
                same, other = by_budget(wide, forward, rows, gaps, len(used))
                m = per_question(top, g)["ndcg10"]
                f = per_question(forward, g)["ndcg10"]
                changes = np.flatnonzero(m != f)
                all_stats[name] = {
                    "calls": len(used),
                    "metrics": stats(top, g),
                    "gap_only": stats(same, g),
                    "vs_gap": paired(m, per_question(same, g)["ndcg10"], g),
                    "vs_forward": paired(m, f, g),
                    "different_gold_ranks": qids[changes].tolist(),
                    "ids_called": qids[used].tolist(),
                    "ids_gap_only": qids[other].tolist(),
                }
                orders[name] = (top, used)
    return all_stats, orders, qids, g, keys


def audit(official=False, verify=False):
    policies, orders, qs, gold, keys = controls()
    ids = read("xquad_document_ids.json")
    refs = {q: (ids[i], 1) for q, i in zip(qs, gold, strict=True)}
    if official:
        assert rusbeir_mapping(*xquad.corpus()) == (ids, refs)
    with np.load(RUN / "linear_live.npz") as d, np.load(RAW) as raw:
        np.testing.assert_array_equal(qs, d["qids"])
        np.testing.assert_array_equal(raw["rows"], d["rows"])
        np.testing.assert_allclose(d["z"], raw["document_linear_attn"], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(d["wide"], baseline()[0])
        replay, active = orders["linear_attn_unanimous"]
        np.testing.assert_array_equal(active, d["active"])
        np.testing.assert_array_equal(keys[unanimous(d["z"])], d["keys"])
        top = sort_selected(d["wide"], active, d["raw"])
        np.testing.assert_array_equal(top, d["top"])
        live = {
            **stats(top, gold),
            "calls": len(active),
            "tokens": int(d["tokens"].sum()),
            "selection_seconds": float(d["selection_seconds"]),
            "qwen_seconds": float(d["qwen_seconds"]),
            "reused_bge": bool(d["reused_bge"]),
            "device": str(d["device"]),
            "changed_first": int((top[:, 0] != replay[:, 0]).sum()),
            "changed_top10": int(np.any(top != replay, axis=1).sum()),
        }
        payload = trec(qs, ids, top, "effdl_linear")
        assert gzip.decompress((RUN / "linear_live.trec.gz").read_bytes()) == payload
        verify_scores(payload, refs, live, trec_eval=official)
    for name in ("gated_deltanet_mean", "linear_attn_mean"):
        data = trec(qs, ids, orders[name][0], name)
        verify_scores(data, refs, policies[name]["metrics"], trec_eval=official)
        target = RUN / (name + ".trec.gz")
        if verify:
            assert gzip.decompress(target.read_bytes()) == data
        else:
            target.write_bytes(gzip.compress(data, mtime=0))
    report = {"controls": policies, "live": live}
    if verify:
        np.testing.assert_equal(report, json.loads(REPORT.read_text()))
    else:
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(live)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    audit(args.official, args.verify)

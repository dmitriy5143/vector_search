"""Frozen EffDL heads on the same rus-XQuAD passages as BGE and Qwen.

No training, query selection by labels, or dev score tuning. See
docs/effdl_xquad_protocol.md for the two fixed document policies.
"""

import argparse
import hashlib
import json

import numpy as np
import torch
from safetensors.torch import load_file

from scripts.xquad_blind import sources
from src.experiment import xquad, xquad_length
from src.experiment.encoder import Encoder
from src.experiment.metrics import paired, per_question
from src.experiment.xquad_listwise import rerank

from .documents import relevance
from .evaluate import intervals, metrics
from .train import ARCHS, BATCH, RUN, SEEDS, device_name, load, make, score
from .transfer import encode

ARCH_READ = (*ARCHS, "matched")
RAW = RUN / "xquad_route.npz"
SUMMARY = RUN / "xquad_route.json"


def baseline():
    (wide, scores, rows), _, _ = xquad_length.prepare()
    with np.load(xquad_length.CALLS) as saved:
        np.testing.assert_array_equal(rows, saved["rows"])
        forward = rerank(wide, scores, rows, saved["raw"])["forward"]
    return wide, forward, rows


def document_model(arch, seed):
    model = make(arch)
    model.load_state_dict(load_file(RUN / f"document_{arch}_{seed}.safetensors"))
    return model.eval()


def apply(wide, forward, rows, logits):
    n, k = logits.shape
    if n != len(rows) or k != 5 or not np.isfinite(logits).all():
        raise ValueError("Invalid relevance scores")
    idx = np.argsort(-logits, axis=1, kind="stable")
    replace = wide.copy()
    replace[rows, :k] = np.take_along_axis(wide[rows, :k], idx, axis=1)
    call = rows[idx[:, 0] != 0]
    skip = wide.copy()
    skip[call] = forward[call]
    return replace, skip, call


def stats(top, gold):
    m = per_question(top, gold)
    return {**{k: float(v.mean()) for k, v in m.items()}, "correct": int(m["hit1"].sum())}


def summarize(data):
    wide, forward, rows = baseline()
    np.testing.assert_array_equal(data["rows"], rows)
    np.testing.assert_array_equal(data["ids"], wide[rows, :5])
    np.testing.assert_array_equal(data["top"], forward[:, 0])
    with np.load(RUN.parent / "xquad.npz") as x:
        np.testing.assert_array_equal(data["qid"], x["qid"])
        gold = x["gold"]
    out = {
        "n": len(gold),
        "routed": len(rows),
        "pairs": 5 * len(rows),
        "seeds": list(SEEDS),
        "wide": stats(wide, gold),
        "forward": stats(forward, gold),
        "documents": {},
        "reading": {},
    }
    b = per_question(wide, gold)["ndcg10"]
    f = per_question(forward, gold)["ndcg10"]
    for arch in ARCHS:
        z = data["document_" + arch]
        assert z.shape == (len(SEEDS), len(rows), 5)
        replace, skip, call = apply(wide, forward, rows, z.mean(axis=0))
        v = per_question(skip, gold)["ndcg10"]
        miss = (skip[:, 0] != gold) & (forward[:, 0] == gold)
        gain = (skip[:, 0] == gold) & (forward[:, 0] != gold)
        out["documents"][arch] = {
            "replace": stats(replace, gold),
            "replace_hit1_routed": int((replace[rows, 0] == gold[rows]).sum()),
            "early": stats(skip, gold),
            "calls": len(call),
            "saved_calls": len(rows) - len(call),
            "early_vs_forward": paired(v, f, gold),
            "lost_top1": int(miss.sum()),
            "gained_top1": int(gain.sum()),
            "random_expected_ndcg": float(b.mean() + len(call) / len(rows) * (f - b).mean()),
            "early_correct_by_seed": [
                stats(apply(wide, forward, rows, s)[1], gold)["correct"] for s in z
            ],
        }
    for arch in ARCH_READ:
        m = data[arch + "_metrics"]
        assert (
            m.shape == (4, len(gold), 2)
            and np.isfinite(m).all()
            and (m >= 0).all()
            and (m <= 1).all()
        )
        out["reading"][arch] = {
            "em": float(m[-1, :, 0].mean()),
            "f1": float(m[-1, :, 1].mean()),
            "seed_f1": m[:-1, :, 1].mean(1).tolist(),
        }
    out["gdn_f1_minus"] = {
        k: paired(data["gated_deltanet_metrics"][-1, :, 1], data[k + "_metrics"][-1, :, 1], gold)
        for k in ("matched", "linear_attn", "hybrid")
    }
    return out


def weights():
    paths = [
        RUN / f"{prefix}{a}_{seed}.safetensors"
        for seed in SEEDS
        for prefix, archs in (("", ARCH_READ), ("document_", ARCHS))
        for a in archs
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def build_inputs(encoder):
    docs, _, questions, qids = sources()
    wide, forward, rows = baseline()
    pairs = wide[rows, :5].ravel()
    x, bounds = encode(
        encoder, [questions[i] for i in np.repeat(rows, 5)], [docs[j] for j in pairs]
    )
    contexts = [docs[i] for i in forward[:, 0]]
    x_top, spans = encode(encoder, questions, contexts)
    data = {"rows": rows, "ids": wide[rows, :5], "top": forward[:, 0], "qid": np.array(qids)}
    return data, x, bounds, x_top, spans


@torch.inference_mode()
def doc_scores(model, x, valid, device):
    model = model.to(device).eval()
    result = []
    for i in range(0, len(x), BATCH):
        batch = torch.from_numpy(x[i : i + BATCH]).to(device=device, dtype=torch.float32)
        mask = torch.from_numpy(valid[i : i + BATCH]).to(device)
        result.append(relevance(model(batch), mask).cpu().numpy())
    return np.concatenate(result).reshape(-1, 5)


@torch.inference_mode()
def run(device):
    data, x, bounds, x_top, spans = build_inputs(Encoder(device=device))
    for arch in ARCHS:
        data["document_" + arch] = np.stack(
            [
                doc_scores(document_model(arch, seed), x, bounds[:, :, 1] > 0, device)
                for seed in SEEDS
            ]
        )
    info = {"bounds": spans}
    for arch in ARCH_READ:
        logits = [score(load(arch, seed), x_top, info, device) for seed in SEEDS]
        logits.append(np.mean(logits, axis=0))
        data[arch] = np.stack([intervals(t, info) for t in logits])
    # Predictions are complete. Only now open the answer file.
    docs, examples, _ = xquad.corpus()
    np.testing.assert_array_equal(data["qid"], [r["id"] for r in examples])
    passages = [docs[i] for i in data["top"]]
    for arch in ARCH_READ:
        data[arch + "_metrics"] = np.stack([metrics(passages, examples, t) for t in data[arch]])
    np.savez_compressed(RAW, **data)
    report = {**summarize(data), "device": device, "weights": weights()}
    SUMMARY.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def verify(text=False):
    data = dict(np.load(RAW))
    current = summarize(data)
    saved = json.loads(SUMMARY.read_text())
    np.testing.assert_equal(saved, {**current, "device": saved["device"], "weights": weights()})
    if text:
        docs, examples, _ = xquad.corpus()
        np.testing.assert_array_equal(data["qid"], [r["id"] for r in examples])
        passages = [docs[i] for i in data["top"]]
        for arch in ARCH_READ:
            for i, t in enumerate(data[arch]):
                np.testing.assert_array_equal(
                    metrics(passages, examples, t), data[arch + "_metrics"][i]
                )
    return saved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--with-text", action="store_true")
    p.add_argument("--device", default=device_name())
    args = p.parse_args()
    torch.set_num_threads(3)
    d = verify(args.with_text) if args.verify or args.with_text else run(args.device)
    print("BGE", d["wide"], "Qwen", d["forward"])
    for k, m in d["documents"].items():
        print(
            k,
            m["replace"]["ndcg10"],
            m["early"]["ndcg10"],
            m["calls"],
            m["early"]["correct"],
            m["lost_top1"],
            m["gained_top1"],
            m["random_expected_ndcg"],
        )
    print([(k, m["f1"]) for k, m in d["reading"].items()])
    print(d["gdn_f1_minus"])

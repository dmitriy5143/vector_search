"""Frozen extractive reader confidence on each candidate. No XQuAD labels or tuning."""

import argparse
import json

import numpy as np
import torch

from .gdn_eval import RUN, export, frozen, predictions, summarize
from .gdn_xquad import _check, _forward, _tail
from .train import SEEDS, SPAN

RULES = ("reader", "tail", "all")
FEATURES = RUN / "gdn_reading.npz"
RANKS = RUN / "gdn_reading_orders.npz"
REPORT = RUN / "gdn_reading.json"


def confidence(logits, valid):
    """Log of the largest product P(start) P(end) among legal spans."""
    if logits.shape != (*valid.shape, 2) or not valid.any(dim=1).all():
        raise ValueError("Invalid span logits or empty paragraph")
    masked = logits.masked_fill(~valid.unsqueeze(-1), -torch.inf)
    start, end = masked.log_softmax(dim=1).unbind(-1)
    ends = torch.nn.functional.pad(end, (0, SPAN - 1), value=-torch.inf).unfold(1, SPAN, 1)
    return (start + ends.amax(dim=2)).amax(dim=1)


@torch.inference_mode()
def evidence(x, bounds, arch="gated_deltanet", device="cpu"):
    """[3, routed, 5] log-confidence for aligned E5 pairs ordered by BGE."""
    from .train import BATCH, load

    if len(x) % 5 or bounds.shape != (*x.shape[:2], 2):
        raise ValueError("Expected five pairs per question with aligned bounds")
    result = []
    for seed in SEEDS:
        model = load(arch, seed).to(device)
        parts = []
        for i in range(0, len(x), BATCH):
            features = torch.as_tensor(x[i : i + BATCH], device=device, dtype=torch.float32)
            valid = torch.as_tensor(bounds[i : i + BATCH, :, 1] > 0, device=device)
            parts.append(confidence(model(features), valid).cpu().numpy())
        result.append(np.concatenate(parts).reshape(-1, 5))
    return np.stack(result)


def combined(rows, scores, z):
    _check(z, rows)
    b = scores[rows, :5].astype(np.float64)
    if not np.isfinite(b).all():
        raise ValueError("Invalid BGE logits")
    return b + z.mean(0, dtype=np.float64)


def select(rows, scores, z, rule="reader", *, linear=None):
    """Return global selected rows, in routing order."""
    support = combined(rows, scores, z)
    if rule == "reader":
        risk = support[:, 1:].max(1) - support[:, 0]
        return rows[np.sort(np.argsort(-risk, kind="stable")[:61])]
    if rule == "tail":
        _check(linear, rows)
        return rows[(linear.argmax(2) != 0).any(0)]
    if rule == "all":
        return rows
    raise ValueError(f"Unknown policy: {rule}")


def rank(wide, scores, rows, z, raw, rule="reader", *, linear=None):
    used = select(rows, scores, z, rule, linear=linear)
    top = _forward(wide, used, raw)
    return top if rule == "reader" else _tail(wide, top, rows, combined(rows, scores, z))


def compute():
    from scripts.xquad_blind import sources
    from src.experiment.data import download
    from src.experiment.encoder import Encoder

    from .transfer import encode
    from .xquad_route import doc_scores, document_model

    download(("e5",))
    docs, _, questions, ids = sources()
    wide, _, rows, qids, *_ = frozen()
    np.testing.assert_array_equal(qids, ids)
    targets = wide[rows, :5]
    x, bounds = encode(
        Encoder(device="cpu"),
        [questions[i] for i in np.repeat(rows, 5)],
        [docs[i] for i in targets.ravel()],
    )
    data = {"rows": rows, "qid": qids, "ids": targets}
    for model in ("gated_deltanet", "matched"):
        data[model] = evidence(x, bounds, model)
    data["document"] = np.stack(
        [
            doc_scores(document_model("gated_deltanet", seed), x, bounds[:, :, 1] > 0, "cpu")
            for seed in SEEDS
        ]
    )
    return data


def reading_orders():
    wide, scores, rows, qids, raw, keys, linear, *_ = frozen()
    base = predictions()
    result = {"qid": qids, "rows": rows, "keys": keys}
    for control in ("bge", "forward", "linear", "gap_61"):
        result[control] = base[control]
        result[control + "_active"] = base[control + "_active"]
    with np.load(FEATURES) as d:
        np.testing.assert_array_equal(qids, d["qid"])
        np.testing.assert_array_equal(rows, d["rows"])
        np.testing.assert_array_equal(wide[rows, :5], d["ids"])
        for name in ("gated_deltanet", "matched", "document", "none"):
            z = d[name] if name != "none" else np.zeros_like(d["matched"])
            for rule in RULES:
                model = linear if rule == "tail" else None
                used = select(rows, scores, z, rule, linear=model)
                selected = raw[np.isin(rows, used)]
                key = name + "_" + rule
                result[key] = rank(wide, scores, rows, z, selected, rule, linear=model)
                result[key + "_active"] = used
    np.testing.assert_array_equal(result["none_reader"], base["gap_61"])
    np.testing.assert_array_equal(result["none_tail"], base["bge_tail"])
    return result


def run(verify=False, recompute=False):
    if recompute:
        data = compute()
        if verify:
            with np.load(FEATURES) as stored:
                for k, v in data.items():
                    if v.dtype.kind == "f":
                        np.testing.assert_allclose(v, stored[k], atol=2e-5, rtol=0)
                    else:
                        np.testing.assert_array_equal(v, stored[k])
        else:
            np.savez_compressed(FEATURES, **data)
    data = reading_orders()
    if verify:
        with np.load(RANKS) as stored:
            np.testing.assert_equal(set(data), set(stored.files))
            for k, v in data.items():
                np.testing.assert_array_equal(v, stored[k])
    else:
        np.savez_compressed(RANKS, **data)
    contrasts = {
        f"gated_deltanet_{rule}": (
            "linear",
            "forward",
            "bge",
            "gap_61",
            f"none_{rule}",
            f"matched_{rule}",
            f"document_{rule}",
        )
        for rule in RULES
    }
    contrasts["document_tail"] = ("none_tail", "linear")
    result = summarize(data, contrasts=contrasts)
    export(
        data,
        result,
        {"gated_deltanet_reader": "gdn_reader", "document_tail": "gdn_document_tail"},
        verify,
    )
    if verify:
        np.testing.assert_equal(json.loads(REPORT.read_text()), result)
    else:
        REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, x in result["methods"].items():
        print(name, x["calls"], x["input_tokens"], x["correct"], f"{x['metrics']['ndcg10']:.12f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--recompute", action="store_true", help="run E5 and frozen heads on CPU")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.verify, args.recompute)

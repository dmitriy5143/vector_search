"""A separate SberQuAD-trained router for transfer to rus-XQuAD.

SberQuAD validation is training data for this router. No source validation
metrics are reported. See docs/gdn_risk_protocol.md for the fixed design.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .gdn_eval import OUT, RUN, export, frozen, summarize
from .gdn_xquad import _forward, _tail, probabilities

FIT = RUN / "gdn_risk_weights.json"
ORDERS = RUN / "gdn_risk_orders.npz"
REPORT = RUN / "gdn_risk.json"
EXPORTS = {"gdn": "gdn_risk", "bge_only": "gdn_risk_bge_only"}
PROTOCOL = Path("docs/gdn_risk_protocol.md")
METHODS = ("bge_only", "gdn", "mha")
BASE = ["leader", "gap12", "gap23", "mass1"]
EXTRA = ["head_margin_mean", "head_margin_std", "vote_fraction", "head_gap12_mean"]
BUDGET = 61


def features(bge, z=None):
    """Five BGE-sorted logits per row, optionally three aligned document models."""
    bge = np.asarray(bge, dtype=np.float64)
    if bge.ndim != 2 or bge.shape[1] != 5 or not np.isfinite(bge).all() or (np.diff(bge) > 0).any():
        raise ValueError("Expected five descending BGE logits per query")
    first, second, third = bge[:, :3].T
    values = [first, first - second, second - third, probabilities(bge)[:, 0]]
    if z is not None:
        z = np.asarray(z, dtype=np.float64)
        if z.shape != (3, len(bge), 5) or not np.isfinite(z).all():
            raise ValueError("Expected three classifiers aligned with these five candidates")
        margin = z[:, :, 0] - z[:, :, 1:].max(2)
        values.extend(
            [
                margin.mean(0),
                margin.std(0),
                (z.argmax(2) == 0).mean(0),
                (z[:, :, 0] - z[:, :, 1]).mean(0),
            ]
        )
    return np.column_stack(values)


def source():
    """The training side reads only the previously released SberQuAD files."""
    with np.load(OUT / "local_cascade.npz") as pool, np.load(OUT / "retrieval_top10.npz") as ref:
        routed = np.flatnonzero(pool["depth"] > 0)
        b = pool["logits"][routed, :6]
        ids = pool["ids"][routed, :6]
        gold = ref["gold"][routed]
    if not np.isfinite(b).all():
        raise ValueError("Incomplete six-way BGE shortlist")
    order = np.argsort(-b, kind="stable")[:, :5]
    scores = np.take_along_axis(b, order, 1)
    docs = np.take_along_axis(ids, order, 1)
    mask = scores[:, 0] - scores[:, 1] < 3
    labels = (docs[:, 0] != gold)[mask].astype(int)
    scores = scores[mask]
    sets = {"bge_only": features(scores)}
    for method, arch in (("gdn", "gated_deltanet"), ("mha", "full_attn")):
        z = np.load(RUN / f"routed_{arch}.npy")
        np.testing.assert_equal(z.shape, (3, len(routed), 6))
        aligned = np.take_along_axis(z, order[None], axis=2)[:, mask]
        sets[method] = features(scores, aligned)
    return (
        sets,
        labels,
        {
            "dataset": "SberQuAD validation, training only",
            "routed": len(routed),
            "training": len(labels),
            "errors": int(labels.sum()),
            "paragraphs": len(np.unique(gold[mask])),
            "missing_from_five": int((docs[mask] != gold[mask, None]).all(1).sum()),
            "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        },
    )


def fit():
    """Fit once, without any XQuAD inputs or hyperparameter search."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sets, labels, meta = source()
    params = {}
    for method in METHODS:
        scaler = StandardScaler()
        x = scaler.fit_transform(sets[method])
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, tol=1e-9, random_state=2025)
        model.fit(x, labels)
        params[method] = {
            "columns": BASE if method == "bge_only" else BASE + EXTRA,
            "center": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "weights": model.coef_[0].tolist(),
            "bias": float(model.intercept_[0]),
        }
    return {"source": meta, "models": params}


def predict(x, params):
    raw = (x - params["center"]) / params["scale"]
    return expit(raw @ params["weights"] + params["bias"])


def check_fit(fitted):
    """Check stationarity of the source L2 objective without another fitting run."""
    sets, y, meta = source()
    np.testing.assert_equal(fitted["source"], meta)
    for name in METHODS:
        p = fitted["models"][name]
        x = sets[name]
        np.testing.assert_equal(p["columns"], BASE if name == "bge_only" else BASE + EXTRA)
        np.testing.assert_allclose(x.mean(0), p["center"], atol=1e-12)
        np.testing.assert_allclose(x.std(0), p["scale"], atol=1e-12)
        residual = predict(x, p) - y
        grad = ((x - p["center"]) / p["scale"]).T @ residual + p["weights"]
        np.testing.assert_allclose(np.r_[grad, residual.sum()] / len(y), 0, atol=1e-6)


def _select(rows, scores, risk):
    gap = scores[rows, 0] - scores[rows, 1]
    selected = np.lexsort((gap, -risk))[:BUDGET]
    return rows[np.sort(selected)]


def active(rows, scores, z, method="gdn"):
    """Batched selection. No Qwen scores or correctness labels required."""
    if method not in METHODS or (z is None) != (method == "bge_only"):
        raise ValueError("Supply the classifiers corresponding to the chosen scoring rule")
    p = json.loads(FIT.read_text())["models"][method]
    return _select(rows, scores, predict(features(scores[rows, :5], z), p))


def finish(wide, used, raw):
    """Use only the Qwen winner and leave all other BGE ranks in relative order."""
    return _tail(wide, _forward(wide, used, raw), used, np.zeros((len(used), 5)))


def rankings(fitted):
    wide, scores, rows, qids, raw, keys, linear, gdn, mha = frozen()
    data = {"qid": qids, "rows": rows, "keys": keys, "bge": wide, "bge_active": rows[:0]}
    selected = {
        "gap": _select(rows, scores, np.zeros(len(rows))),
        "linear": rows[(linear.argmax(2) != 0).any(0)],
    }
    for name, z in (("gdn", gdn), ("mha", mha), ("bge_only", None)):
        risk = predict(features(scores[rows, :5], z), fitted["models"][name])
        data[name + "_probability"] = risk
        selected[name] = _select(rows, scores, risk)
    for key, chosen in selected.items():
        np.testing.assert_equal(len(chosen), BUDGET)
        data[key + "_active"] = chosen
        data[key] = finish(wide, chosen, raw[np.isin(rows, chosen)])
    return data


def evaluate(data):
    from sklearn.metrics import roc_auc_score

    from src.experiment.metrics import paired

    controls = ("bge_only", "mha", "gap", "linear", "bge")
    result = summarize(data, contrasts={"gdn": controls})
    with np.load(OUT / "xquad.npz") as ref:
        gold = ref["gold"]
    rows = data["rows"]
    error = data["bge"][:, 0] != gold
    y = error[rows]
    result["routed"] = len(rows)
    result["errors_routed"] = int(y.sum())
    for name, report in result["methods"].items():
        use = data[name + "_active"]
        report["errors_selected"] = int(error[use].sum())
        if name in METHODS:
            probability = data[name + "_probability"]
            report["auc"] = float(roc_auc_score(y, probability))
            report["brier"] = float(np.square(probability - y).mean())
    for other in controls:
        result["comparisons"]["gdn"][other]["hit1_paragraph"] = paired(
            data["gdn"][:, 0] == gold, data[other][:, 0] == gold, gold
        )
    return result


def run(verify=False):
    if verify:
        fitted = json.loads(FIT.read_text())
    else:
        fitted = fit()
        FIT.write_text(json.dumps(fitted, indent=2, allow_nan=False) + "\n")
    check_fit(fitted)
    data = rankings(fitted)
    if verify:
        with np.load(ORDERS) as saved:
            np.testing.assert_equal(set(data), set(saved.files))
            for key, values in data.items():
                if key.endswith("_probability"):
                    np.testing.assert_allclose(values, saved[key], rtol=0, atol=1e-12)
                else:
                    np.testing.assert_array_equal(values, saved[key])
    else:
        np.savez_compressed(ORDERS, **data)
    result = evaluate(data)
    result["source"] = fitted["source"]
    export(data, result, EXPORTS, verify)
    if verify:
        recorded = json.loads(REPORT.read_text())
        for method in METHODS:
            np.testing.assert_allclose(
                result["methods"][method].pop("brier"),
                recorded["methods"][method].pop("brier"),
                rtol=0,
                atol=1e-12,
            )
        np.testing.assert_equal(recorded, result)
    else:
        REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("BGE errors in shortlist:", result["errors_routed"])
    for k, m in result["methods"].items():
        print(
            k,
            m["calls"],
            m["input_tokens"],
            m["errors_selected"],
            m["correct"],
            m["metrics"]["ndcg10"],
            m.get("auc"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--verify", action="store_true", help="verify the archived model without refitting"
    )
    run(p.parse_args().verify)

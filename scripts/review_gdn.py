"""Independent, offline reconstruction of the rus-XQuAD GDN experiments.

Run from repository root with python -m scripts.review_gdn --verify.
No ranker imports, inference server or downloads. Optional --weights runs the
frozen E5 encoder and document models only, on CPU, with locally cached files.
"""

import argparse
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

P = Path("results")
R = P / "effdl"
DATA = Path(".cache/rus-xquad")
TARGET = R / "review_gdn.json"
PIN = {
    "corpus.jsonl": "dfad07fa234ade2cf53ed315756ba561250dc752e87178a88005e4edb7482cc5",
    "queries.jsonl": "71287692e0ef160e620ce085e7ba2cad5f626ca9076cfc948fbe7786a9dcbedf",
    "dev.tsv": "2ba01bfb909a4549171d6c086c1afea5a1edc154b67c0dd7bdcc99e8cbe537da",
}
ARCHS = ("gated_deltanet", "linear_attn", "full_attn")
SEEDS = (42, 43, 44)
equal = np.testing.assert_array_equal


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def assets(prefix):
    lines = Path("src/experiment/assets.sha256").read_text().splitlines()
    selected = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    targets = {name: sha for sha, name in selected if name.startswith(prefix)}
    check(targets, f"No pinned assets for {prefix}")
    for name, sha in targets.items():
        equal(digest(Path(".cache") / name), sha)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def external(file):
    path = DATA / file
    check(digest(path) == PIN[file], f"SHA-256 mismatch: {file}")
    return path.read_text(encoding="utf-8").splitlines()


def texts():
    def records(name):
        return [(x["_id"], x["text"]) for x in map(json.loads, external(name))]

    qs = records("queries.jsonl")
    docs = sorted(records("corpus.jsonl"), key=lambda item: item[1])
    qids, questions = zip(*qs)
    ids, paragraphs = zip(*docs)
    equal(ids, read(P / "xquad_document_ids.json"))
    equal([len(set(qids)), len(qids), len(set(ids)), len(set(paragraphs))], [1190, 1190, 240, 240])
    return qids, questions, ids, paragraphs


def qrels(lines, qids, ids):
    mapping = {}
    ix = {key: i for i, key in enumerate(ids)}
    header, *body = csv.reader(lines, delimiter="\t")
    equal(header, ["query-id", "corpus-id", "score"])
    for q, d, score in body:
        check(q not in mapping and d in ix and score == "1", "Expected one positive per query")
        mapping[q] = ix[d]
    check(set(qids) == set(mapping) and len(mapping) == len(qids), "Incorrect query universe")
    return np.array([mapping[q] for q in qids])


def weights_cpu():
    import torch
    from safetensors.torch import load_file

    from src.effdl.features import inputs
    from src.effdl.model import build_model
    from src.experiment.encoder import Encoder

    assets("e5/")
    torch.set_num_threads(3)
    qids, questions, _, docs = texts()
    with np.load(R / "xquad_route.npz") as route, torch.inference_mode():
        equal(qids, route["qid"])
        pairs = [
            (questions[i], docs[d])
            for i, row in zip(route["rows"], route["ids"], strict=True)
            for d in row
        ]
        x = np.empty((len(pairs), 128, 392), np.float16)
        mask = np.empty(x.shape[:2], bool)
        encoder = Encoder("cpu")
        order = sorted(range(len(x)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1][:1024]))
        for offset in range(0, len(order), 48):
            take = order[offset : offset + 48]
            qs, ds = zip(*(pairs[i] for i in take))
            values, bounds = inputs(encoder, list(qs), list(ds), 128)
            x[take] = values
            mask[take] = bounds[:, :, 1] > 0
        check(mask.any(axis=1).all(), "Missing E5 tokens")
        errors = {}
        for arch in ARCHS:
            errors[arch] = []
            states = []
            for idx, seed in enumerate(SEEDS):
                model = build_model(arch, x.shape[-1]).cpu().eval()
                model.load_state_dict(
                    load_file(R / f"document_{arch}_{seed}.safetensors", device="cpu")
                )
                # Independent log-mean-exp over valid tokens of the channel difference.
                logits = torch.cat(
                    [model(b) for b in torch.from_numpy(x).float().split(64)]
                ).double()
                z = (logits[..., 0] - logits[..., 1]).masked_fill(
                    ~torch.from_numpy(mask), -torch.inf
                )
                pooled = z.logsumexp(1).numpy() - np.log(mask.sum(1))
                saved = route["document_" + arch].reshape(3, -1)
                delta = np.abs(saved - pooled).max(1)
                check(
                    delta.argmin() == idx and delta[idx] < 0.03,
                    f"Bad checkpoint / alignment: {arch}, {seed}: {delta}",
                )
                errors[arch].append(float(delta[idx]))
                states.append(pooled.reshape(-1, 5))
            if arch == "gated_deltanet":
                with np.load(R / "gdn_reading.npz") as reading:
                    delta = np.abs(np.array(states) - reading["document"]).max()
                    errors["gdn_cpu"] = float(delta)
                    check(delta < 2e-5, f"Mismatch vs CPU archive: {delta}")
            if arch == "linear_attn":
                equal(
                    (np.argmax(states, axis=2) != 0).any(0),
                    (route["document_linear_attn"].argmax(2) != 0).any(0),
                )
        return errors


def load(path, *keys):
    with np.load(path, allow_pickle=False) as data:
        return [data[key] for key in keys]


def historical(qids):
    ids, logits, seen = load(P / "xquad_stage.npz", "ids", "logits", "qids")
    equal(qids, seen)
    sims, lite = load(P / "xquad_lite.npz", "sims", "logits")
    lengths, long = load(P / "xquad_length.npz", "length", "scores")
    selected = np.zeros_like(lengths, dtype=bool)
    alt = (-sims).argsort(axis=1, kind="stable")[:, : lite.shape[1]]
    for indices, x in [(ids, logits), (alt, lite)]:
        i, j = np.where(np.isfinite(x))
        selected[i, indices[i, j]] = True
    replacements = selected & (lengths > 512)
    equal(replacements.sum(), len(long))
    new = np.full_like(lengths, np.nan, dtype=float)
    new[replacements] = long
    i, j = np.where(np.isfinite(logits))
    ext = new[i, ids[i, j]]
    logits[i, j] = np.where(np.isnan(ext), logits[i, j], ext)
    order = (-logits).argsort(axis=1, kind="stable")[:, :10]
    base = np.take_along_axis(ids, order, 1)
    b = np.take_along_axis(logits, order, 1)
    check(np.isfinite(b).all(), "Missing BGE score")
    rows = np.flatnonzero(b[:, 0] - b[:, 1] < 3)
    equal(len(rows), 93)
    return base, b, rows


def prompt_keys(questions, docs, groups, path):
    # Parse a string literal, never run project inference or ranking code.
    nodes = ast.parse(Path(path).read_text()).body
    system = next(
        ast.literal_eval(n.value)
        for n in nodes
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "SYSTEM"
    )
    keys = []
    for i, *indices in groups:
        q = questions[i]
        for order in (indices, indices[::-1]):
            entries = "\n\n".join(f"[{n}] {docs[d]}" for n, d in enumerate(order, 1))
            end = f"Вопрос: {q}\nНомер исходного абзаца:"
            extra = {}
            if len(indices) == 2:
                end = f"Исходный вопрос: {q}\nНомер источника:"
                extra["cache_prompt"] = False
            payload = dict(
                model="qwen3.6-27b",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"Вопрос: {q}\n\n{entries}\n\n{end}"},
                ],
                chat_template_kwargs={"enable_thinking": False},
                temperature=0,
                seed=2025,
                max_tokens=1,
                logprobs=True,
                top_logprobs=100,
                **extra,
            )
            keys.append(
                hashlib.sha256(
                    json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
                ).hexdigest()
            )
    return keys


def historical_llm(questions, docs, rows, base):
    keys, raw, seen = load(P / "xquad_length_llm.npz", "keys", "raw", "rows")
    equal(rows, seen)
    equal(
        keys,
        prompt_keys(
            questions,
            docs,
            np.column_stack([rows, base[rows, :5]]),
            "src/experiment/xquad_listwise.py",
        ),
    )
    prices = read(R / "gdn_prompt_costs.json")
    for path in (P / "xquad_listwise.npz", R / "linear_live.npz"):
        for key, cost in zip(*load(path, "keys", "tokens"), strict=True):
            equal(prices.setdefault(key, int(cost)), cost)
    return raw[:, 0], np.array([prices[key] for key in keys[::2]])


def softmax(x):
    x = np.asarray(x, float)
    check(np.isfinite(x).all(), "Non-finite score")
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def risk_matrix(b, z):
    a, c, d = b[:, :3].astype(float).T
    values = [a, a - c, c - d, softmax(b)[:, 0]]
    if z is not None:
        z = np.asarray(z, float)
        m = z[:, :, 0] - np.max(z[:, :, 1:], axis=-1)
        values.extend(
            [m.mean(0), m.std(0), (np.argmax(z, 2) == 0).mean(0), (z[:, :, 0] - z[:, :, 1]).mean(0)]
        )
    return np.column_stack(values)


def source_fit(fit):
    # Refit on SberQuAD validation alone. No target features or labels in this step.
    from sklearn.linear_model import LogisticRegression

    depth, ids, b = load(P / "local_cascade.npz", "depth", "ids", "logits")
    (labels,) = load(P / "retrieval_top10.npz", "gold")
    routed = depth > 0
    values = b[routed, :6]
    order = (-values).argsort(axis=1, kind="stable")[:, :5]
    scores = np.take_along_axis(values, order, 1)
    valid = scores[:, 0] - scores[:, 1] < 3
    first = np.take_along_axis(ids[routed, :6], order, 1)[:, 0]
    y = (first != labels[routed])[valid].astype(int)
    equal([routed.sum(), len(y), y.sum()], [1295, 445, 155])
    equal(digest(Path("docs/gdn_risk_protocol.md")), fit["source"]["protocol_sha256"])
    for name, arch in [("bge_only", None), ("gdn", "gated_deltanet"), ("mha", "full_attn")]:
        z = None
        if arch:
            raw = np.load(R / f"routed_{arch}.npy")
            z = np.take_along_axis(raw, order[None], axis=2)[:, valid, :]
        x = risk_matrix(scores[valid], z)
        params = fit["models"][name]
        columns = ["leader", "gap12", "gap23", "mass1"]
        if arch:
            columns += ["head_margin_mean", "head_margin_std", "vote_fraction", "head_gap12_mean"]
        equal(params["columns"], columns)
        mu, sd = x.mean(0), x.std(0)
        np.testing.assert_allclose(mu, params["center"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(sd, params["scale"], atol=1e-12, rtol=0)
        model = LogisticRegression(C=1.0, max_iter=500, tol=1e-9, solver="lbfgs")
        model.fit((x - mu) / sd, y)
        np.testing.assert_allclose(
            np.r_[model.intercept_, model.coef_[0]],
            np.r_[params["bias"], params["weights"]],
            atol=2e-6,
            rtol=0,
        )
    return {"training": len(y), "errors": int(y.sum()), "routed": int(routed.sum())}


def risk(b, z, params, n=61):
    x = risk_matrix(b, z)
    logit = ((x - params["center"]) / params["scale"]) @ params["weights"] + params["bias"]
    p = 1 / (1 + np.exp(-logit))
    indices = sorted(range(len(b)), key=lambda i: (-p[i], b[i, 0] - b[i, 1]))
    return np.sort(indices[:n]), p


def reassemble(base, rows, chosen, raw, tail=None):
    """Promote a winner only on chosen rows. Reorder slots 2-5 on all routed rows."""
    equal(raw.shape, (len(rows), 5))
    check(np.isfinite(raw[chosen]).all(), "Missing Qwen score")
    out = base.copy()
    winners = np.zeros(len(rows), int)
    winners[chosen] = np.argmax(raw[chosen], axis=1)
    for k, i in enumerate(rows):
        rest = [j for j in range(5) if j != winners[k]]
        if tail is not None:
            rest.sort(key=lambda j: -tail[k, j])
        out[i, :5] = base[i, [winners[k], *rest]]
    return out


def propose(base, b, rows, start, z, n=16):
    support = softmax(b[rows, :5])
    if z is not None:
        support += softmax(z).mean(0)
    offers = []
    for i, score in zip(rows, support, strict=True):
        candidates = base[i, :5].tolist()
        leader = start[i, 0]
        col = candidates.index(leader)
        alt = max((j for j in range(5) if j != col), key=score.__getitem__)
        offers.append((score[alt] - score[col], (int(i), int(leader), int(candidates[alt]))))
    offers.sort(key=lambda item: -item[0])
    return [proposal for _, proposal in offers[:n]]


def pair_votes(raw):
    check(raw.shape[1:] == (2, 2) and np.isfinite(raw).all(), "Invalid pair scores")
    # Positive margins always favor the challenger, independently of prompt position.
    delta = (raw[:, :, 1] - raw[:, :, 0]) * [1, -1]
    return (delta > 0).all(1), (delta < 0).all(1), (delta == 0).any(1)


def trec(lines, qids, ids, expected, tag):
    """Match both explicit TREC ranks and score order, including all negatives."""
    equal(expected.shape, (len(qids), 10))
    seen = set()
    for n, line in enumerate(lines, 1):
        q, unused, d, r, s, name = line.split()
        i, j = divmod(n - 1, 10)
        check(
            i < len(qids) and q == qids[i] and unused == "Q0" and name == tag, "Unexpected TREC row"
        )
        check(int(r) == j + 1 and float(s) == 10 - j, "Unexpected TREC rank or score")
        check((q, d) not in seen and d == ids[expected[i, j]], "Duplicate or incorrect document")
        seen.add((q, d))
    check(len(seen) == expected.size, "Incomplete TREC")


def ranks(order, gold):
    matches = order == gold[:, None]
    return np.where(matches.any(1), matches.argmax(1) + 1, 0)


def dcg(r):
    return np.where(r > 0, 1 / np.log2(1 + np.maximum(r, 1)), 0.0)


def stats(r):
    return {
        "correct": int((r == 1).sum()),
        "hit1": float((r == 1).mean()),
        "hit5": float(((r > 0) & (r <= 5)).mean()),
        "hit10": float((r > 0).mean()),
        "mrr10": float(np.mean((r > 0) / np.maximum(r, 1))),
        "ndcg10": float(dcg(r).mean()),
        "counts_by_rank_0_missing": np.bincount(r, minlength=11).tolist(),
    }


def contrast(new, old, gold, qids):
    a, b = ranks(new, gold), ranks(old, gold)
    return {
        "changed_lists": int((new != old).any(1).sum()),
        "changed_positions": int((new != old).sum()),
        "changed_first": int((new[:, 0] != old[:, 0]).sum()),
        "corrected": int(((a == 1) & (b != 1)).sum()),
        "broken": int(((a != 1) & (b == 1)).sum()),
        "delta_ndcg10": float((dcg(a) - dcg(b)).mean()),
        "changed_gold_rank": {qids[i]: [int(b[i]), int(a[i])] for i in np.flatnonzero(a != b)},
    }


def ceiling(r, rows, qids):
    fixed = np.where(r == 1, 1, 2)
    legal = r.copy()
    mask = np.zeros(len(r), bool)
    mask[rows] = True
    improve = mask & (r > 2) & (r <= 5)
    legal[improve] = 2
    return {
        "fixed_winner": float(dcg(fixed).mean()),
        "tail_only": float(dcg(legal).mean()),
        "tail_delta": float((dcg(legal) - dcg(r)).mean()),
        "eligible": [qids[i] for i in np.flatnonzero(improve)],
    }


def apply_pairs(base, rows, start, groups, questions, docs):
    keys, pairs, raw, observed, tokens = load(
        R / "gdn_pairs.npz", "keys", "pairs", "raw", "observed", "tokens"
    )
    all_pairs = sorted(set(groups["gdn"]) | set(groups["bge"]))
    equal(all_pairs, pairs)
    equal(keys, prompt_keys(questions, docs, all_pairs, "src/effdl/gdn_pairs.py"))
    equal(len(set(keys)), 2 * len(pairs))
    equal(raw.shape, (len(pairs), 2, 2))
    equal(observed.shape, raw.shape)
    equal(tokens.shape, raw.shape[:2])
    check(observed.any(2).all() and (tokens > 0).all(), "Missing pair logprobs or token count")
    votes, keep, tie = pair_votes(raw)
    orders = {}
    evidence = {}
    for name, group in groups.items():
        ix = [all_pairs.index(t) for t in group]
        order = start.copy()
        for i in ix:
            q, old, new = pairs[i]
            check(
                q in rows and old == start[q, 0] and new in base[q, :5] and new != old, "Bad pair"
            )
            if votes[i]:
                order[q, :5] = [new] + [d for d in base[q, :5] if d != new]
        orders[name] = order
        evidence[name] = {
            "added_tokens": int(tokens[ix].sum()),
            "retained_both": int(keep[ix].sum()),
            "switched_both": int(votes[ix].sum()),
            "disagree_or_tie": int((~(votes | keep)[ix]).sum()),
            "ties": int(tie[ix].sum()),
        }
    return orders, {
        "shared_pairs": len(set(groups["gdn"]) & set(groups["bge"])),
        "distinct_pair_calls": len(keys),
        "pair_tokens": int(tokens.sum()),
        "missing_digits": int((~observed).sum()),
        "methods": evidence,
    }


def overlap(questions, docs):
    """Optional exact, normalized text overlap. Does not detect shared topics or pretraining."""
    import unicodedata

    import pyarrow.parquet as pq

    def norm(s):
        return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

    out = {}
    for split in ("train", "validation"):
        key = f"sberquad/{split}.parquet"
        assets(key)
        path = Path(".cache") / key
        table = pq.read_table(path, columns=["question", "context"])
        out[split] = {
            name: len(set(map(norm, collection)) & set(map(norm, table[name].to_pylist())))
            for name, collection in [("question", questions), ("context", docs)]
        }
    return out


def reconstruct(qids, questions, docs):
    fit = read(R / "gdn_risk_weights.json")
    proof = {"source": source_fit(fit)}
    hashes = read(R / "xquad_route.json")["weights"]
    proof["checkpoints"] = {}
    for arch in ARCHS:
        for seed in SEEDS:
            name = f"document_{arch}_{seed}.safetensors"
            equal(hashes[name], digest(R / name))
            proof["checkpoints"][name] = hashes[name]
    base, s, rows = historical(qids)
    raw, cost = historical_llm(questions, docs, rows, base)
    route, reading, tail, risk_archive = [
        R / (name + ".npz")
        for name in ("xquad_route", "gdn_reading", "gdn_reading_orders", "gdn_risk_orders")
    ]
    for path in (route, reading, tail, risk_archive):
        seen, sub = load(path, "qid", "rows")
        equal(seen, qids)
        equal(sub, rows)
    for path in (route, reading):
        equal(load(path, "ids")[0], base[rows, :5])
    gdn, linear, mha = load(route, *["document_" + arch for arch in ARCHS])
    doc, span, matched = load(reading, "document", "gated_deltanet", "matched")
    for a in (doc, span, matched, gdn, linear, mha):
        equal(a.shape, (3, len(rows), 5))
        check(np.isfinite(a).all(), "Invalid document scores")
    use = np.flatnonzero((linear.argmax(2) != 0).any(0))
    equal(rows[use], load(R / "linear_live.npz", "active")[0])
    equal(len(use), 61)
    equal(load(R / "linear_live.npz", "z")[0], linear)
    b = s[rows, :5].astype(float)
    orders = {"bge": base}
    calls = {"bge": []}
    references = {}
    for name, z in [
        ("none", np.zeros_like(doc)),
        ("document", doc),
        ("matched", matched),
        ("gated_deltanet", span),
        ("mps_document", gdn),
        ("full_attn_document", mha),
        ("negated", -doc),
        ("reversed_columns", doc[:, :, ::-1]),
    ]:
        key = name + "_tail"
        orders[key] = reassemble(base, rows, use, raw, b + z.mean(0, dtype=float))
        calls[key] = use
        if name in {"none", "document", "matched", "gated_deltanet"}:
            saved, called = load(tail, key, key + "_active")
            equal(saved, orders[key])
            equal(called, rows[use])
            references[key] = ("gdn_reading", key)
    equal(orders["none_tail"], reassemble(base, rows, use, raw))
    equal(orders["none_tail"], load(R / "gdn_orders.npz", "bge_tail")[0])
    equal(orders["document_tail"][:, 0], orders["none_tail"][:, 0])
    equal(orders["document_tail"][:, 5:], base[:, 5:])
    equal(
        orders["document_tail"][np.setdiff1d(np.arange(len(base)), rows)],
        base[np.setdiff1d(np.arange(len(base)), rows)],
    )
    probabilities = {}
    for name, z in [("bge_only", None), ("gdn", gdn), ("mha", mha)]:
        key = name + "_risk"
        sub, prob = risk(b, z, fit["models"][name])
        saved, called, p = load(risk_archive, name, name + "_active", name + "_probability")
        np.testing.assert_allclose(p, prob, atol=1e-12, rtol=0)
        probabilities[key] = prob
        equal(rows[sub], called)
        calls[key] = sub
        orders[key] = reassemble(base, rows, sub, raw)
        equal(orders[key], saved)
        references[key] = ("gdn_risk", name)
    simple = np.sort(np.argsort(softmax(b)[:, 0], kind="stable")[:61])

    def direct(sub):
        top = base.copy()
        margin = raw[sub] - raw[sub].max(1, keepdims=True)
        perm = np.argsort(-np.maximum(margin, -12), axis=1, kind="stable")
        top[rows[sub], :5] = np.take_along_axis(base[rows[sub], :5], perm, axis=1)
        return top

    orders["linear"] = direct(use)
    calls["linear"] = use
    equal(load(tail, "linear")[0], orders["linear"])
    references["linear"] = ("gdn_reading", "linear")
    orders["legacy_mass"] = direct(simple)
    orders["mass_bge_tail"] = reassemble(base, rows, simple, raw)
    calls["mass_bge_tail"] = simple
    calls["legacy_mass"] = simple
    equal(orders["legacy_mass"], load(R / "gdn_orders.npz", "bge_risk")[0])
    references["legacy_mass"] = ("gdn_xquad", "bge_risk")
    references["bge"] = ("gdn_reading", "bge")

    # Independent repeat of BGE and Qwen. No order or score borrowed from a previous policy.
    prefix, fresh, active, seen = load(R / "prefix_1190.npz", "top", "scores", "rows", "qids")
    for observed, expected in [(prefix, base), (fresh, s), (active, rows), (seen, qids)]:
        equal(observed, expected)
    logits, tokens, active = load(R / "baseline_1190.npz", "raw", "tokens", "active")
    equal(active, rows)
    equal(tokens, cost)
    equal(logits.argmax(1), raw.argmax(1))
    proof["max_abs"] = {
        "qwen_rerun": float(np.abs(raw - logits).max()),
        "gdn_cpu_mps": float(np.abs(gdn - doc).max()),
    }
    sub, _ = risk(fresh[rows, :5], None, fit["models"]["bge_only"])
    start = reassemble(prefix, rows, sub, logits)
    equal(start, orders["bge_only_risk"])
    (compact,) = load(R / "compact_1190.npz", "gdn")
    np.testing.assert_allclose(compact, gdn, atol=2e-5, rtol=0)
    proof["max_abs"]["compact_mps"] = float(np.abs(compact - gdn).max())
    groups = {
        k: propose(prefix, fresh, rows, start, z) for k, z in [("gdn", compact), ("bge", None)]
    }
    equal(groups["gdn"], propose(prefix, fresh, rows, start, gdn))
    pair_orders, proof["pairs"] = apply_pairs(prefix, rows, start, groups, questions, docs)
    for name, result in pair_orders.items():
        orders[name + "_pairs"] = result
        calls[name + "_pairs"] = sub
        references[name + "_pairs"] = ("gdn_pairs", name)
    return orders, rows, calls, cost, references, groups, probabilities, proof


def audit():
    qids, qs, ids, docs = texts()
    orders, rows, calls, cost, references, groups, probabilities, proof = reconstruct(
        qids, qs, docs
    )
    exports = {
        "document_tail": "gdn_document_tail",
        "none_tail": "gdn_bge_tail",
        "gdn_risk": "gdn_risk",
        "bge_only_risk": "gdn_risk_bge_only",
        "gdn_pairs": "gdn_pairs",
        "bge_pairs": "bge_pairs",
    }
    proof["trec"] = {}
    for method, tag in exports.items():
        path = R / (tag + ".trec.gz")
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            trec(lines, qids, ids, orders[method], tag)
        proof["trec"][tag] = digest(path)

    # Target judgments enter for the first time here, after all rankings and TREC checks.
    gold = qrels(external("dev.tsv"), qids, ids)
    local, local_ids = load(P / "xquad.npz", "gold", "qid")
    equal(qids, local_ids)
    equal(gold, local)
    summary = {
        "queries": len(qids),
        "distinct_questions": len(set(qs)),
        "documents": len(ids),
        "qrels": len(gold),
        "positive_documents": len(set(gold)),
        "articles": len({d.rsplit("/", 1)[0] for d in ids}),
        "ambiguous": len(rows),
    }
    results = {}
    bge_wrong = orders["bge"][rows, 0] != gold[rows]
    pair_report = read(R / "gdn_pairs.json")
    equal(proof["pairs"]["distinct_pair_calls"], pair_report["unique_calls"])
    equal(sum(cost[calls["bge_only_risk"]]), pair_report["start_tokens"])
    for key, order in orders.items():
        result = stats(ranks(order, gold))
        chosen = calls[key]
        result.update(calls=len(chosen), input_tokens=int(cost[chosen].sum()))
        if key in probabilities:
            p = probabilities[key]
            diffs = p[bge_wrong, None] - p[~bge_wrong]
            result["errors_selected"] = int(bge_wrong[chosen].sum())
            result["auc"] = round(float(((diffs > 0) + 0.5 * (diffs == 0)).mean()), 14)
            result["brier"] = round(float(np.square(p - bge_wrong).mean()), 14)
        if key.endswith("_pairs"):
            name = key.split("_")[0]
            info = proof["pairs"]["methods"][name]
            result["calls"] += 2 * len(groups[name])
            result["input_tokens"] += info["added_tokens"]
            errors = [d for d in groups[name] if gold[d[0]] != d[1]]
            info.update(
                wrong_leaders=len(errors),
                gold_challengers=sum(int(gold[i] == alt) for i, _, alt in errors),
            )
            equal(info["switched_both"], pair_report["methods"][name]["changes"])
        if key in references:
            filename, method = references[key]
            reported = read(R / (filename + ".json"))["methods"][method]
            fields = reported.get("metrics", reported)
            for metric in ("hit1", "hit5", "hit10", "mrr10", "ndcg10", "auc", "brier"):
                if metric in result:
                    np.testing.assert_allclose(
                        result[metric], fields.get(metric, reported.get(metric)), rtol=0, atol=1e-12
                    )
            for field in ("correct", "calls", "errors_selected"):
                if field in result:
                    equal(result[field], reported[field])
            equal(result["input_tokens"], reported.get("input_tokens", reported.get("tokens")))
        results[key] = result
    comparisons = {}
    for key, control in [
        ("document_tail", "linear"),
        ("none_tail", "linear"),
        ("document_tail", "none_tail"),
        ("document_tail", "bge"),
        ("document_tail", "bge_only_risk"),
        ("gdn_risk", "bge_only_risk"),
        ("bge_only_risk", "bge"),
        ("gdn_pairs", "bge_only_risk"),
        ("bge_pairs", "bge_only_risk"),
        ("bge_only_risk", "mass_bge_tail"),
        ("mass_bge_tail", "legacy_mass"),
        *[
            (name + "_tail", "document_tail")
            for name in (
                "negated",
                "matched",
                "gated_deltanet",
                "reversed_columns",
                "full_attn_document",
                "mps_document",
            )
        ],
    ]:
        diff = contrast(orders[key], orders[control], gold, qids)
        diff["shared_listwise_calls"] = len(set(calls[key]) & set(calls[control]))
        comparisons[key + "_vs_" + control] = diff
    changed = (orders["none_tail"] != orders["document_tail"]).any(1)
    proof["changes_in_called"] = int(changed[rows[calls["document_tail"]]].sum())
    proof["changes_on_wrong_leader"] = int(
        (changed & (orders["document_tail"][:, 0] != gold)).sum()
    )
    proof["bge_wrong_within_93"] = int(bge_wrong.sum())
    proof["duplicate_text_groups_inconsistent_gold"] = sum(
        len({gold[i] for i, q in enumerate(qs) if q == text}) > 1
        for text in set(qs)
        if qs.count(text) > 1
    )
    proof["pairs"]["distinct_calls_with_listwise"] = proof["pairs"]["distinct_pair_calls"] + len(
        calls["bge_only_risk"]
    )
    proof["pairs"]["tokens_with_listwise"] = (
        proof["pairs"]["pair_tokens"] + results["bge_only_risk"]["input_tokens"]
    )
    return {
        "pinned_sha256": PIN,
        "denominators": summary,
        "checks": proof,
        "methods": results,
        "comparisons": comparisons,
        "ceiling": ceiling(ranks(orders["document_tail"], gold), rows, qids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--write", action="store_true")
    parser.add_argument(
        "--weights", action="store_true", help="Recompute all nine frozen classifier outputs on CPU"
    )
    parser.add_argument(
        "--overlap", action="store_true", help="Requires local SberQuAD train and validation files"
    )
    args = parser.parse_args()
    out = audit()
    if args.verify:
        np.testing.assert_equal(out, read(TARGET))
    if args.write:
        TARGET.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("denominators", "ceiling")}, indent=2))
    if args.weights:
        print("CPU max abs", weights_cpu())
    if args.overlap:
        _, qs, _, docs = texts()
        print("SberQuAD intersections", overlap(qs, docs))


if __name__ == "__main__":
    main()

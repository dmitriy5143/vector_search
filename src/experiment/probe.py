"""Small, fixed diagnostic set of new questions. Never used for fitting or selection."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from .data import canonical, partition, rows
from .evaluate import OUT, write
from .metrics import paired, qa_metrics
from .qa_cache import predict, sample
from .reader import QwenReader

LABELS = Path("data/questions64.jsonl")
METHODS = ("legacy", "stem", "e5", "rrf", "blend", "linear", "adaptive", "agent")


def source_ids(gold):
    pool = sorted(set(gold) - set(gold[sample(len(gold))]))
    return np.random.default_rng(94562).choice(pool, size=64, replace=False)


def labels(docs=None):
    records = [json.loads(line) for line in LABELS.read_text().splitlines()]
    assert len(records) == len({canonical(x["question"]) for x in records}) == 64
    gold = np.load(OUT / "retrieval_top10.npz")["gold"]
    np.testing.assert_array_equal([x["doc"] for x in records], source_ids(gold))
    if docs is not None:
        known = {
            canonical(x["question"])
            for split in ("train", "validation", "test")
            for x in rows(split)
        }
        for x in records:
            assert canonical(x["question"]) not in known
            s = x["start"]
            d = docs[x["doc"]]
            assert 0 <= s < s + x["length"] <= len(d)
            assert d.count(d[s : s + x["length"]]) == 1
            assert sha256(d.encode()).hexdigest() == x["sha256"]
    return records


class CachedReader(QwenReader):
    def extract(self, question, context):
        return predict(question, context)["answer"]


def run():
    from src.reranker.linear import LinearReranker

    from .agent import TopicAgent
    from .ask import AdaptiveSearch
    from .choice import check_selected
    from .encoder import Encoder
    from .legacy import fuse, infer, old_sparse
    from .retrieval import HybridIndex
    from .select_reader import check_model

    reader = CachedReader()
    check_selected(reader.model)
    check_model(reader)
    docs, _, _ = partition("validation")
    records = labels(docs)
    questions = [x["question"] for x in records]
    index = HybridIndex(docs, Encoder())
    adaptive = AdaptiveSearch(docs, supervised=True, index=index)
    agent = TopicAgent(index, reader)
    vec = infer(docs + questions, "dense", index.encoder.device)
    mat = vec[len(docs) :] @ vec[: len(docs)].T
    ranks, bm, cos = next(index.batches(questions))
    ranks["legacy"] = fuse(mat, old_sparse(docs, questions))
    # HybridIndex and the adaptive branch use different internal passage orders.
    ranks["linear"] = LinearReranker(docs).rank(questions, ranks["rrf"], bm, cos)
    np.savez_compressed(OUT / "questions64_candidates.npz", ids=ranks["rrf"], bm25=bm, dense=cos)
    print("Ranking 64 questions and collecting predictions", flush=True)
    adaptive_ids = []
    costs = []
    for q in questions:
        ids, n = adaptive.search(q)
        adaptive_ids.append(adaptive.groups.first[ids])
        costs.append(n)
    ranks["adaptive"] = np.array(adaptive_ids)

    def evaluate(i):
        question = questions[i]
        action = agent.ask(question)
        ids = {k: int(r[i, 0]) for k, r in ranks.items()}
        ids["agent"] = action["doc_id"]
        citations = {doc: reader.extract(question, docs[doc]) for doc in set(ids.values())}
        result = {"pairs": costs[i], "actions": len(action["steps"]) - 1, "methods": {}}
        label = records[i]
        ref = docs[label["doc"]][label["start"] : label["start"] + label["length"]]
        for name in METHODS:
            d = ids[name]
            answer = citations[d]
            em, f1 = qa_metrics(answer, [ref])
            result["methods"][name] = {
                "doc": d,
                "start": docs[d].index(answer) if answer else -1,
                "length": len(answer),
                "em": em,
                "f1": f1,
            }
        return result

    entries = []
    with ThreadPoolExecutor(3) as pool:
        for i, rec in enumerate(pool.map(evaluate, range(len(records))), 1):
            entries.append(rec)
            if i % 4 == 0:
                print(i, flush=True)
    scores = summarize(records, entries)
    write(
        "questions64.json",
        {
            "model": reader.model,
            "labels_sha256": sha256(LABELS.read_bytes()).hexdigest(),
            "summary": scores,
            "records": entries,
        },
    )
    print(scores)


def summarize(records, entries):
    expected = [x["doc"] for x in records]
    hits = {}
    summary = {
        "n": len(records),
        "methods": {},
        "extra_searches": sum(x["actions"] > 1 for x in entries),
        "bge_pairs": sum(x["pairs"] for x in entries),
    }
    for m in METHODS:
        answers = [row["methods"][m] for row in entries]
        hits[m] = [int(x["doc"] == g) for x, g in zip(answers, expected, strict=True)]
        summary["methods"][m] = {
            "correct": sum(hits[m]),
            "hit1": float(np.mean(hits[m])),
            "em": float(np.mean([x["em"] for x in answers])),
            "f1": float(np.mean([x["f1"] for x in answers])),
            "abstain": sum(x["start"] == -1 for x in answers),
        }
    summary["linear_minus_legacy"] = paired(hits["linear"], hits["legacy"], expected)
    return summary


def verify(with_text=False):
    from .verify import check, read, span

    docs = partition("validation")[0] if with_text else None
    references = labels(docs)
    result = read("questions64.json")
    assert result["labels_sha256"] == sha256(LABELS.read_bytes()).hexdigest()
    assert result["summary"] == summarize(references, result["records"])
    if with_text:
        for label, record in zip(references, result["records"], strict=True):
            target = span(docs[label["doc"]], label)
            for x in record["methods"].values():
                pred = span(docs[x["doc"]], x)
                check(qa_metrics(pred, [target]), [x["em"], x["f1"]])
    print("64 diagnostic questions verified.")


if __name__ == "__main__":
    run()

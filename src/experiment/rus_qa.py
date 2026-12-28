"""Answer the same sampled questions over RusBEIR, preserving original corpus IDs."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import rusbeir
from .data import rows
from .evaluate import OUT, write
from .metrics import qa_metrics
from .qa_cache import predict, sample
from .reader import QwenReader
from .select_reader import check_model

METHODS = ("expanded", "joint_expanded")


def main():
    reader = QwenReader()
    check_model(reader)
    docs, queries, gold = rusbeir.load()
    validation = rows("validation")
    arrays = np.load(OUT / "rusbeir_top10.npz")
    ids = sample(len(gold))
    assert queries == [x["question"] for x in validation]
    assert [docs[d] for d in gold] == [x["context"] for x in validation]
    pairs = dict.fromkeys((queries[i], docs[arrays[name][i, 0]]) for i in ids for name in METHODS)
    with ThreadPoolExecutor(4) as pool:
        results = dict(zip(pairs, pool.map(lambda x: predict(*x), pairs), strict=True))
    summary = {"model": reader.model, "n": len(ids), "methods": {}}
    with (OUT / "rusbeir_spans.jsonl").open("w") as file:
        for name in METHODS:
            values = []
            for i in ids:
                d = int(arrays[name][i, 0])
                answer = results[(queries[i], docs[d])]["answer"]
                em, f1 = qa_metrics(answer, validation[i]["answers"]["text"])
                match = docs[d] == docs[gold[i]]
                entry = {
                    "qid": int(arrays["qid"][i]),
                    "doc": d,
                    "method": name,
                    "start": docs[d].index(answer) if answer else -1,
                    "length": len(answer),
                    "em": em,
                    "f1": f1,
                    "same_text": match,
                }
                print(json.dumps(entry), file=file)
                values.append(entry)
            stats = {k: float(np.mean([x[k] for x in values])) for k in ("em", "f1", "same_text")}
            stats["abstentions"] = sum(x["start"] < 0 for x in values)
            summary["methods"][name] = stats
    print(summary)
    write("rusbeir_qa.json", summary)


if __name__ == "__main__":
    main()

"""Diagnose first-stage differences with the local mini-FRIDA control."""

import argparse

import numpy as np
import torch

from src.experiment import xquad_lite as mini
from src.experiment.evaluate import write
from src.experiment.verify import read
from src.experiment.xquad import corpus

FILENAME = "xquad_prefixes.json"


def audit():
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    docs, examples, gold = corpus()
    mini.download(mini.MODEL, mini.REV, mini.FOLDER, mini.FILES)
    m = AutoModel.from_pretrained(
        mini.FOLDER, local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).eval()
    t = AutoTokenizer.from_pretrained(mini.FOLDER, local_files_only=True, trust_remote_code=False)
    D = {p: mini.encode(m, t, [p + x for x in docs]) for p in ["", "search_document: "]}
    Q = {
        p: mini.encode(m, t, [p + x["question"] for x in examples]) for p in ["", "search_query: "]
    }
    report = {}
    with np.load(mini.ARCHIVE) as x:
        for query, u in Q.items():
            for passage, v in D.items():
                scores = u @ v.T
                if query and passage:
                    np.testing.assert_allclose(scores, x["sims"], atol=1e-5, rtol=0)
                rank = (
                    np.argmax(np.argsort(-scores, axis=1, kind="stable") == gold[:, None], axis=1)
                    + 1
                )
                report[f"q{int(bool(query))}d{int(bool(passage))}"] = {
                    "ndcg10": round(float(np.mean((rank <= 10) / np.log2(1 + rank))), 5),
                    "recall1": round(float(np.mean(rank == 1)), 5),
                    "recall10": round(float(np.mean(rank <= 10)), 5),
                    "misses100": {
                        examples[i]["id"]: int(rank[i]) for i in np.flatnonzero(rank > 100)
                    },
                }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    result = audit()
    if parser.parse_args().verify:
        assert read(FILENAME) == result
    else:
        write(FILENAME, result)
    print(result)

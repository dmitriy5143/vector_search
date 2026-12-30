"""Count inputs longer than E5/BGE truncation thresholds without running the models."""

import json

import numpy as np
from transformers import AutoTokenizer

from experiments.cycle2.transfer import infer as prev
from src.experiment.data import CACHE

from .search import CANDIDATES, HERE


def measure():
    docs, dids, qs, qids = prev.texts()
    with np.load(CANDIDATES) as s:
        np.testing.assert_array_equal(s["dids"], dids)
        np.testing.assert_array_equal(s["qids"], qids)
        ids = s["ids"]
    result = {}
    for name in ("e5", "bge"):
        tok = AutoTokenizer.from_pretrained(CACHE / name, local_files_only=True)

        def size(texts, tok=tok):
            tokens = tok(
                texts,
                add_special_tokens=False,
                return_attention_mask=False,
                truncation=False,
                verbose=False,
                return_token_type_ids=False,
            )
            return np.asarray(list(map(len, tokens["input_ids"])))

        pair = name == "bge"
        lengths = size(docs if pair else ["passage: " + doc for doc in docs])
        if pair:
            rows, cols = np.nonzero(ids >= 0)
            lengths = lengths[ids[rows, cols]] + size(qs)[rows]
        lengths += tok.num_special_tokens_to_add(pair=pair)
        result[name] = {"inputs": len(lengths), "over_512": int((lengths > 512).sum())}
    return result


if __name__ == "__main__":
    measured = measure()
    print(measured)
    if measured != json.loads((HERE / "lengths.json").read_text()):
        raise ValueError("Token counts changed")

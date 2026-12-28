"""Separate answer availability from model quality as the context window changes.

Run after src.effdl.evaluate. Only the word boundaries and validation texts are
needed for computing masks. The stored masks and per-question metrics suffice
to verify the common cohort and its scores without texts, features or weights.
"""

import argparse
import json

import numpy as np

from src.experiment.metrics import normalize, paired

from .features import DIR, examples
from .train import ARCHS, RUN, SPAN

WINDOWS = (32, 64, 128, 256)
OUTPUT = RUN / "coverage.json"


def reachable(text, bounds, answers, max_words=SPAN):
    """Does any span allowed by the decoder achieve normalized EM = 1?"""
    refs = {normalize(a) for a in answers} - {""}
    starts = {a.split()[0] for a in refs}
    for i, (a, b) in enumerate(bounds):
        if b <= a or normalize(text[a:b]) not in starts:
            continue
        for _, end in bounds[i : i + max_words]:
            if end > a and normalize(text[a:end]) in refs:
                return True
    return False


def compute_masks():
    rows, docs, ids = examples("validation")
    masks = {}
    for w in WINDOWS:
        with np.load(DIR / f"validation_{w}.npz") as cache:
            np.testing.assert_array_equal(cache["doc"], ids)
            np.testing.assert_array_equal(cache["qid"], [r["id"] for r in rows])
            with np.load(RUN / f"validation_{w}.npz") as archive:
                for key in ("doc", "qid"):
                    np.testing.assert_array_equal(cache[key], archive[key])
            masks[w] = np.array(
                [
                    reachable(d, b, r["answers"]["text"])
                    for d, b, r in zip(docs, cache["bounds"], rows, strict=True)
                ]
            )
    return masks


def unpack(record):
    return {
        w: np.unpackbits(
            np.frombuffer(bytes.fromhex(record["windows"][str(w)]["mask_hex"]), dtype="u1"),
            count=record["n"],
            bitorder="little",
        ).astype(bool)
        for w in WINDOWS
    }


def summarize(masks):
    common = np.logical_and.reduce([masks[w] for w in WINDOWS])
    with np.load(RUN / f"validation_{WINDOWS[0]}.npz") as base:
        docs, questions = base["doc"], base["qid"]
    groups = docs[common]
    reference = {}
    result = {
        "n": len(docs),
        "span_limit": SPAN,
        "common_n": int(common.sum()),
        "common_documents": len(np.unique(groups)),
        "mask_encoding": "numpy.packbits, little bit order, validation_<width>.npz row order",
        "windows": {},
    }
    for w in WINDOWS:
        mask = masks[w]
        with np.load(RUN / f"validation_{w}.npz") as data:
            np.testing.assert_array_equal(data["qid"], questions)
            np.testing.assert_array_equal(data["doc"], docs)
            methods = {}
            for name in ARCHS:
                values = data[name + "_metrics"]
                if values[:, ~mask, 0].any():
                    raise ValueError(f"{name}, {w}: exact match outside reachable set")
                em, f1 = values[-1, common].T
                methods[name] = {
                    "em": float(em.mean()),
                    "f1": float(f1.mean()),
                    "exact_common": int(em.sum()),
                    "exact_outside_common": int(values[-1, ~common, 0].sum()),
                }
                if w == WINDOWS[0]:
                    reference[name] = f1
                else:
                    methods[name]["f1_vs_32"] = paired(f1, reference[name], groups)
                if name != "full_attn":
                    baseline = data["full_attn_metrics"][-1, common, 1]
                    methods[name]["f1_vs_full"] = paired(f1, baseline, groups)
                    if w != WINDOWS[0]:
                        # The same questions and documents occur in all four terms.
                        methods[name]["f1_gap_change_vs_32"] = paired(
                            f1 - baseline, reference[name] - reference["full_attn"], groups
                        )
        result["windows"][str(w)] = {
            "reachable_n": int(mask.sum()),
            "reachable_rate": float(mask.mean()),
            "common_ensemble": methods,
            "mask_hex": np.packbits(mask, bitorder="little").tobytes().hex(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check scores from saved masks only")
    if parser.parse_args().verify:
        saved = json.loads(OUTPUT.read_text())
        if summarize(unpack(saved)) != saved:
            raise ValueError("Coverage statistics do not match stored masks and predictions")
        print("Verified common-cohort scores for", saved["common_n"], "questions")
    else:
        result = summarize(compute_masks())
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Reachable at all widths:", result["common_n"], "of", result["n"])

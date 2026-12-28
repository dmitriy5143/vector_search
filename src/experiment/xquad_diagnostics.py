"""Descriptive audit only. References are never used to generate a retrieval run."""

import argparse
import re
from collections import Counter

import numpy as np

from . import xquad
from .evaluate import write
from .verify import read
from .xquad_challenge import rankings

FILENAME = "xquad_diagnostics.json"


def contains(text, answers):
    """Literal case-insensitive substring with word boundaries, no stemming."""
    d = text.casefold()
    return any(
        answer.strip()
        and re.search(r"(?<!\w)" + re.escape(answer.strip().casefold()) + r"(?!\w)", d)
        for answer in answers
    )


def changes(source, target, refs):
    first = source[:, 0]
    second = target[:, 0]
    return {
        "corrected": int(((first != refs) & (second == refs)).sum()),
        "lost": int(((first == refs) & (second != refs)).sum()),
        "both_wrong_different": int(((first != refs) & (second != refs) & (first != second)).sum()),
        "unchanged": int((first == second).sum()),
    }


def diagnose(include_lite=True):
    ids, refs, m, rows, _ = rankings(include_lite=include_lite)
    docs, queries, gold = xquad.corpus()
    np.testing.assert_array_equal(gold, refs)
    np.testing.assert_array_equal(ids, [q["id"] for q in queries])
    names = read("xquad_document_ids.json")
    summary = {}
    for k, top in m.items():
        wrong = np.flatnonzero(top[:, 0] != gold)
        examples = []
        for i in wrong:
            d = top[i, 0]
            hit = contains(docs[d], queries[i]["answers"]["text"])
            examples.append(
                {
                    "qid": str(ids[i]),
                    "top": names[d],
                    "gold": names[gold[i]],
                    "literal_match": hit,
                    "routed": bool(i in rows),
                }
            )
        summary[k] = {
            "errors": len(examples),
            "literal_matches": sum(x["literal_match"] for x in examples),
            "topics": dict(Counter(x["gold"].rsplit("/", 1)[0] for x in examples)),
            "routed_errors": sum(x["routed"] for x in examples),
            "to_primary": changes(top, m["primary"], gold),
            "details": examples,
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    result = diagnose()
    if p.parse_args().verify:
        assert result == read(FILENAME)
    else:
        write(FILENAME, result)
    for k, v in result.items():
        print(k, v["errors"], v["literal_matches"], v["to_primary"])

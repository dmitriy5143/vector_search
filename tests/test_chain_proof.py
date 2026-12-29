"""Evidence labels come only from annotated source IDs. Feature extraction is text-only."""

import numpy as np
import pytest

from scripts import chain_proof as proof


def query(*paths, depth=5, strategy="proof"):
    return {
        "question": "Alice is round.",
        "strategy": strategy,
        "QDep": depth,
        "proofsWithIntermediates": [{"representation": p} for p in paths],
    }


PATH = "((((triple1) -> (rule1 % int2))) -> (rule2 % int1)) rule3 rule4 rule5"


def test_repeated_references_and_alternatives():
    expected = {"triple1", "rule1", "rule2", "rule3", "rule4", "rule5"}
    assert proof.support(query(PATH, PATH + " rule1")) == expected
    assert proof.support(query(PATH, PATH.replace("rule1", "rule12"))) is None
    assert proof.support(query(PATH, strategy="inv-proof")) is None
    assert proof.support(query(PATH, depth=3)) is None
    assert proof.support(query(PATH + " rule6 rule7 rule8")) is None
    assert proof.support(query("triple1 rule1")) is None


def test_theory_padding_and_label_isolation():
    texts = [
        "Alice is yellow.",
        "Jo is purple.",
        "Alice is bright.",
        "Alice is young.",
        "Sue is cold.",
        "Sue is blue.",
        "Jo is angry.",
        "Jo is angry.",
    ]
    facts = {f"triple{i + 1}": {"text": t} for i, t in enumerate(texts)}
    rules = {
        f"rule{i + 1}": {"text": f"All {a} people are {b}."}
        for i, (a, b) in enumerate(
            [
                ("yellow", "orange"),
                ("orange", "blue"),
                ("blue", "grey"),
                ("grey", "smart"),
                ("smart", "round"),
            ]
        )
    }
    record = {
        "triples": facts,
        "rules": rules,
        "questions": {"Q5": query(PATH), "Q7": query(PATH, depth=4)},
    }
    a, _ = proof.build([record])
    record["questions"]["Q5"] = query(PATH.replace("triple1", "triple2"))
    b, _ = proof.build([record])
    for key in ("x", "edges", "valid"):
        np.testing.assert_array_equal(a[key], b[key])
    assert np.count_nonzero(a["gold"] != b["gold"]) == 2
    assert a["rows"].tolist() == [5, 7]
    assert a["depth"].tolist() == [5, 4]
    assert a["group"].tolist() == [0, 0]
    assert a["valid"].sum(1).tolist() == [12, 12]
    assert a["gold"].sum(1).tolist() == [6, 6]
    assert not (a["gold"] & ~a["valid"]).any()
    assert a["x"].dtype == a["edges"].dtype == np.float32
    assert not a["edges"][:, :, 12:, :].any()
    assert not a["edges"][:, 12:, :, :].any()
    with pytest.raises(ValueError, match="Duplicate theory"):
        proof.build([record, record])


def test_candidate_order_and_edge_direction():
    docs = ["Bob is red.", "Red people are furry.", "If someone is furry then they are young."]
    question = "Bob is young."
    x, edges = proof.features(question, docs)
    assert edges[0, 1, proof.EDGE_NAMES.index("head_to_body")] > 0
    assert edges[1, 0, proof.EDGE_NAMES.index("head_to_body")] == 0
    assert edges[1, 2, proof.EDGE_NAMES.index("head_to_body")] == 1
    assert np.min(edges) >= 0 and not edges.diagonal(axis1=0, axis2=1).any()
    order = [2, 0, 1]
    y, links = proof.features(question, [docs[i] for i in order])
    np.testing.assert_allclose(y, x[order])
    np.testing.assert_allclose(links, edges[order][:, order])


def test_corrupt_source_is_rejected(tmp_path):
    path = tmp_path / "proof.bin"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        proof.download(path)

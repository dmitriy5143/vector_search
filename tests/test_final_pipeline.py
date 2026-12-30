"""Small tests run without XQuAD source files, tokenizers or a live server."""

import numpy as np
import pytest

from scripts import final_pipeline as benchmark
from scripts import final_pipeline_audit as audit


def test_block_order_pairing_and_no_reuse_of_warmup():
    order = list(benchmark.schedule())
    assert len(order) == 8
    assert [mode for _, mode, _ in order] == [
        "standard",
        "compressed",
        "compressed",
        "standard",
    ] * 2
    for i, (_, _, idx) in enumerate(order):
        assert len(idx) == 16 and idx.min() > 2
        np.testing.assert_array_equal(idx, order[i ^ 1][2])
    sample = np.concatenate([idx for _, _, idx in order[::2]])
    assert len(np.unique(sample)) == 64
    expected = np.sort(np.random.default_rng(78044).choice(1190, 64, replace=False))
    np.testing.assert_array_equal(sample, expected)


def test_paired_bootstrap_uses_matching_blocks():
    v = audit.ratio([2, 4, 8, 16], [1, 2, 4, 8])
    assert v["ratio"] == 2
    assert v["paired_bootstrap95"] == [2, 2]
    assert v["faster_blocks"] == 4
    assert v["reduction"] == 0.5
    assert audit.ratio([2, 2, 2, 2], [1, 1, 1, 5])["ratio"] == 1


@pytest.mark.parametrize("bad", ([1, 1, 1, 0], [1, 1, 1], [1, -1, 1, 1], [1, 1, 1, np.inf]))
def test_empty_or_malformed_timings_are_rejected(bad):
    with pytest.raises(ValueError):
        audit.ratio([1, 1, 1, 1], bad)


def test_no_answer_without_matching_source():
    row = {
        "start_qids": ["q"],
        "top": np.array([[0]]),
        "qa_answer": ["Санкт-Петербург"],
        "qa_free": ["Санкт-Петербург"],
    }
    refs = {"q": {"answers": {"text": ["Санкт-Петербург"]}}}
    np.testing.assert_equal(audit.qa([row], ["Ответ — Санкт-Петербург."], refs), np.ones((1, 2)))
    with pytest.raises(ValueError, match="not traceable"):
        audit.qa([row], ["Ответ — Москва."], refs)


def test_uncached_validity_and_nested_clocks():
    block, mode, idx = next(benchmark.schedule())
    assert block == 0
    qids = np.arange(1190)
    top = np.tile(np.arange(10), (16, 1))
    row = {
        "start_idx": idx,
        "start_qids": qids[idx],
        "start_counts": np.full(16, 20),
        "long_pairs": 0,
        "start_scores": np.zeros((16, 10)),
        "start_top": top,
        "top": top,
        "start_rows": np.arange(16),
        "active": np.arange(16),
        "raw": np.zeros((16, 5)),
        "tokens": np.ones(16),
        "elapsed": np.ones(16),
        "rerank": 1.0,
        "reading": 1.0,
        "qa_reading": 1.0,
        "cached": np.zeros(16),
        "qa_cached": np.zeros(16),
        "qa_answer": np.array([""] * 16),
        "qa_free": np.array([""] * 16),
        "qa_prompt": np.ones(16),
        "qa_completion": np.ones(16),
        "qa_seconds": np.ones(16),
        "features": 0.0,
        "selector": 0.0,
        "wall": 5.0,
        **dict.fromkeys(audit.SPLIT, 1.0),
    }
    audit.check_run(mode, row, idx, qids)
    with pytest.raises(ValueError, match="cache"):
        audit.check_run(mode, row | {"qa_cached": np.ones(16)}, idx, qids)
    with pytest.raises(ValueError, match="timers"):
        audit.check_run(mode, row | {"qa_reading": 2}, idx, qids)
    with pytest.raises(AssertionError):
        audit.check_run(mode, row | {"wall": 4}, idx, qids)


def test_control_preserves_the_two_chosen_paragraphs_and_the_short_center():
    from scripts.final_pipeline_control import shorten

    docs = [" ".join(f"w{j}_{i}" for i in range(90)) for j in range(5)]
    row = {
        "start_top": np.tile(np.arange(5), (4, 1)),
        "start_rows": np.array([0, 2, 3]),
        "active": np.array([2]),
        "kept": np.array([[2, 3], [0, 4], [1, 2]]),
        "pivots": np.array([[10] * 5, [50] * 5, [75] * 5]),
    }
    cropped = shorten(row, docs)
    assert list(cropped) == [2]
    assert cropped[2][0] == docs[0] and cropped[2][4] == docs[4]
    for i in [1, 2, 3]:
        assert cropped[2][i].replace("…", "").split() == docs[i].split()[30:70]


def test_bge_instruction_keeps_short_candidates_and_rescores_long_pairs():
    from types import SimpleNamespace

    import torch

    class Tokenizer:
        def __init__(self):
            self.events = []

        def __call__(self, pairs, **kw):
            self.events.append((len(pairs), kw["max_length"]))
            values = torch.tensor([1 if d == "long" else 0 for _, d in pairs])
            size = kw["max_length"]
            return SimpleNamespace(to=lambda device: {"values": values, "size": size})

    pipe = benchmark.Pipeline.__new__(benchmark.Pipeline)
    pipe.tokenizer = Tokenizer()
    pipe.cross = lambda values, size: SimpleNamespace(logits=values.float() * size + 1)
    pipe.docs = ["short"] * 49 + ["long"]
    pipe.lengths = np.array([20] * 49 + [512])
    pipe.device = "cpu"
    pipe.sizes = lambda texts: np.array([3])
    ids = np.arange(50)
    ids[1], ids[49] = ids[49], ids[1]
    z, nlong = pipe.bge(["question"], ids[None, :], np.zeros((1, 50)))
    assert nlong == 1 and pipe.tokenizer.events == [(20, 512), (1, 1024)]
    assert z[0, 1] == 1025 and np.isnan(z[0, 20:]).all()


def test_released_full_and_control_timings_without_network(monkeypatch):
    import requests

    from scripts import final_pipeline_control as control

    def deny(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(requests.Session, "request", deny)
    report = audit.audit(verify=True, with_text=False)
    assert (report["n"], report["groups"]) == (64, 55)
    assert report["changed_top1"] == 0 and report["changed_answers"] == 1
    assert report["speedups"]["full"]["faster_blocks"] == 4
    matched = control.run(verify=True)
    assert matched["n"] == report["variants"]["compressed"]["rank_calls"]
    assert matched["tokens"]["compressed"] == report["variants"]["compressed"]["rank_tokens_in"]


def test_invalid_prefix_and_inner_times_in_archived_runs():
    block, mode, idx = next(benchmark.schedule())
    with np.load(benchmark.OUT / f"{block}_{mode}.npz") as f:
        d = dict(f)
    with np.load("results/xquad.npz") as f:
        ids = f["qid"]
    scores = d["start_scores"].copy()
    scores[0, 2] = np.nan
    with pytest.raises(ValueError, match="BGE"):
        audit.check_run(mode, d | {"start_scores": scores}, idx, ids)
    top = d["start_top"].copy()
    top[0, 0] = top[0, 1]
    with pytest.raises(ValueError, match="BGE"):
        audit.check_run(mode, d | {"start_top": top}, idx, ids)
    with pytest.raises(ValueError, match="inner timers"):
        audit.check_run(mode, d | {"selector": float("nan")}, idx, ids)
    with np.load(benchmark.OUT / "0_compressed.npz") as f:
        z = dict(f)
    with pytest.raises(ValueError, match="GDN pivots"):
        audit.check_run("compressed", z | {"pivots": z["pivots"] + 128}, idx, ids)


def test_control_rejects_missing_or_inconsistent_per_call_timers():
    with np.load(benchmark.OUT / "control/0_compressed.npz") as f:
        d = dict(f)
    audit.check_rerank(d, d["active"])
    for key in ("elapsed", "cached", "tokens"):
        with pytest.raises(ValueError, match="Incomplete"):
            audit.check_rerank(d | {key: d[key][1:]}, d["active"])
    bad = d["elapsed"].copy()
    bad[0] = d["rerank"] + 1
    with pytest.raises(ValueError, match="timers"):
        audit.check_rerank(d | {"elapsed": bad}, d["active"])

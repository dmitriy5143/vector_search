"""Small deterministic pipeline cases plus replay of the saved cold runs, without inference."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests

from scripts import pipeline_audit as audit
from scripts import pipeline_time as timing
from src.effdl.features import boundaries


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("A pipeline test attempted a network request")

    monkeypatch.setattr(requests.Session, "request", deny)


def test_prefix_routes_only_a_strict_gap_and_accounts_for_all_stages(monkeypatch):
    docs = [f"d{i}" for i in range(50)]
    queries = [f"q{i}" for i in range(20)]
    monkeypatch.setattr(timing, "sources", lambda: (docs, docs, queries, queries))
    monkeypatch.setattr(timing.FreshEncoder, "__init__", lambda self: None)

    def fake_encode(self, texts, role, batch_size, cache):
        assert not cache
        return np.zeros((len(texts), 384))

    monkeypatch.setattr(timing.Encoder, "encode", fake_encode)

    def blend(documents, questions, encoder):
        assert documents == docs
        assert encoder.encode(questions, "query", cache=True).shape == (3, 384)
        return np.tile(np.arange(50), (3, 1)), np.zeros((3, 50))

    monkeypatch.setattr(timing, "blend", blend)

    def first(pool):
        assert [queries.index(q) for q in pool.questions] == sorted(
            queries.index(q) for q in pool.qids
        )
        logits = np.zeros((3, 50))
        logits[1:, 20:] = np.nan
        logits[:, 0] = [3.0, 2.0, 4.0]
        return logits

    monkeypatch.setattr(timing, "compute", first)
    monkeypatch.setattr(timing, "rescore_long", lambda pool, logits: logits)
    times = iter([10.0, 11.0, 13.0, 16.0])
    monkeypatch.setattr(timing, "clock", lambda: next(times))
    d = timing.prefix(3)
    np.testing.assert_array_equal(d["rows"], [1])
    np.testing.assert_array_equal(d["counts"], [50, 20, 20])
    np.testing.assert_array_equal(d["qids"], np.array(queries)[d["idx"]])
    assert len(set(d["idx"])) == 3
    assert (d["blend"], d["bge"], d["full_window"]) == (1.0, 2.0, 3.0)


def test_crop_keeps_verbatim_text_and_respects_the_encoder_window():
    short = "  Вопрос?\nОтвет!  "
    assert timing.crop(short, boundaries(short, 128), 0, limit=2) == short
    text = "Альфа,  бета;\nгамма! дельта?  пятый\tшестой седьмой."
    words = boundaries(text, 128)
    assert timing.crop(text, words, 0, 3) == "Альфа,  бета;\nгамма! …"
    assert timing.crop(text, words, 3, 3) == "… гамма! дельта?  пятый …"
    assert timing.crop(text, words, 6, 3) == "… пятый\tшестой седьмой."
    assert timing.crop(text, words[:4], 3, 3) == "… бета;\nгамма! дельта? …"
    long = " ".join(f"слово{i}" for i in range(150))
    part = timing.crop(long, boundaries(long, 128), 127)
    assert part == "… " + " ".join(long.split()[88:128]) + " …"


@pytest.mark.parametrize(("routed", "count"), [(0, 0), (1, 1), (2, 1), (8, 5), (93, 61)])
def test_budget_rounds_and_breaks_ties_stably(routed, count):
    rows = np.arange(1, 2 * routed + 1, 2)
    scores = np.full((2 * routed, 10), 1e5)
    z = np.full((3, routed, 5), -1e5)
    used, keep = timing.budget(rows, scores, z)
    np.testing.assert_array_equal(used, np.arange(count))
    np.testing.assert_array_equal(keep, np.tile([0, 1], (routed, 1)))


def test_budget_indices_are_relative_to_routed_rows():
    rows = np.array([1, 4, 8])
    scores = np.zeros((10, 10))
    scores[1, 0] = 100
    scores[8, 1] = 3
    z = np.zeros((3, 3, 5))
    z[:, 1, 4] = 100
    z[:, 2, 2] = 100
    used, keep = timing.budget(rows, scores, z)
    np.testing.assert_array_equal(rows[used], [4, 8])
    np.testing.assert_array_equal(keep, [[0, 1], [4, 0], [2, 1]])


def stage():
    base = {
        "idx": np.arange(3),
        "top": np.arange(30).reshape(3, 10),
        "scores": np.zeros((3, 10)),
        "rows": np.array([0, 2]),
        "counts": np.array([20, 50, 20]),
        "blend": 1.0,
        "bge": 2.0,
        "full_window": 3.0,
    }
    # The routing condition is a strict gap < 3.
    base["scores"][:, 0] = [2.999, 3.0, 0.0]
    result = {
        "top": base["top"].copy(),
        "active": np.array([0, 2]),
        "raw": np.array([[0, 1, 1, 0, 0], [0, 0, 0, 0, 0.0]]),
        "tokens": np.array([11, 12]),
        "elapsed": np.array([1.2, 1.3]),
        "rerank": 1.5,
    }
    result["top"][0, :5] = [1, 2, 0, 3, 4]
    return base, result


def test_audit_routing_replay_and_concurrent_clock():
    base, result = stage()
    np.testing.assert_array_equal(audit.verify_stages(result, base), [0, 2])
    # Concurrent requests overlap. Wall time is not the sum of their latencies.
    assert sum(audit.clock_parts(result, base).values()) == 7.5
    assert result["elapsed"].sum() > result["rerank"]
    result.update(
        gdn=np.zeros((3, 2, 5)),
        kept=np.array([[0, 1], [0, 1]]),
        active=np.array([2]),
        raw=result["raw"][1:],
        top=base["top"].copy(),
        tokens=result["tokens"][1:],
        elapsed=result["elapsed"][1:],
        features=0.1,
        selector=0.2,
    )
    np.testing.assert_array_equal(audit.verify_stages(result, base), [2])
    assert sum(audit.clock_parts(result, base).values()) == pytest.approx(7.8)
    result["kept"][1, 0] = 4
    with pytest.raises(AssertionError):
        audit.verify_stages(result, base)


@pytest.mark.parametrize("field", ["counts", "tokens", "elapsed", "active", "top", "rows"])
def test_audit_rejects_bad_trace(field):
    base, result = stage()
    target = base if field in ("counts", "rows") else result
    target[field].flat[0] = {"elapsed": 1.6, "tokens": 0}.get(field, 99)
    with pytest.raises(AssertionError):
        audit.verify_stages(result, base)


def fake_services(monkeypatch, response):
    docs = ["Синий\n  кот живёт здесь.", "город на Волге", "третий", "четвертый", "пятый"]
    questions = ["что?", "где?", "кто?"]
    monkeypatch.setattr(timing, "sources", lambda: (docs, [], questions, []))
    monkeypatch.setattr(
        timing.lw, "QwenReader", lambda: SimpleNamespace(model="test", base="mock://local")
    )
    monkeypatch.setattr(timing, "check_model", lambda server: None)

    def post(url, *, json, timeout, allow_redirects):
        assert url == "mock://local/chat/completions" and not allow_redirects
        assert json["cache_prompt"] is False
        assert json["chat_template_kwargs"]["enable_thinking"] is False
        reply = response(json["messages"][-1]["content"])
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: reply)

    monkeypatch.setattr(timing.requests, "post", post)


def test_rerank_maps_local_positions_to_questions_and_crops(monkeypatch):
    def response(prompt):
        assert "кто?" in prompt and "[1] краткий текст" in prompt
        assert "Синий" not in prompt
        tokens = [{"token": str(i), "logprob": -abs(i - 3.0)} for i in range(1, 6)]
        return {
            "choices": [{"logprobs": {"content": [{"top_logprobs": tokens}]}}],
            "timings": {"cache_n": 0},
            "usage": {"prompt_tokens": 77},
        }

    fake_services(monkeypatch, response)
    data = {"idx": np.array([1, 2]), "top": np.tile(np.arange(5), (2, 1))}
    output = timing.rerank(data, np.array([1]), {1: ["краткий текст"] * 5})
    np.testing.assert_array_equal(output["tokens"], [77])
    np.testing.assert_array_equal(output["top"], [[0, 1, 2, 3, 4], [2, 1, 3, 0, 4]])
    skipped = timing.rerank(data, np.array([], dtype=int), {})
    np.testing.assert_array_equal(skipped["top"], data["top"])
    assert skipped["raw"].shape == (0, 5)


@pytest.mark.parametrize("closed", [False, True])
def test_answer_distinguishes_quotes_free_answers_abstention_and_truncation(monkeypatch, closed):
    def response(prompt):
        assert ("Текст:" in prompt) == (not closed)
        q = prompt.split("Вопрос: ")[-1]
        answer = {"кто?": "синий кот", "где?": "Зелёный город", "что?": "«НЕТ»."}[q]
        reason = "length" if not closed and q == "что?" else "stop"
        return {
            "choices": [{"message": {"content": answer}, "finish_reason": reason}],
            "usage": {"prompt_tokens": 13, "completion_tokens": 4},
            "timings": {"cache_n": 0},
        }

    fake_services(monkeypatch, response)
    data = {"idx": np.array([2, 1, 0])}
    result = {} if closed else {"top": np.array([[0], [1], [2]])}
    d = timing.answer(data, result, closed)
    np.testing.assert_array_equal(d["free"], ["синий кот", "Зелёный город", ""])
    np.testing.assert_array_equal(d["answer"], d["free"] if closed else ["Синий\n  кот", "", ""])
    assert d["cached"].sum() == 0 and d["completion"].sum() == 12


def test_qa_scoring_best_reference_empty_and_incomplete():
    scores = audit.qa_scores(["«Кот»", "", "синий кот"], [["пёс", "кот"], ["ответ"], ["кот"]])
    np.testing.assert_allclose(scores, [[1.0, 1.0], [0.0, 0.0], [0.0, 2.0 / 3]])
    with pytest.raises(ValueError, match="Incomplete"):
        audit.qa_scores(["кот"], [])


@pytest.mark.skipif(
    not (audit.OUT / "prefix_1190.npz").exists(), reason="fresh retrieval archive absent"
)
def test_replay_saved_retrieval_and_trec_offline():
    with np.load(audit.OUT.parent / "xquad.npz", allow_pickle=False) as data:
        results, controls = audit.retrieval(True, data["gold"], data["qid"])
    assert controls["pairs"] == 25840 and controls["groups"] == 240
    assert controls["gdn_difference"] <= 0.005
    for name, calls, correct in [("standard", 93, 1174), ("compressed", 61, 1170)]:
        row = results[name]
        assert row["calls"] == calls and row["correct"] == correct
        assert row["seconds"] == pytest.approx(sum(row["timings"].values()))


@pytest.mark.skipif(not audit.SUMMARY.exists(), reason="final answer archive not yet published")
def test_full_saved_pipeline_without_inference():
    payload = audit.audit(verify=True, with_text=False)
    if Path(".cache/xquad.ru.json").is_file():
        assert audit.audit(verify=True, with_text=True) == payload
    assert payload["retrieval_n"] == 1190 and payload["answer_n"] == 64
    for name in ("retrieval", "answers"):
        section = payload[name]
        assert payload[name + "_speedup"] == pytest.approx(
            section["standard"]["seconds"] / section["compressed"]["seconds"]
        )
    assert payload["answers"]["memory"]["calls"] == 0
    assert all(v["answer_calls"] == 64 for v in payload["answers"].values())

"""Small synthetic fixtures only. No corpus, trained models or prediction files needed."""

import json

import numpy as np
import pytest

from scripts import export_xquad as review


def toy_run():
    docs = [f"Абзац {i} о городе Москве." for i in range(50)]
    docs[0] = "Ёж 🐾 в Москве. </script><svg onload='alert(1)'>"
    qids = ["q-a", "q-b", "q-c"]
    gold = np.array([0, 2, 40])
    examples = [
        {
            "id": qid,
            "context": docs[d],
            "question": f"Где происходит действие главы {i}?",
            "answers": {"text": ["Москве"], "answer_start": [docs[d].index("Москве")]},
        }
        for i, (qid, d) in enumerate(zip(qids, gold, strict=True))
    ]
    ids = np.tile(np.arange(50), (3, 1))
    logits = np.full((3, 50), np.nan)
    logits[:, :20] = -np.arange(20)
    logits[1, 0] = 2  # gap exactly 3, not routed
    logits[2] = -np.arange(50)
    logits[2, 40] = 0.5  # the additional 30 candidates matter
    logits[2, 3] = logits[2, 2]  # stable tie
    wide, scores, rows = review.vote.prepare(ids, logits[:, :20], logits)
    raw = np.array(
        [
            [[-1, -2, -3, -4, -20], [-5, -4, -3, -2, -1]],
            [[-8, -2, -3, -4, -5], [-5, -4, -3, -2, -10]],
        ],
        dtype=float,
    )
    observed = np.ones_like(raw, dtype=bool)
    observed[0, 1, 0] = False
    run = {
        "rows": rows,
        "raw": raw,
        "observed": observed,
        **review.vote.rerank(wide, scores, rows, raw),
    }
    adaptive = wide.copy()
    adaptive[0, :2] = [1, 0]
    base = {"qid": np.array(qids), "gold": gold, "ids": ids, "adaptive": adaptive}
    stage = {"ids": ids.copy(), "logits": logits, "scores": np.zeros_like(logits)}
    return (docs, examples, gold), base, run, stage, {"top": wide.copy()}


def test_order_depth_and_reverse_prompt():
    data = review.package(*toy_run()[:-1])
    a, b, c = data["questions"]
    assert "mini100" not in data["runs"]
    assert a["depth"] == b["depth"] == 20
    assert a["vote"]["logp"][1] == [-1, -2, -3, -4, -5]
    assert a["vote"]["seen"][1] == [True, True, True, True, False]
    assert a["vote"]["joint"] == [0, -1, -2, -3, -8]
    assert "vote" not in b
    assert c["depth"] == 50
    assert data["runs"]["wide"][2][:5] == [40, 0, 1, 2, 3]
    assert data["runs"]["primary"][2][0] == 0
    assert a["offset"] == len("Ёж 🐾 в ")


def test_archive_collection(tmp_path, monkeypatch):
    corpus, base, run, stage, lite = toy_run()
    monkeypatch.setattr(review.xquad, "corpus", lambda: corpus)
    for name, result in (("", base), ("_listwise", run), ("_stage", stage)):
        np.savez(tmp_path / f"xquad{name}.npz", **result)
    assert "mini100" not in review.collect(tmp_path)["runs"]
    np.savez(tmp_path / "xquad_lite.npz", **lite)
    data = review.collect(tmp_path)
    assert data["runs"]["mini100"] == lite["top"].tolist()
    monkeypatch.setattr(review, "collect", lambda: data)
    target = tmp_path / "вопросы.html"
    review.main(["--output", str(target)])
    page = target.read_text(encoding="utf-8")
    payload = page.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(payload) == data
    assert "</script><svg" not in page
    assert "default-src 'none'" in page
    assert "innerHTML" not in page
    assert "https://" not in page and "http://" not in page


def test_reject_inconsistent_rankings():
    corpus, base, run, stage, lite = toy_run()
    with pytest.raises(ValueError, match="Question IDs"):
        review.package(corpus, dict(base, qid=base["qid"][::-1]), run, stage)
    with pytest.raises(ValueError, match="qids"):
        review.package(corpus, base, run, dict(stage, qids=base["qid"][::-1]))
    with pytest.raises(ValueError, match="Candidate IDs"):
        review.package(corpus, base, run, dict(stage, ids=stage["ids"][:, ::-1]))
    with pytest.raises(ValueError, match="indices"):
        review.package(corpus, base, dict(run, rows=np.array([0, 0])), stage)
    with pytest.raises(ValueError, match="reproduce primary"):
        review.package(corpus, base, dict(run, primary=run["wide"]), stage)
    lite["top"][0, 1] = lite["top"][0, 0]
    with pytest.raises(ValueError, match="mini100"):
        review.package(corpus, base, run, stage, lite)
    stage["logits"][2, 40] = -100
    with pytest.raises(ValueError, match="BGE scores disagree"):
        review.package(corpus, base, run, stage)


def test_no_passages_exported_to_repository(monkeypatch):
    monkeypatch.setattr(review, "collect", lambda: pytest.fail("must reject before export"))
    with pytest.raises(SystemExit):
        review.main(["--output", str(review.ROOT / "review.html")])

"""Offline and corruption checks for the released EffDL experiments."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import requests
import torch

from src.effdl import features, verify


def test_released_effdl_offline(tmp_path, monkeypatch):
    # A clean checkout has data/questions64.jsonl and results, but no .cache.
    for folder in ("results", "data"):
        (tmp_path / folder).symlink_to(Path(folder).resolve(), target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["verify"])
    monkeypatch.setattr(requests.Session, "request", lambda *a, **k: pytest.fail("network access"))
    threads = torch.get_num_threads()
    try:
        verify.main()
    finally:
        torch.set_num_threads(threads)
    assert not Path(".cache").exists()


def test_only_text_check_can_detect_plausible_but_wrong_intervals():
    spans = np.tile([0, 3], (4, 1, 1))
    values = np.ones_like(spans, dtype=float)
    texts = [{"id": 1, "answers": {"text": ["дом"]}}], ["дом кот"]
    verify.check_spans(spans, values, 1, texts)
    spans[-1, 0] = [4, 7]
    verify.check_spans(spans, values, 1)
    with pytest.raises(AssertionError):
        verify.check_spans(spans, values, 1, texts)
    spans[-1, 0] = [4, 4]
    with pytest.raises(ValueError, match="offsets"):
        verify.check_spans(spans, values, 1)


def test_reject_invalid_routed_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "RUN", tmp_path)
    scores = np.zeros((3, 1, 6))
    scores[1, 0, 0] = np.nan
    np.save(tmp_path / f"routed_{verify.ARCHS[0]}.npy", scores)
    with pytest.raises(ValueError, match="logits"):
        verify.verify_documents(2, np.arange(12).reshape(2, 6), np.array([0, 6]))


def test_synthetic_run_multiset_and_counts():
    report = json.loads((verify.OUT / "effdl_synthetic.json").read_text())
    row = report["runs"][0]["test"]["64"]
    row["accuracy"] = (row["accuracy"] + 0.1) % 1
    with pytest.raises(AssertionError):
        verify.verify_synthetic(report)
    row["accuracy"] = row["hits"] / row["targets"]
    report["runs"][-1] = report["runs"][0]
    with pytest.raises(AssertionError):
        verify.verify_synthetic(report)


def test_short_includes_document_experiment_inputs(monkeypatch):
    jobs = []
    monkeypatch.setattr(sys, "argv", ["features", "--short"])
    monkeypatch.setattr(features, "download", lambda: None)
    monkeypatch.setattr(features, "Encoder", object)
    monkeypatch.setattr(features, "prepare", lambda name, enc, n: jobs.append((name, n)))
    features.main()
    assert sorted(jobs) == sorted(
        [(name, 128) for name in ("train", "adaptive", "new", "negative", "routed")]
        + [("validation", n) for n in (32, 64, 128, 256)]
    )

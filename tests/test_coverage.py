"""Verify the comparison on identical questions without the local E5 caches."""

import json

import numpy as np

from src.effdl.coverage import OUTPUT, WINDOWS, reachable, summarize, unpack
from src.effdl.features import boundaries


def test_legal_spans():
    text = "В 1999 году купили «Новый мир», но закрыли в 2000-м."
    words = np.array(boundaries(text, 128))[:, :2]
    assert reachable(text, words, ["лишнее", "НОВЫЙ мир!"], 2)
    assert not reachable(text, words, ["Новый мир"], 1)
    assert not reachable(text, words[:5], ["Новый мир"])
    assert not reachable(text, words, ["купил"])
    assert not reachable(text, words, ["..."])
    words[5] = 0  # masked trailing subword
    assert not reachable(text, words, ["Новый мир"])


def test_common_cohort_and_scores():
    saved = json.loads(OUTPUT.read_text())
    masks = unpack(saved)
    assert [int(masks[w].sum()) for w in WINDOWS] == [2171, 3759, 4843, 4926]
    assert np.stack(list(masks.values())).all(axis=0).sum() == saved["common_n"] == 2171
    assert summarize(masks) == saved

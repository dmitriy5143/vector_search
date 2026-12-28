import numpy as np

from src.experiment.xquad_diagnostics import changes, contains


def test_literal_reference():
    assert contains("В Оллстоне, пригороде.", ["мимо", "оллстоне"])
    assert not contains("Городок, 1973", ["город", "73", ""])
    assert contains("Сложность O(n).", ["o(n)"])
    assert not contains("Сложность O(n).", ["o.n"])


def test_changes_account_for_different_wrong_ids():
    result = changes(
        np.array([[0], [1], [2], [3]]), np.array([[1], [0], [3], [3]]), np.array([1, 1, 1, 1])
    )
    assert result == {"corrected": 1, "lost": 1, "both_wrong_different": 1, "unchanged": 1}

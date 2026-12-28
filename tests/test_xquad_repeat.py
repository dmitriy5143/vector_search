import numpy as np
import pytest

from src.experiment import xquad_repeat as repeat


def test_fresh_trace_matches_released_trec_and_metrics():
    assert repeat.evaluate() == repeat.read(repeat.FILENAME)


def test_trace_catches_changed_output():
    with np.load(repeat.TRACE) as archive:
        t = dict(archive)
    t["primary"][0, [0, 1]] = t["primary"][0, [1, 0]]
    with pytest.raises(AssertionError):
        repeat.rebuild(t)

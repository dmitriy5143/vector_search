import numpy as np

from src.experiment import xquad_efficiency as eff


def test_gate_has_strict_margins_and_uses_only_six():
    first = np.array(
        [
            [10, 7, 0, 0, 0, 0],
            [10, 7.01, 0, 0, 0, 0],
            [1, -4, -4, -4, -4, -4],
            [-1, -5, -5, -5, -5, -5],
            [-3] * 6,
        ]
    )
    blend = np.zeros((5, 50))
    blend[-1, 0] = 0.35
    assert eff.routes(blend, first).tolist() == [6, 20, 20, 50, 0]


def test_both_guards_ignore_unneeded_logits():
    ids = np.tile(np.arange(50), (3, 1))
    blend = np.zeros((3, 50))
    blend[0, 0] = 1
    logits = np.full((3, 50), np.nan)
    logits[:, :20] = -10
    logits[:, 0] = 4
    logits[:, 1] = 3
    logits[1, 1] = -2
    calls = {
        "rows": np.array([0, 2]),
        "raw": np.full((2, 2, 5), np.nan),
        "tokens": np.array([100, 100, 10, 200]),
    }
    calls["raw"][1, 0] = [0, -1, -2, -3, -4]
    out, cost = eff.simulate(ids, blend, logits, np.zeros((3, 10)), calls, True, True)
    np.testing.assert_array_equal(out, ids[:, :10])
    assert cost["pairs"] == 26 and cost["input_tokens"] == 10
    assert cost["prompts"] == 1 and not cost["reverse_calls"]


def test_efficiency_release():
    release = eff.evaluate()
    assert eff.read(eff.FILENAME) == release
    assert release["primary"]["prompts"] == 190
    assert release["early_bge"]["pairs"] == 6474
    assert release["early_bge"]["prompts"] == 160

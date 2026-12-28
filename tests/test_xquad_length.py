import numpy as np

from src.experiment import xquad_length as full


def test_select_long_inputs_once():
    length = np.array([[512, 513, 513, 808, 325]])
    inputs = {
        "a": (np.array([[0, 1, 2]]), np.array([[0.0, 0.0, np.nan]])),
        "b": (np.array([[1, 3]]), np.array([[1.0, -3.0]])),
    }
    i, j = full.select(length, inputs)
    np.testing.assert_array_equal(i, [0, 0])
    np.testing.assert_array_equal(j, [1, 3])


def test_long_input_release():
    assert full.read(full.FILENAME) == full.evaluate(verify=True)


def test_full_inference_does_not_rescore_unselected_pairs(monkeypatch):
    from types import SimpleNamespace

    from scripts import xquad_infer as infer

    b = SimpleNamespace(docs=["a", "b", "c", "d"], questions=["q"], ids=np.array([[2, 1, 3, 0]]))
    monkeypatch.setattr(full, "lengths", lambda *_: np.array([[519, 512, 600, 700]]))

    def score(pairs, batch, max_length):
        assert pairs == [("q", "c"), ("q", "d")] and max_length == 1024
        return [5, 7]

    monkeypatch.setattr(infer, "score_pairs", score)
    original = np.array([[1.0, -5.0, 0.0, np.nan]])
    updated = infer.rescore_long(b, original)
    np.testing.assert_array_equal(updated, [[5.0, -5.0, 7.0, np.nan]])
    np.testing.assert_array_equal(original, [[1.0, -5.0, 0.0, np.nan]])

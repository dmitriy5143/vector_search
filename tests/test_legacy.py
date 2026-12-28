"""Guard the *historical* behaviour, including the double IDF weighting."""

import numpy as np
import pytest

from src.experiment.legacy import fuse, old_sparse, old_tokens


def test_fallback_is_lowercase_without_stemming():
    assert old_tokens("Ёлка, в лесах, 55 львов_2025!") == ["ёлка", "лесах", "львов", "2025"]


def test_raw_tf_and_two_idf_factors_with_negative_idf_floor():
    docs = ["лист лист лес", "лес тень", "лес плод", "лес гора", "мост"]
    actual = old_sparse(docs, ["лист лист лист", "лес", "пусто"])
    rare = np.log(4.5 / 1.5)
    common = 0.25 * (5 * rare - rare) / 6
    assert actual[0, 0] == pytest.approx(2 * 3 * rare**2)
    assert actual[1, 0] == pytest.approx(common**2)
    assert np.count_nonzero(actual) == 5


def test_sparse_zero_scores_are_not_retrieved():
    dense = np.array([[0.7, 0.9, 0.5]])
    sparse = np.zeros_like(dense)
    actual = fuse(dense, sparse, prefetch=3, k=3)
    np.testing.assert_array_equal(actual, [[1, 0, 2]])


def test_rrf_matches_zero_based_positions_plus_two():
    # Doc 2 appears third in both lists. 1/4 + 1/4 ties a solitary top hit.
    dense = np.array([[1.0, 0, 0.8, 0.9, 0]])
    sparse = np.array([[0.0, 6, 4, 0, 5]])
    actual = fuse(dense, sparse, prefetch=3, k=3)
    np.testing.assert_array_equal(actual, [[0, 1, 2]])


def test_answer_offsets_require_exact_match_and_only_use_document_tokens():
    from src.experiment.legacy import visible_answers

    class Batch(dict):
        def sequence_ids(self, index):
            return [None, 0, None, 1, None]

    def tokenize(pairs, **kwargs):
        # The query is longer than the passage. Its offsets must not inflate coverage.
        return Batch(offset_mapping=[[(0, 0), (0, 100), (0, 0), (0, 3), (0, 0)]] * len(pairs))

    rows = [
        {
            "question": "Вопрос",
            "context": "абвгде",
            "answers": {"answer_start": [start], "text": [text]},
        }
        for start, text in ((0, "абв"), (2, "вг"), (3, "гд"), (2, "аб"))
    ]
    assert visible_answers(tokenize, rows, 5) == {
        "fully_visible": 1,
        "partially_visible": 1,
        "beyond_window": 1,
        "invalid_offset": 1,
    }

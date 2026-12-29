"""Small label-free fixtures, plus an optional check of the local MultiQ cache."""

import numpy as np
import pytest

from scripts import assoc_multiq as assoc
from scripts import second_pass

DOCS = [
    "Таруса — город, рядом течёт Ока, а дальше Москва.",
    "Ока — река, левый приток Волги.",
    "Москва — столица России и крупный город.",
    "Старая Русса — небольшой город в России.",
    "Ока — река, левый приток Волги!",
]
QUESTIONS = ["Где стоит Таруса?", "Куда впадает Ока?"]
IDS = np.array([[0, 1, 2, 3, 4], [4, 2, 1, 0, 3]], np.int16)


def test_mentions_are_second_pass_from_every_source():
    directed = assoc.directed(DOCS, QUESTIONS, IDS)
    for i in range(IDS.shape[1]):
        expected = second_pass.mentions(DOCS, QUESTIONS, IDS[:, i])
        np.testing.assert_array_equal(directed[:, i, :], np.take_along_axis(expected, IDS, axis=1))
    # "Ока" is excluded in the second question.
    assert directed[0, 0, 1] > 0 and directed[1, 3, 2] == 0


def test_permuting_documents_reorders_both_axes():
    x, e = assoc.interactions(DOCS, QUESTIONS, IDS)
    perm = [3, 0, 4, 1, 2]
    xp, ep = assoc.interactions(DOCS, QUESTIONS, IDS[:, perm])
    np.testing.assert_allclose(xp, x[:, perm])
    np.testing.assert_allclose(ep, e[:, perm][:, :, perm])
    assert np.isfinite(e).all() and np.isfinite(x).all()
    assert not e.diagonal(axis1=1, axis2=2).any()
    assert e[0, 1, 4, assoc.EDGE_NAMES.index("near_duplicate")] == 1
    for a, b in [(0, 1), (2, 3), (5, 6)]:
        np.testing.assert_array_equal(e[..., a], e[..., b].transpose(0, 2, 1))


def test_empty_query_mask_and_repeated_candidates():
    x, e = assoc.interactions(DOCS, [""], IDS[:1])
    assert not x[0, :, :4].any()
    assert not e[0, :, :, 8:10].any()
    with pytest.raises(ValueError):
        assoc.interactions(DOCS, QUESTIONS, IDS[:, [0, 0, 1]])


@pytest.mark.skipif(not assoc.FILE.is_file(), reason="Local MultiQ features are not included")
def test_local_features_and_audit():
    with np.load(assoc.FILE, allow_pickle=False) as data:
        assert assoc.validate(data) == (714, 251, 91)
        audit = assoc.diagnostics(data)
        assert audit["slices"]["all"]["components"] == 462
        assert audit["slices"]["near"]["missed_in_pool"] == 212
        assert audit["among_missed_in_pool"] == {
            "one_hit": 248,
            "similar_selected": 104,
            "groups": 47,
            "largest_group_errors": 86,
        }

"""Small synthetic checks, no downloaded text, weights or GPU required."""

import numpy as np

from scripts import assoc_musique as assoc

QUESTION = "Which planet has a square in Madrid?"
POOL = [
    ("Planet", "A planet inspired the painter named Aurora."),
    ("Aurora", "A Spanish painter lived in Madrid."),
    ("Square", "Streets connect every square."),
    ("Astronomy", "Coordinates are measured in degrees."),
    ("Spain", "Madrid is the capital."),
]


def channels(pool):
    bm25, adj, sim = assoc.pilot.lexical_features(QUESTION, pool)
    return assoc.features(QUESTION, pool, bm25, np.full(len(pool), 0.8), adj, sim)


def test_direction_coverage_and_no_self_loops():
    x, edges = channels(POOL)
    title, reverse, sim, gain = edges.transpose(2, 0, 1)[:4]
    assert title[0, 1] == 1 and title[1, 0] == 0
    np.testing.assert_array_equal(reverse, title.T)
    np.testing.assert_allclose(sim, sim.T)
    assert gain[0, 1] > 0  # Madrid occurs only in the target.
    assert not edges[np.arange(len(POOL)), np.arange(len(POOL))].any()
    assert x.shape == (len(POOL), len(assoc.NAMES))
    assert edges.shape == (len(POOL), len(POOL), len(assoc.EDGE_NAMES))


def test_features_follow_candidate_permutation():
    # Force a tie in both retrieval channels. The anchor must follow text,
    # rather than whichever slot comes first after shuffling.
    order = np.array([3, 1, 2, 4, 0])

    def compute(pool):
        zero = np.zeros(len(pool))
        _, adj, sim = assoc.pilot.lexical_features(QUESTION, pool)
        return assoc.features(QUESTION, pool, zero, zero, adj, sim)

    x, e = compute(POOL)
    xx, ee = compute([POOL[i] for i in order])
    np.testing.assert_allclose(xx, x[order], atol=1e-12)
    np.testing.assert_allclose(ee, e[order][:, order], atol=1e-12)


def test_labels_and_row_numbers_do_not_enter_features():
    dense = np.full((1, 20), np.nan)
    dense[0, :5] = np.arange(5) / 10
    labels = np.zeros_like(dense, dtype=bool)
    labels[0, :2] = True
    a = assoc.assemble([12], [QUESTION], [POOL], labels, dense)
    b = assoc.assemble([197], [QUESTION], [POOL], np.roll(labels, 2, axis=1), dense)
    for k in ("x", "edges"):
        np.testing.assert_array_equal(a[k], b[k], strict=True)
        assert np.isfinite(a[k]).all() and a[k].dtype == np.float32
        assert not a[k][:, 5:].any()
    assert not a["edges"][:, :, 5:].any()
    assert a["valid"].sum() == 5 and "initial" not in a


def test_freshness_uses_every_train_candidate_and_only_dev_support():
    seen = [[POOL[1]]]
    labels = np.array([[False, True, True, False, False], [True, False, True, False, False]])
    mask = assoc.fresh_support(seen, [POOL, POOL], labels)
    np.testing.assert_array_equal(mask, [False, True])


def test_normalized_question_exclusion():
    assert assoc.canonical(" Ｍadrid   CITY? ") == assoc.canonical("Madrid city?")

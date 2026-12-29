import numpy as np

from scripts import bridge_pilot as pilot


def test_partitions_are_disjoint_and_exhaust_dev():
    initial, remaining = map(set, (pilot.rows_for(), pilot.rows_for(True)))
    assert len(initial) == 200 and len(remaining) == 2217
    assert not initial & remaining
    assert initial | remaining == set(range(2417))


def test_edges_require_new_lexical_evidence_and_no_self_loops():
    docs = [
        ("Museum", "Arctic painters arrived in Madrid"),
        ("Madrid (city)", "Residents visit Madrid"),
        ("Arctic", "Museum collections"),
    ]
    _, edges, feedback = pilot.lexical_features("Which Arctic painters?", docs)
    assert edges[0, 1] == 1
    assert edges[1, 0] == 0
    assert edges[0, 2] == 0
    assert np.all(np.diag(edges) == 0)
    assert feedback[0, 1] > 0
    assert np.allclose(feedback, feedback.T)


def test_one_step_and_query_weighting():
    base = np.array([1.0, 0.0, 0.0])
    graph = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    predicted = pilot.expand(base, graph)
    assert predicted[0] == 1.0
    assert predicted[1] == 0.35
    assert 0 < predicted[2] < 0.001


def test_padding_and_neutral_edges():
    lexical = np.array([[4.0, 1.0, 3.0, 2.0, 0.0, np.nan]])
    empty = np.zeros((1, 6, 6))
    ranks = pilot.rank(lexical, lexical, empty, empty)
    for indices in ranks.values():
        np.testing.assert_array_equal(indices, [[0, 2, 3, 1, 4]])


def test_all_support_differs_from_average_recall():
    gold = np.array([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0]], dtype=bool)
    top = np.array([[0, 1, 3, 4, 5], [0, 1, 2, 3, 4]])
    metrics = pilot.metrics(top, gold)
    assert metrics["all@2"].tolist() == [False, True]
    np.testing.assert_allclose(metrics["recall@5"], [2 / 3, 1])
    assert pilot.paired(np.array([1.0, 0.0, 0.0, -1.0]))["delta"] == 0


def test_saved_rankings_replay_without_data_or_models():
    for confirm in [False, True]:
        pilot.run(confirm)

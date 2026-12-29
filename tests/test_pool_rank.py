import json

import numpy as np
import pytest
import torch

from scripts import multiq, multiq_pairs, multiq_rank, pool_rank


@pytest.mark.parametrize("arch", pool_rank.ARCHS)
def test_bidirectional_and_mlp_scores_are_reversal_equivariant(arch):
    torch.manual_seed(17)
    m = pool_rank.Pool(arch, 5)
    x = torch.randn(3, 10, 5)
    torch.testing.assert_close(m(x), m(x.flip(1)).flip(1))
    if arch == "gated_deltanet":
        bias = torch.randn(3, 10)
        before = m(x)
        torch.testing.assert_close(m(x, bias), m(x.flip(1), bias.flip(1)).flip(1))
        torch.testing.assert_close(before, m(x))
        assert not torch.equal(before, m(x, bias))


def test_permuting_graph_and_documents_preserves_edge_features():
    rng = np.random.default_rng(42)
    graph = rng.random((8, 5, 5))
    blend = rng.random((8, 5))
    p = rng.permutation(5)
    expected = pool_rank.messages(blend, graph)[:, p]
    np.testing.assert_allclose(pool_rank.messages(blend[:, p], graph[:, p][:, :, p]), expected)


def test_two_supports_and_missing_targets():
    ids = np.array([[1, 2, 3], [2, 5, 3], [0, 2, 4]])
    gold = np.array([[1, 2], [5, 7], [1, 3]])
    np.testing.assert_array_equal(
        multiq_rank.targets(ids, gold), [[0.5, 0.5, 0], [0, 1, 0], [0, 0, 0]]
    )


def test_crossfit_never_splits_positive_docs_or_components():
    with np.load(multiq.REPLAY) as common, np.load(multiq_rank.FILE) as stored:
        group, gold = common["group"], common["gold"]
        fold = stored["fold"]
        for i in range(5):
            assert not np.intersect1d(group[fold == i], group[fold != i]).size
            assert not np.intersect1d(gold[fold == i], gold[fold != i]).size
        assert (
            multiq_rank.summarize(stored) == json.loads(multiq_rank.REPORT.read_text())["results"]
        )


def test_pair_marginals_follow_vertex_permutation():
    n = multiq_pairs.COUNT
    rng = np.random.default_rng(18)
    edge = rng.normal(size=(4, n * (n - 1) // 2, 1))
    perm = rng.random((4, n)).argsort(axis=1)
    changed = multiq_pairs.permute_edges(edge, perm)
    before = multiq_pairs.marginal(edge[:, :, 0])
    after = multiq_pairs.marginal(changed[:, :, 0])
    np.testing.assert_allclose(before.sum(-1), 2.0)
    np.testing.assert_allclose(after, np.take_along_axis(before, perm, axis=1))


def test_missing_pairs_have_only_node_loss():
    model = multiq_pairs.Pairs("mlp", 3)
    x = torch.rand(2, 50, 3)
    edges = torch.rand(2, 1225, 3)
    y = torch.zeros(2, 50)
    y[:, 2] = 1.0
    loss = model.loss(x, edges, y)
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(model.node(x), y))
    loss.backward()
    assert model.edge[0].weight.grad.abs().max() == 0


def test_pool_ranks_reproduce():
    pool_rank.verify()
    with np.load(multiq_pairs.FILE) as stored:
        assert (
            multiq_pairs.summarize(stored) == json.loads(multiq_pairs.REPORT.read_text())["results"]
        )

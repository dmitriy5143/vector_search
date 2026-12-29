import numpy as np
import pytest
import torch

from scripts import memory_probe as probe
from src.effdl import model


def test_resets_are_independent_scans_across_heads_batches_and_chunks():
    torch.manual_seed(14)
    q, k, v = [torch.randn(2, 3, 12, 4) for _ in range(3)]
    beta = torch.rand(2, 3, 12)
    g = -torch.rand_like(beta)
    tensors = (q, k, v, beta, g)
    with pytest.raises(ValueError):
        probe.reset_rule(*tensors, period=5)
    for period in (1, 4, 12):
        scans = [
            model.delta_rule(*(a[:, :, i : i + period] for a in tensors))
            for i in range(0, 12, period)
        ]
        out, s = probe.reset_rule(*tensors, period=period)
        torch.testing.assert_close(out, torch.cat([a[0] for a in scans], 2))
        torch.testing.assert_close(s, scans[-1][1])
    out, s = probe.reset_rule(*tensors, period=None)
    expected, state = model.delta_rule(q, k, v, beta, torch.zeros_like(g))
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(s, state)


def test_scoped_beta_and_reset_have_no_effect_when_neutral():
    net = model.build_model(probe.ARCH, 9, width=16, layers=2).eval()
    x = torch.randn(2, 8, 9)
    normal = net(x)
    torch.testing.assert_close(probe.intervene(net, x, "reset8"), normal)
    torch.testing.assert_close(probe.intervene(net, x, "beta_graph", torch.zeros(2, 8)), normal)
    assert not torch.equal(probe.intervene(net, x, "beta_graph", torch.ones(2, 8)), normal)
    torch.testing.assert_close(net(x), normal)
    assert model.delta_rule is probe.RULE


def test_question_prior_needs_a_hit_and_preserves_sentence_weights():
    docs = ["Маяк ведёт. Корабль плывёт. Корабль видит маяк."]
    for parts in ([], ["Парус"], ["Корабль", "Парус"]):
        a, b = probe.importance("Земля", parts)
        assert not a.any() and not b.any()
    lex, graph = probe.importance("Маяк", ["Маяк ведёт", "Корабль плывёт", "Корабль видит маяк"])
    assert np.abs(graph).max() <= 1 and not np.allclose(lex, graph)
    bounds = np.zeros((1, 10, 2), dtype=int)
    bounds[0, :7, 1] = 1
    w = probe.priors(["Маяк"], docs, bounds)
    for z in w.values():
        assert not z[0, 7:].any()
    np.testing.assert_allclose(
        np.sort(w["shuffled"][0, [0, 2, 4]]), np.sort(w["graph"][0, [0, 2, 4]])
    )


@pytest.mark.parametrize("sber", [True, False])
def test_probe_archives(sber):
    probe.verify(sber=sber)

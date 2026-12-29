import math

import pytest
import torch

from scripts.chain_config import MODELS
from src.effdl.associative import Selector, delta_step, pick, rollout
from src.effdl.chain import ChainSelector, objectives, select


def example():
    torch.manual_seed(47)
    x = torch.randn(3, 12, 7)
    edges = torch.randn(3, 12, 12, 4)
    valid = torch.arange(12)[None, :] < torch.tensor([[10], [11], [12]])
    return x, edges, valid


@pytest.mark.parametrize("arch", ("gdn", "gdn2", "mlp", "attention"))
def test_reference_compatibility(arch):
    x, edges, valid = example()
    net = ChainSelector(arch, 7, 4)
    ref = Selector(arch, 7, 4)
    ref.load_state_dict(net.state_dict())
    a = select([net], x, edges, valid, 5)
    b = rollout([ref], x, edges, valid)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("arch", MODELS)
def test_invariance_validity_gradient(arch):
    x, edges, valid = example()
    net = ChainSelector(arch, 7, 4)
    actions, scores = select([net], x, edges, valid, 10)
    assert valid.gather(1, actions).all()
    assert all(len(torch.unique(row)) == 10 for row in actions)
    gold = (torch.arange(12) < 6).expand_as(valid)
    ce, aux = objectives(scores, actions, valid, gold)
    (ce + 0.25 * aux).backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        if name.startswith(("graph.", "gates.")):
            assert p.grad.abs().max() > 0, name
    p = torch.randperm(12)
    with torch.inference_mode():
        # Include arbitrary padded nodes, invalid edges and diagonal in the permutation.
        xn = x.masked_fill(~valid[:, :, None], 80)
        mask = valid[:, None, :] & valid[:, :, None] & ~torch.eye(12, dtype=torch.bool)
        en = edges.masked_fill(~mask[:, :, :, None], 99)
        a, z = select([net], xn[:, p], en[:, p][:, :, p], valid[:, p], 10)
        torch.testing.assert_close(p[a], actions)
        torch.testing.assert_close(z, scores[:, :, p], rtol=1e-4, atol=1e-5)


def test_graph_conditions_only_the_delta_coefficients():
    x, edges, valid = example()
    net = ChainSelector("graph_contrast", 7, 4)
    z = net.prepare(x)
    choice = torch.tensor([1, 3, 7])
    free = valid.scatter(1, choice[:, None], False)
    outgoing = pick(edges, choice)
    full, trace = net.commit(z, None, choice, outgoing, free, None, "full")
    plain, same = net.commit(z, None, choice, outgoing, free, None, "plain_gates")
    torch.testing.assert_close(trace, same)
    torch.testing.assert_close(plain, net.advance(z, None, choice))
    assert not torch.allclose(plain, full)
    k, v = (pick(part, choice) for part in z[3:5])
    msg = trace.numerator.sum(1) / (1 + trace.mass.sum(1))
    control = net.graph.modulate(pick(z[1], choice), msg)
    write = net.gates(control).reshape(3, 3, 2, 16)[:, 2].sigmoid()
    torch.testing.assert_close(full, k.unsqueeze(-1) * (write * v).unsqueeze(-2))
    state = torch.randn_like(full)
    decay, erase, _ = net.gates(control).reshape(3, 3, 2, 16).unbind(1)
    alpha = (-net.log_rate.exp() * torch.nn.functional.softplus(decay + net.offset)).exp()
    updated, _ = net.commit(z, state, choice, outgoing, free, None, "full")
    torch.testing.assert_close(updated, delta_step(state, k, v, alpha, erase.sigmoid(), write))


def test_inference_ablation_matches_retrained_architecture_before_optimization():
    x, edges, valid = example()
    full = ChainSelector("graph_contrast", 7, 4)
    ctrl = ChainSelector("score_only", 7, 4)
    ctrl.load_state_dict(full.state_dict())
    torch.testing.assert_close(
        select([full], x, edges, valid, 8, "plain_gates"), select([ctrl], x, edges, valid, 8)
    )
    _, zero = select([full], x, edges, valid, 8, "zero")
    _, last = select([full], x, edges, valid, 8, "last")
    _, main = select([full], x, edges, valid, 8)
    torch.testing.assert_close(main[:, 0], zero[:, 0])
    torch.testing.assert_close(main[:, :2], last[:, :2])
    assert not torch.allclose(main[:, 1], zero[:, 1])
    assert not torch.allclose(main[:, 2], last[:, 2])


def test_hard_contrast_by_hand():
    # 2 positives, 4 negatives and a high padded score. After the first pick
    # only one positive remains. Once both are selected the prefix contributes zero.
    z = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 90.0], [100.0, 2.0, 3.0, 4.0, 5.0, 6.0, 90.0], [1.0] * 7]],
        requires_grad=True,
    )
    valid = torch.tensor([[True] * 6 + [False]])
    gold = torch.tensor([[True] * 2 + [False] * 5])
    ce, hard = objectives(z, torch.tensor([[0, 1, 2]]), valid, gold)

    def mass(k):
        return math.log(1 + sum(math.exp((m - k) * 2) for m in (4, 5, 6)))

    assert hard.item() == pytest.approx((mass(1) + 3 * mass(2)) / 4)
    assert ce.item() == pytest.approx(
        (
            math.log(sum(math.exp(i) for i in range(1, 7)))
            - 1.5
            + math.log(sum(math.exp(i) for i in range(2, 7)))
            - 2
        )
        / 2
    )
    hard.backward()
    assert z.grad[0, 0, 2] == 0 and z.grad[0, 1, 0] == 0 and z.grad[0, 2].abs().sum() == 0
    assert z.grad[0, :, 6].abs().sum() == 0
    assert (z.grad[0, 0, :2] < 0).all() and (z.grad[0, 0, 3:6] > 0).all()


@pytest.mark.parametrize("positive", [True, False])
def test_empty_negative_or_positive_sets(positive):
    z = torch.randn(1, 3, 3, requires_grad=True)
    valid = torch.ones(1, 3, dtype=torch.bool)
    base, aux = objectives(z, torch.tensor([[0, 1, 2]]), valid, valid & positive)
    (base + aux).backward()
    assert torch.isfinite(z.grad).all() and aux.item() == 0
    if not positive:
        assert base.item() == 0

import json

import numpy as np
import pytest
import torch

from ..scaling import run as base
from . import compact
from . import run as banks


def small():
    return base.sample(3, 64, "unique", torch.Generator().manual_seed(7))


def test_address_uses_only_the_other_head():
    q = torch.randn(5, 2, 16)
    q[0] = 0.5
    q[1] = q[0]
    q[1, 0, :4] = -1
    route = banks.address(q, 16)
    assert route[:2].tolist() == [[15, 15], [15, 0]]
    assert not banks.address(q, 1).any()
    with pytest.raises(ValueError):
        banks.address(q, 7)


@pytest.mark.parametrize("kind", ["gdn", "gdn2", "delta"])
def test_one_bank_is_original(kind):
    d = small()
    m = base.load_model(base.ROOT, kind, 42) if kind != "delta" else None
    with torch.inference_mode():
        state = banks.delta_store(d.pairs, m, 1)
        orig = base.write(d.pairs, kind, m, base.initial(d.pairs, kind))
        torch.testing.assert_close(state.squeeze(2), orig)
        torch.testing.assert_close(
            banks.delta_read(state, d.queries), base.read(orig, d.queries, kind, 64)
        )
        assert state.numel() == banks.buffer(d.pairs, 1).numel()


def test_compact_last_tie_and_value_validation():
    pairs = small().pairs.clone()
    pairs[:, -1, 0] = pairs[:, 0, 0]
    pairs[:, -1, 1] = 0
    pairs[:, -1, 1, :, 3] = 1
    rec = compact.compress(pairs)
    assert rec.shape == (3, 64, 17)
    assert torch.all(compact.lookup(rec, pairs[:, :1, 0]) == 3)
    pairs[:, -1, 1, 1] = 0
    with pytest.raises(ValueError):
        compact.compress(pairs)


def test_replay():
    with np.load(banks.ROOT / "predictions.npz") as s:
        assert banks.summary(s) == json.loads((banks.ROOT / "summary.json").read_text())
    assert compact.evaluate() == json.loads((banks.ROOT / "compact.json").read_text())


def test_mixed_routes():
    from . import routing

    q = small().queries
    state = torch.randn(3, 2, 16, 16, 16)
    torch.testing.assert_close(
        routing.read(state, q, routing.routes(q, 1)), banks.delta_read(state, q)
    )
    for n in (2, 16):
        ids, weights = routing.routes(q, n)
        assert ids.shape == (*q.shape[:-1], n)
        assert torch.equal(ids[..., 0], banks.address(q, 16))
        assert torch.all(ids.sort().values.diff() > 0)
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        assert (weights >= 0).all()
    simple = (q.unsqueeze(-2) @ state.mean(2)[:, None]).squeeze(-2).mean(-2)
    torch.testing.assert_close(routing.read(state, q, routing.routes(q, 16, True)), simple)


def test_ablation_sums():
    from . import routing

    with np.load(routing.ARCHIVE) as x, np.load(banks.ROOT / "predictions.npz") as y:
        result = routing.summary(x, y)
    stored = json.loads(routing.TABLE.read_text())
    for name, row in result.items():
        assert row["accuracy"] == stored[name]["accuracy"]
        loss = 100 * (row["accuracy"]["exact_exact"] - row["accuracy"]["noisy_noisy"])
        assert loss == pytest.approx(row["loss_address"]["pp"] + row["loss_vector"]["pp"])


def test_latest_identical_key_for_noisy_queries_across_tiles():
    rng = torch.Generator().manual_seed(243)
    keys = torch.randn((3, 1024, 2, 16), generator=rng)
    positions = [0, 7, 17, 255, 503, 512, 1001, 1023]
    keys[:, positions] = keys[:, 0:1].clone()
    query = keys[:, 0:1] + 0.1 * torch.randn((3, 9, 2, 16), generator=rng)
    scores = compact.similarities(keys, query)
    torch.testing.assert_close(
        scores[:, :, positions], scores[:, :, :1].expand(-1, -1, len(positions)), atol=0, rtol=0
    )
    labels = torch.arange(1024).expand(3, -1)
    assert (compact.nearest(keys, labels, query) == 1023).all()

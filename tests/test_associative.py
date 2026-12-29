"""Structural tests for state edits, decoding, training labels and published rankings."""

import ast
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import assoc_fit, assoc_notebook, assoc_scores
from src.effdl.associative import ARCHS, STEPS, Selector, delta_step, rollout


def test_selective_erase_and_write_axes_reduce_to_scalar_rule():
    torch.manual_seed(7)
    state = torch.randn(2, 2, 4, 5, dtype=torch.double)
    k = torch.nn.functional.normalize(torch.randn(2, 2, 4, dtype=torch.double), dim=-1)
    v = torch.randn(2, 2, 5, dtype=torch.double)
    decay = torch.rand_like(k)
    erase, write = torch.rand_like(k), torch.rand_like(v)
    matrix = (torch.eye(4) - (k.unsqueeze(-1) @ (erase * k).unsqueeze(-2))) @ torch.diag_embed(
        decay
    )
    ref = matrix @ state + k.unsqueeze(-1) @ (write * v).unsqueeze(-2)
    torch.testing.assert_close(delta_step(state, k, v, decay, erase, write), ref)
    b = erase[..., :1]
    a = decay[..., :1]
    prev = state * a.unsqueeze(-1)
    old = (k.unsqueeze(-2) @ prev).squeeze(-2)
    expected = prev + (b * k).unsqueeze(-1) @ (v - old).unsqueeze(-2)
    torch.testing.assert_close(delta_step(state, k, v, a, b, b), expected)
    torch.testing.assert_close(
        delta_step(state, k, v, a.expand_as(k), b.expand_as(k), b.expand_as(v)), expected
    )


def fixture():
    x = torch.randn(3, 10, 7)
    links = torch.rand(3, 10, 10, 4)
    valid = torch.ones(3, 10, dtype=torch.bool)
    valid[:, -2:] = False
    return x, links, valid


@pytest.mark.parametrize("arch", ARCHS)
def test_rollout_blind_permutation_equivariant_and_no_shared_state(arch):
    torch.manual_seed(184)
    model = Selector(arch, 7, 4).eval()
    x, links, mask = fixture()
    with torch.inference_mode():
        choices, scores = rollout([model], x, links, mask)
        assert not (choices >= 8).any()
        assert (choices.sort(1).values.diff(dim=1) > 0).all()
        perm = torch.randperm(x.size(1))
        p, z = rollout([model], x[:, perm], links[:, perm][:, :, perm], mask[:, perm])
        torch.testing.assert_close(perm[p], choices)
        torch.testing.assert_close(z, scores[:, :, perm], atol=2e-6, rtol=1e-5)
        x[0].add_(1000)
        links[0].mul_(100)
        changed, _ = rollout([model], x, links, mask)
        torch.testing.assert_close(changed[1:], choices[1:])


@pytest.mark.parametrize("arch", ("attention", "gdn", "gdn2"))
def test_only_selected_rows_write_and_last_step_is_a_real_control(arch):
    torch.manual_seed(46)
    model = Selector(arch, 7, 4)
    x, e, mask = fixture()
    forced = torch.arange(STEPS)[None].repeat(len(x), 1)
    _, full = rollout([model], x, e, mask, teacher=forced)
    _, last = rollout([model], x, e, mask, teacher=forced, mode="last")
    _, empty = rollout([model], x, e, mask, teacher=forced, mode="zero")
    torch.testing.assert_close(full[:, 0], empty[:, 0])
    torch.testing.assert_close(full[:, :2], last[:, :2])
    assert not torch.allclose(full[:, 2:], last[:, 2:])
    assert not torch.allclose(full[:, 1:], empty[:, 1:])
    if arch == "gdn2":
        full[:, 4, 6].sum().backward()
        grad = model.gates.weight.grad.view(3, 2, 16, -1)
        assert torch.isfinite(grad).all() and (grad.abs().sum((1, 2, 3)) > 0).all()


def test_training_oracle_disappears_after_last_support():
    valid = np.ones((5, 8), bool)
    valid[:, -1] = False
    labels = valid.copy()
    labels[:, 3:] = False
    choices, targets = assoc_fit.traces(
        valid, labels, np.ones_like(labels, float), np.random.default_rng(42)
    )
    assert np.all(choices < 7)
    assert (np.diff(np.sort(choices, axis=1), axis=1) > 0).all()
    np.testing.assert_allclose(
        assoc_fit.online_targets(torch.tensor(choices), torch.tensor(labels)).numpy(), targets
    )
    picks = torch.arange(5)[None]
    actual = assoc_fit.online_targets(picks, torch.tensor(labels[:1]))
    assert actual[:, 3:].sum() == 0
    assert actual[0, 1, 0] == 0 and actual[0, 1, 2] == 0.5


def test_never_count_repeated_or_padded_choices():
    indices = np.arange(5)[None]
    valid = np.ones((1, 6), bool)
    valid[0, -1] = False
    for bad in (indices + 1, indices * 0, indices - 1):
        with pytest.raises(ValueError):
            assoc_scores.counts(bad, valid, valid)


def test_all_251_failures_and_91_misses_stay_in_the_denominator():
    for path in [
        assoc_scores.OUT,
        *[assoc_scores.OUT / k for k in ("online", "semantic", "no_links")],
    ]:
        rows = list(csv.DictReader((path / "multiq_audit.csv").read_text().splitlines()))
        summary = json.loads((path / "scores.json").read_text())["multiq"]["scores"]
        assert len(rows) == 1056
        assert sum(r["initial_status"] == "fixable" for r in rows) == 251
        assert sum(r["initial_status"] == "missing" for r in rows) == 91
        for model in ARCHS:
            assert not any(int(r[model]) for r in rows if r["initial_status"] == "missing")
            result = summary[model]
            assert result["all5"] == 714 + result["recovered"] - result["lost"]
            assert sum(int(r[model]) for r in rows) == result["all5"]


def test_standalone_notebook_embeds_exact_project_modules_and_no_text_examples():
    book = json.loads(assoc_notebook.BOOK.read_text())
    sources = ["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code"]
    for s in sources:
        compile(s, "notebook", "exec")
    for path, source in zip(
        ("src/effdl/associative.py", "scripts/assoc_triton.py", "scripts/assoc_speed.py"),
        sources[1:4],
        strict=True,
    ):
        assert Path(path).read_text() in source
    encoded = ast.literal_eval(ast.parse(sources[4]).body[0].value.args[0])
    with np.load(io.BytesIO(base64.b64decode(encoded)), allow_pickle=False) as pack:
        assert pack["multiq.x"].shape[:2] == (32, 50)
        assert pack["musique.x"].shape[:2] == (32, 20)
        assert all(pack[k].dtype.kind in "bfiu" for k in pack.files)
    timing = json.loads((assoc_fit.OUT / "benchmark_mps.json").read_text())
    assert timing["kernel"] is None
    assert len(timing["selection"]["rows"]) == 20
    for record in timing["selection"]["rows"]:
        assert record["changed_vs_mps_archive"] == 0 and record["eager"]["torch"]["p50_ms"] > 0


def test_prediction_without_labels_or_a_feature_cache():
    from scripts.assoc_select import DocumentSelector

    selector = DocumentSelector("multiq", "gdn2", variant="online")
    batch = 2
    x = np.zeros((batch, 7, len(selector.names)), np.float32)
    edges = np.zeros((batch, 7, 7, len(selector.edges)), np.float32)
    valid = np.ones((batch, 7), bool)
    valid[:, 1] = False
    picks = selector.select(x, edges, valid)
    assert picks.shape == (batch, 5)
    assert (np.diff(np.sort(picks, axis=1), axis=1) > 0).all() and (picks != 1).all()
    with pytest.raises(ValueError):
        selector.select(x, edges, ~valid)

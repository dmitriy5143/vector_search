"""Small fixed decision matrices. No downloads or model inference."""

import csv
import io
import json

import numpy as np
import pytest

from scripts import chain_scores as scoring


def example(task, lengths):
    n = len(lengths)
    b = scoring.STEPS[task]
    gold = np.arange(b + 3)[None, :] < np.asarray(lengths)[:, None]
    valid = np.ones_like(gold)
    valid[:, -1] = False
    top = np.tile(np.arange(b), (n, 1))
    data = {"rows": np.arange(n), "group": np.arange(n), "valid": valid, "gold": gold}
    if task == "proof":
        data["depth"] = np.arange(n) % 2 + 4
    else:
        data["initial"] = top.copy()
    if task == "musique":
        data["fresh_support"] = np.arange(n) % 2 == 0
    data.update({k: top.copy() for k in scoring.CONTROLS})
    data.update({k: np.tile(top, (4, 1, 1)) for k in scoring.MODELS})
    return data


def test_multiq_incomplete_pool_and_old_error_accounting():
    d = example("multiq", [2, 1, 2])
    d["initial"][2, 0] = 5
    d[scoring.MAIN][-1, 0, 0] = 5
    d[scoring.MAIN][-1, 2, [0, 4]] = [4, 0]
    report, success = scoring.evaluate("multiq", d)
    score = report["scores"][scoring.MAIN]
    assert (score["all"], score["lost"], score["recovered"]) == (1, 1, 1)
    assert score["individual"] == [2] * 3
    assert score["recall"] == pytest.approx(2 / 3)
    assert score["tight_all"] == 0
    assert score["tight_recall"] == pytest.approx(0.5)
    assert report["slices"]["missing"]["scores"][scoring.MAIN]["all"] == 0
    table = list(csv.DictReader(io.StringIO(scoring.ledger(d, success))))
    assert [r["initial_status"] for r in table] == ["correct", "missing", "fixable"]
    assert [r[scoring.MAIN] for r in table] == ["0", "0", "1"]


def test_musique_fresh_and_long_slices_and_unweighted_recall():
    d = example("musique", [2, 3, 4])
    d["last"][2, 0] = 5
    report, _ = scoring.evaluate("musique", d)
    assert report["slices"]["fresh_support"]["n"] == 2
    assert report["slices"]["three_plus"]["scores"]["last"]["all"] == 1
    assert report["scores"]["last"]["recall"] == pytest.approx(11 / 12)
    assert report["paired"]["last"]["changed_sets"] == 1
    assert "p" not in report["paired"]["graph_attention"]


@pytest.mark.parametrize("kind", ["duplicate", "padded", "shape", "negative", "seed"])
def test_invalid_predictions_rejected(kind):
    d = example("proof", [6, 8])
    if kind == "shape":
        d["zero"] = d["zero"][:, :-1]
    elif kind == "seed":
        d["graph_mlp"][0, 0, 0] = 18
    else:
        d["zero"][0, 0] = {"duplicate": 1, "padded": 10, "negative": -1}[kind]
    with pytest.raises(ValueError):
        scoring.evaluate("proof", d)


def test_grouped_sign_flips_and_control_changes():
    d = example("proof", [6, 6, 7, 8])
    d["group"][:] = [1, 1, 2, 2]
    d["graph_attention"][-1, :, 0] = 8
    d["plain_gates"][:, [0, 1]] = d["plain_gates"][:, [1, 0]]
    report, _ = scoring.evaluate("proof", d)
    pair = report["paired"]["graph_attention"]
    assert pair["p"] == pytest.approx(0.5)  # two sign flips, not four
    assert pair["wins"] == 4 and pair["losses"] == 0
    assert pair["ci95"] == [1, 1]
    assert report["paired"]["plain_gates"]["changed_sets"] == 0
    assert report["paired"]["plain_gates"]["changed_orders"] == 4
    assert report["slices"]["depth_5"]["n"] == 2
    assert report["slices"]["support_8"]["n"] == 1


def test_bfs_has_to_recover_path_immediately():
    d = example("external", [5, 6, 9, 10])
    d["initial"][0, [0, 5]] = [5, 0]
    with pytest.raises(ValueError, match="BFS"):
        scoring.evaluate("external", d)


def test_holm_family_and_prespecified_thresholds():
    ps = iter([0.001, 0.002, 0.003, 0.007, 0.02, 0.05])
    family = {
        t: {"paired": {r: {"p": next(ps), "delta": 0.01} for r in scoring.RIVALS}}
        for t in scoring.BENCHMARKS
    }
    scoring.adjust(family)
    adjusted = [p["p_holm"] for rep in family.values() for p in rep["paired"].values()]
    np.testing.assert_allclose(adjusted, [0.006, 0.01, 0.012, 0.021, 0.04, 0.05])
    assert family["external"]["passes"] and not family["proof"]["passes"]
    family["external"]["paired"]["gdn2"]["delta"] = 0.009
    scoring.adjust(family)
    assert not family["external"]["passes"]


def test_cli_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(scoring, "OUT", tmp_path)
    monkeypatch.setattr(scoring, "check_source", lambda *_: None)
    for task, lengths in {
        "multiq": [2] * 965 + [1] * 91,
        "musique": [2, 3, 4],
        "external": [5, 10],
        "proof": [6, 8],
    }.items():
        d = example(task, lengths)
        if task == "multiq":
            d["initial"][714:965, 0] = 5
            d["group"] = d["group"] % 5
        np.savez(tmp_path / f"{task}.npz", **d)
    scoring.run()
    scoring.run(verify=True)
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert scores["multiq"]["scores"]["gdn2"]["recovered"] == 251
    assert not scores["proof"]["passes"]
    (tmp_path / "multiq_audit.csv").write_text("stale")
    with pytest.raises(ValueError, match="multiq_audit"):
        scoring.run(verify=True)

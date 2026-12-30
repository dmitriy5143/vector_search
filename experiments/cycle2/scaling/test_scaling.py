"""Small independent checks. Run explicitly from the repository root."""

import json

import pytest
import torch

from experiments.cycle2.scaling import notebook, run


@pytest.mark.parametrize("mode", run.MODES)
def test_ground_truth_is_last_assignment(mode):
    test = run.evaluation_batch(64, mode, streams=4)
    for pairs, queries, labels, age, changed in zip(*test, strict=True):
        keys, values = pairs.unbind(1)
        for q, label, delay, update in zip(queries, labels, age, changed, strict=True):
            matches = (keys == q).all(-1).all(-1).nonzero().flatten()
            assert len(matches) == (4 if mode == "overwrite" else 1)
            latest = matches[-1]
            assert values[latest, 0].argmax() == label
            assert len(keys) - 1 - latest == delay
            assert bool(update) == (len(matches) > 1 and values[matches[-2], 0].argmax() != label)


def test_same_key_revised_values():
    pairs = torch.zeros(1, 9, 2, 2, 16)
    pairs[:, :, 0, :, 3] = 1
    pairs[:, :8, 1, :, 0] = 1
    pairs[:, 8, 1, :, 1] = 1
    query = pairs[:, :1, 0]
    for method in ("attention", "fresh", "ring8", "delta"):
        state = run.write(pairs, method, None, run.initial(pairs, method))
        outcome = run.read(state, query, method, 9).argmax(-1)
        assert outcome.item() == (0 if method == "attention" else 1)


@pytest.mark.parametrize("arch", run.TRAINED)
def test_projection_and_streaming_agree(arch):
    test = run.evaluation_batch(32, "overwrite", streams=3)
    model = run.load_model(run.ROOT, arch, 42)
    state = run.initial(test.pairs, arch)
    sequential = run.write(test.pairs, arch, model, state)
    batch = run.write(test.pairs, arch, model, state, train=True)
    torch.testing.assert_close(batch, sequential, rtol=1e-5, atol=2e-6)
    assert sequential.untyped_storage().nbytes() == 3 * 2048


def test_matched_parameter_count():
    counts = [sum(p.numel() for p in run.Gates(m).parameters()) for m in run.TRAINED]
    assert counts == [198, 4706, 4723]


def test_cpu_timing_rows():
    blob = json.loads((run.ROOT / "cpu.json").read_text())
    rows = run.summarize(blob)
    assert len(rows) == len(run.METHODS) * len(run.LENGTHS) * len(run.MODES)
    assert rows == json.loads((run.ROOT / "cpu_summary.json").read_text())
    blob["rows"][0][3] += 1
    with pytest.raises(ValueError):
        run.summarize(blob)


def test_standalone_notebook_uses_archived_inputs():
    assert notebook.notebook() == json.loads((run.ROOT / "scaling_gpu.ipynb").read_text())


def test_cuda_rows_and_measured_sources():
    blob = json.loads((run.ROOT / "cuda.json").read_text())
    assert blob["device"] == "cuda"
    assert blob["processor"] == "Tesla T4"
    assert blob["algorithm_sha256"] == run.digest(run.ROOT / "run.py")
    assert blob["delta_sha256"] == run.digest(notebook.MEMORY)
    assert blob["weights_sha256"] == run.digest(run.ROOT / "weights.npz")
    assert run.summarize(blob) == json.loads((run.ROOT / "cuda_summary.json").read_text())
    blob["rows"][0][5] = 1
    with pytest.raises(ValueError):
        run.summarize(blob)


def test_temperature_checks_use_different_keys():
    from experiments.cycle2.scaling import temperature

    for mode in run.MODES:
        first = run.evaluation_batch(64, mode, 1)
        second = temperature.sample(
            1, 64, mode, torch.Generator().manual_seed(1100640 + run.MODES.index(mode))
        )
        assert not torch.equal(first.pairs, second.pairs)


def test_prediction_archive_and_temperature_summaries():
    import numpy as np

    for filename, scores, keys in [
        ("predictions.npz", "quality.json", run.METHODS),
        (
            "temperature_predictions.npz",
            "temperature.json",
            ("gdn", "gdn_scaled", "gdn2", "gdn2_scaled"),
        ),
    ]:
        with np.load(run.ROOT / filename, allow_pickle=False) as archive:
            for row in json.loads((run.ROOT / scores).read_text())["rows"]:
                prefix = f"{row['mode']}_{row['length']}_"
                labels = archive[prefix + "labels"]
                assert labels.shape == (run.STREAMS, run.NQUERY)
                for key in keys:
                    answers = archive[prefix + key]
                    assert row[key]["accuracy"] == float((answers == labels).mean())


def test_figure_has_current_metrics():
    from experiments.cycle2.scaling import chart

    assert chart.chart() == (run.ROOT / "scaling.svg").read_text()

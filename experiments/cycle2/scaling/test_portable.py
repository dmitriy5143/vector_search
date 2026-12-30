import json

import numpy as np
import pytest
import torch

from experiments.cycle2.scaling import portable, run


def test_fp32_ambiguity_is_local_to_near_maxima():
    z = torch.tensor([[[0.49999997, 0.5, 0.0], [0.2, 0.65, 0.15]]])
    a = z.argmax(-1).numpy()
    old = np.array([[0, 1]])
    assert portable.verify_choices(z, old, a)[0] == 1
    for bad in ([[2, 1]], [[0, 0]], [[1, 8]]):
        with pytest.raises(ValueError):
            portable.verify_choices(z, np.array(bad), a)
    with pytest.raises(AssertionError):
        portable.verify_choices(z, old, old)
    with pytest.raises(ValueError):
        portable.verify_choices(z * float("nan"), old, a)


def test_published_attention_row_reconstructed_from_predictions():
    table = json.loads((run.ROOT / "quality.json").read_text())
    with np.load(run.ROOT / "predictions.npz") as x:
        for row in table["rows"]:
            key = f"{row['mode']}_{row['length']}_"
            fresh = {k: v for k, v in row.items() if k not in ("attention", "passes_1pp")}
            portable.archived_attention(
                fresh,
                *(x[key + k] for k in ("attention", "labels", "age", "changed")),
                table["age_bins_half_open"],
            )
            assert fresh == row


def test_gate_reduction_is_separate_from_accuracy():
    portable.check_means({"mean_erase": [0.10000001]}, {"mean_erase": [0.1]})
    for key, value in (("accuracy", 0.10000001), ("mean_erase", 0.1001)):
        with pytest.raises(ValueError):
            portable.check_means({key: value}, {key: 0.1})


def test_choice_interval_distinguishes_irrelevant_ties():
    from experiments.cycle2.scaling.ties import bounds

    z = torch.tensor([[0.5, 0.5, 0.0], [0.2, 0.2, 0.6], [0.5, 0.5, 0.0], [0.5, 0.49999997, 0.0]])
    counts = bounds(z, torch.tensor([1, 2, 2, 0]))
    assert counts == {
        "queries": 4,
        "exact_ties": 2,
        "within_atol": 3,
        "minimum": 1,
        "argmax": 2,
        "maximum": 3,
    }


def test_cpu_logits_need_two_sided_agreement():
    a = torch.tensor([[[0.50000006, 0.5, 0.0]]])
    b = a[:, :, [1, 0, 2]]
    np.testing.assert_array_equal(portable.check_logits("tie", a, b.numpy()), [[1]])
    with pytest.raises(AssertionError):
        portable.check_logits("wrong_tail", a, (b + torch.tensor([0.0, 0.0, 0.1])).numpy())
    with pytest.raises(ValueError):
        portable.check_logits(
            "one_sided",
            torch.tensor([[[1.0, 1.0, 0.0]]]),
            np.array([[[1.0, 1.000003, 0.0]]], dtype=np.float32),
        )

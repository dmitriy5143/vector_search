"""Small checks for M fold isolation, overlap accounting and the post-hoc subset."""

import json

import numpy as np
import pytest

from experiments.cycle2.longmem import adapt, adapt_input
from experiments.cycle2.longmem import benchmark as b


def test_repeated_training_negatives_are_reported_but_positives_abort():
    checks = [
        {
            "query": {f"query-{i}"},
            "gold_ids": {str(i)},
            "gold_text": {f"text-{i}"},
            "other_text": set(),
            "candidate_negatives": set(),
        }
        for i in range(5)
    ]
    checks[1]["other_text"] = {"text-0", "text-3"}
    checks[1]["candidate_negatives"] = {"text-0"}
    seen, audit = adapt_input.overlaps(checks, np.arange(5))
    assert seen[:, 0].tolist() == [True, False, False, True, False]
    assert seen[:, 1].tolist() == [True, False, False, False, False]
    assert audit.shape == (5, len(adapt_input.COLUMNS))
    checks[1]["gold_text"] = {"text-0"}
    with pytest.raises(ValueError, match="group overlap"):
        adapt_input.overlaps(checks, np.arange(5))


def test_fixed_losses_and_archive():
    rows = adapt_input.reference()
    outputs = json.loads((b.HERE / "adapt_predictions.json").read_text())
    summary = json.loads((b.HERE / "adapt_summary.json").read_text())
    assert adapt.summarize(rows, outputs) == summary
    assert summary["lost50"]["n"] == 50
    assert summary["lost50"]["methods"][adapt.PRIMARY]["transfer_complete5"] == 0
    for name in (
        "all",
        "lost50",
        "unambiguous",
        "unseen_candidates",
        "unseen_history",
        "unseen_both_candidates",
        "unseen_both_history",
    ):
        s = summary[name]
        for result in s.get("methods", {}).values():
            baseline = {
                "vs_transfer_same": result["transfer_complete5"],
                "vs_transfer_gdn2": s["methods"][adapt.PRIMARY]["transfer_complete5"],
                "vs_us": s["us_complete5"],
            }
            assert result["complete5"] <= result["upper_complete5"]
            for key, n in baseline.items():
                assert result["complete5"] - n == result[key]["wins"] - result[key]["losses"]

import pytest

from src.experiment.verify import reference_coverage


def test_filter_finds_case_and_punctuation_variants_but_cannot_invent_source():
    questions = [
        {"id": i, "answers": {"text": [a]}}
        for i, a in enumerate(["слово", "СЛОВО", "слово.", "другое"])
    ]
    assert reference_coverage(["слово"], questions, [0] * 4) == {
        "exact": 1,
        "case_only": 1,
        "formatting": 1,
        "unmatched": 1,
    }
    with pytest.raises(ValueError):
        reference_coverage(["слово"], questions, [0])

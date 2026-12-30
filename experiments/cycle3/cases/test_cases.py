"""Regression checks for the frozen case study, independent of cycle 3 inference."""

from collections import Counter
from fractions import Fraction

import pytest

from . import audit


@pytest.fixture(scope="module")
def all_items():
    return audit.collect()


def test_declared_query_groups(all_items):
    assert len(all_items) == 300
    assert sum(map(len, all_items.values())) == 339
    assert max(map(len, all_items.values())) == 5
    misses = {q: items for q, items in all_items.items() if not audit.count(items, "primary_10", 5)}
    assert len(misses) == 64
    assert sum(map(len, misses.values())) == 73
    assert len({x["did"] for items in misses.values() for x in items}) == 63
    assert {q for q, items in misses.items() if not items[0]["routed"]} == {"303", "1179"}
    assert Counter(map(audit.classify, misses.values())) == {
        "in10": 19,
        "deep": 10,
        "cut": 7,
        "absent": 28,
    }
    partial = {
        q for q, items in all_items.items() if 0 < audit.count(items, "primary_10", 10) < len(items)
    }
    assert partial & misses.keys() == {"36", "1132"}
    assert partial - misses.keys() == {"133", "275", "540"}


def test_rank_limits_and_ceilings(all_items):
    for items in all_items.values():
        for pair in items:
            assert (pair["bge"] is None) == ((pair["blend_50"] or 51) > pair["pool"])
            assert (pair["primary_10"] is None) == ((pair["bge"] or 51) > 10)
            if (pair["bge"] or 51) > 5:
                assert pair["primary_10"] == (pair["bge"] if (pair["bge"] or 51) <= 10 else None)
    assert audit.coverage(all_items, "primary_10", 10) == Fraction(7589, 9000)
    assert audit.coverage(all_items, "bge", 16) == Fraction(3892, 4500)
    assert audit.coverage(all_items, "bge", 50) == Fraction(3952, 4500)
    assert audit.coverage(all_items, "blend_50", 50) == Fraction(809, 900)


def test_published_tables(all_items):
    for name, content in audit.render(all_items).items():
        assert (audit.HERE / name).read_text(encoding="utf-8") == content


@pytest.mark.parametrize("entries", ["", "2\tok\n", "1\t\n", "1\tok\n1\tdup\n"])
def test_bad_notes_are_rejected(tmp_path, entries):
    path = tmp_path / "notes.tsv"
    path.write_text("qid\tobservation\n" + entries, encoding="utf-8")
    with pytest.raises(ValueError):
        audit.load_notes(path, {"1"})

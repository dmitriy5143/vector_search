"""Post-ranking audit. The original source pair and predictions must stay immutable."""

import json

import numpy as np
import pytest

from scripts import assoc_alternatives as audit


def test_span_is_an_exact_sequence():
    text = audit.words("Ёлка — город, район.")
    assert audit.includes(text, audit.words("елка ГОРОД"))
    assert not audit.includes(text, audit.words("городок"))
    assert not audit.includes(text, audit.words("ёлка район"))
    assert not audit.includes(text, audit.words("ёлки"))
    assert not audit.includes(text, ())


def test_heading_requires_full_prefix():
    assert audit.header("Северо-Запад (край)") == audit.header("Северо-Запад — регион")
    assert audit.header("Северный Бор, район") != audit.header("Бор (город)")
    assert not audit.header("— неизвестное начало")
    assert not audit.header(" ".join(["лишнее"] * 9) + " — текст")


def test_requires_exact_support_and_both_matches_in_same_alternative():
    docs = [
        "Берег — в городе заседает местная дума.",
        "История — старые рукописи описывают Берег.",
        "Берег (город) — местная дума избрана осенью.",
        "Берег, город у реки.",
        "Береговой — город, местная дума созвана весной.",
        "Лес — зелёная территория.",
    ]
    chosen = np.array([[[1, 2]], [[3, 4]], [[1, 3]], [[1, 4]], [[1, 0]], [[2, 5]]])
    data = {
        "selected": chosen,
        "gold": np.array([[0, 1]]),
        "near_slice": np.array([False]),
        **audit.inspect(docs, ["местная дума"], np.array([[0, 1]]), chosen),
    }
    out = audit.flags(data)
    assert out["alternative"].ravel().tolist() == [True, False, False, False, False, False]
    assert out["strict"].ravel().tolist() == [False, False, False, False, True, False]
    # The title and answer co-occur across two documents, never inside a single one.
    selected = np.array([[[1, 3, 4]]])
    changed = {
        **data,
        "selected": selected,
        **audit.inspect(docs, ["местная дума"], data["gold"], selected),
    }
    assert not audit.flags(changed)["alternative"].any()
    data["same_title"][0, 0, 0] = data["answer_hit"][0, 0, 0] = True
    with pytest.raises(ValueError):
        audit.flags(data)


def test_archive_is_numeric_and_replays_frozen_methods():
    with np.load(audit.FILE, allow_pickle=False) as archive:
        data = dict(archive)
    assert all(v.dtype.kind in "biu" for v in data.values())
    for k, v in audit.frozen().items():
        np.testing.assert_array_equal(data[k], v, strict=True)
    report = audit.summarize(data)
    assert report == json.loads(audit.REPORT.read_text())
    first = report["initial"]["initial_251"]
    assert (first["alternative"], first["near_selected"], first["alternative_itself_near"]) == (
        186,
        104,
        95,
    )
    for entry in report.values():
        for key in ["n", "alternative", "same_title", "near_selected"]:
            assert (
                entry["missed_in_pool"][key]
                == entry["still_missed"][key] + entry["new_losses"][key]
            )
            assert (
                entry["all_misses"][key]
                == entry["missed_in_pool"][key] + entry["outside_pool"][key]
            )

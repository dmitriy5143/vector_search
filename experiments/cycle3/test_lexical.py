import numpy as np
import pytest

from experiments.cycle3.lexical import normalize, score


def test_identifier_equivalence():
    for variants in [
        ("Р53", "p53", "P-53"),
        ("ИЛ–6", "il6", "Interleukin 6", "интерлейкин‑6"),
        ("ДНК", "DNA"),
        ("β-катенин", "Бета катенин"),
        ("Клетки CD4⁺", "кле́тки СD4+"),
    ]:
        assert len(set(map(normalize, variants))) == 1
    assert normalize("в 1990 году") == "в 1990 году"
    assert normalize("IL6") != normalize("IL7")
    assert normalize("Метка") == "метка"


def test_title_weight_and_stemming():
    titles = ["белок", "нейрон"]
    bodies = ["нейрон", "белок"]
    queries = ["белка", "нейронов"]
    v = score(titles, bodies, queries)
    assert v.dtype == np.float32 and v.shape == (2, 2)
    assert v.argmax(axis=1).tolist() == [0, 1]


def test_character_channel_and_unknowns():
    v = score(["", ""], ["фоторецепторы", "антиген"], ["фоторецепт", "", "zzz"])
    assert v[0, 0] > v[0, 1] and np.all(v[1:] == 0)
    assert np.isfinite(v).all()


def test_order_independence_and_disjoint_queries():
    titles = ["IL6", "IL17", "ДНК"]
    bodies = ["первый", "", "третий"]
    a = score(titles, bodies, ["ИЛ-6"])
    b = score(titles[::-1], bodies[::-1], ["другой запрос", "ИЛ-6"])
    np.testing.assert_allclose(a[0], b[1, ::-1], rtol=1e-6)
    assert a.argmax() == 0


def test_edge_cases():
    with pytest.raises(ValueError):
        score(["a"], [], [])
    assert score([], [], ["text"]).shape == (1, 0)
    assert score(["a"], ["b"], []).shape == (0, 1)
    assert score([""], [""], ["a"]).item() == 0
    assert score(["x"], [""], ["x"]).item() > 0

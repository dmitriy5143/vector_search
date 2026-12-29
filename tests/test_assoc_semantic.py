import numpy as np

from scripts import assoc_semantic as features

DOCS = [
    "Ученый — родился в Сибири, по профессии зоолог.",
    "Зоология — наука о животных.",
    "Карта — графическое изображение.",
    "Музыка — вид искусства.",
]
TITLES = [features.sections(doc)[0] for doc in DOCS]


def test_title_and_sentence_views():
    text = "Марс (планета) — мир. Южный полюс. Планета. Ветер. Горы."
    title, first, last = features.sections(text)
    assert title == "Марс"
    assert first == "Марс (планета) — мир. Южный полюс."
    assert last == "Планета. Ветер. Горы."


def test_residual_keeps_words_in_order_and_copes_with_empty_remainder():
    assert features.residual("Какая карта Сибири?", "Карты Сибири") == ("Какая", 1 / 3)
    assert features.residual("Планета?", "Планета Марс") == ("", 0.0)


def test_lowercase_link_is_directional_and_excludes_question_prefix():
    ids = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    direct, reverse, partial, tail = features.morphology(
        DOCS, ["Кто?", "Где жил зоолог?"], ids, TITLES
    )
    assert direct[0, 0, 1] > 0 and direct[0, 1, 0] == 0
    assert partial[0, 0, 1] == direct[0, 0, 1]
    assert tail[0, 0, 1] > direct[0, 0, 1]
    assert direct[1, 0, 1] == 0
    np.testing.assert_array_equal(reverse, direct.transpose(0, 2, 1))
    assert not direct.diagonal(axis1=1, axis2=2).any()


def test_candidate_order_is_only_used_for_indexing():
    perm = np.array([2, 0, 3, 1])
    ids = np.stack((np.arange(4), perm))
    for matrix in features.morphology(DOCS, ["Я", "Я"], ids, TITLES):
        np.testing.assert_array_equal(matrix[1], matrix[0][perm][:, perm])

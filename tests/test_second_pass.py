import json

import numpy as np

from scripts import memory_dashboard, second_pass


def test_no_query_name_or_self_loop():
    docs = [
        "Турист посетил Павловск.",
        "Павловск привлекает гостей.",
        "Летняя поездка в Павловск.",
        "Лес",
    ]
    graph = second_pass.mentions(docs, ["Куда приехал турист?", "Павловск"], [0, 0])
    assert graph[0, 0] == graph[1, 0] == 0
    assert graph[0, 1] > graph[0, 2] > graph[0, 3]
    assert not graph[1].any()


def test_keep_slot_count_and_rank_order():
    mix = np.array([[5.0, 9.0, 8.0, 1.0, 0.0, 4.0, 3.0]])
    signal = np.array([[1.0, -1.0, -1.0, 8.0, 0.0, 0.0, 9.0]])
    np.testing.assert_array_equal(second_pass.combine(mix, signal, 2), [[1, 2, 6, 3]])
    np.testing.assert_array_equal(
        second_pass.combine(mix, np.zeros_like(signal), 2), [[1, 2, 0, 5]]
    )


def test_second_pass_archive():
    with np.load(second_pass.FILE) as stored:
        assert second_pass.summary(stored) == json.loads(second_pass.REPORT.read_text())["results"]


def test_dashboard_is_offline_and_current():
    generated = memory_dashboard.render()
    assert generated == memory_dashboard.OUTPUT.read_text()
    assert "__MEMORY_DATA__" not in generated and "https://" not in generated

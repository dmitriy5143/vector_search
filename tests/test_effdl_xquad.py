import numpy as np
import pytest

from scripts.effdl_infer import sort_selected, unanimous
from src.effdl import route_controls, xquad_route


def test_three_heads_and_disagreement():
    z = np.zeros((3, 4, 5))
    z[:, :, 0] = 2
    z[1, 2, 3] = 3
    z[:, 3, 1] = 4
    np.testing.assert_array_equal(unanimous(z), [False, False, True, True])
    with pytest.raises(ValueError):
        unanimous(z[:2])
    with pytest.raises(ValueError):
        unanimous(z * np.nan)
    wide = np.tile(np.arange(10), (7, 1))
    result = wide.copy()
    result[:, :5] = result[:, 4::-1]
    rows = np.array([0, 2, 5, 6])
    one, used = route_controls.policy(wide, result, rows, z, "mean")
    two, more = route_controls.policy(wide, result, rows, z, "unanimous")
    assert used.tolist() == [6] and more.tolist() == [5, 6]
    assert one[5, 0] == 0 and two[5, 0] == 4
    replace, skip, called = xquad_route.apply(wide, result, rows, z.mean(axis=0))
    np.testing.assert_array_equal(skip, one)
    np.testing.assert_array_equal(called, used)
    assert replace[6, 0] == 1
    np.testing.assert_array_equal(replace[:, 5:], wide[:, 5:])
    np.testing.assert_array_equal(two, sort_selected(wide, more, np.tile(np.arange(5), (2, 1))))


def test_rank_only_baseline_has_equal_budget():
    wide = np.tile(np.arange(10), (6, 1))
    inv = wide[:, ::-1]
    out, ids = route_controls.by_budget(
        wide, inv, np.array([1, 3, 4, 5]), np.array([3, 1, 1, 0]), 2
    )
    assert ids.tolist() == [5, 3]
    assert out[:, 0].tolist() == [0, 0, 0, 9, 0, 9]
    with pytest.raises(ValueError):
        route_controls.by_budget(wide, inv, np.array([1]), np.array([1]), 2)


def test_xquad_ensemble_saved_evidence():
    xquad_route.verify()
    route_controls.audit(verify=True)

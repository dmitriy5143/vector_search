import numpy as np
import pytest

from scripts.memory_ceiling import audit, candidate_coverage


def synthetic(rows):
    # Six distinct causes in order, followed by one already correct answer.
    ids = np.tile(np.arange(6), (7, 1))
    gold = np.array([1, 5, 2, 0, 1, 0, 0])
    b = np.tile([5.0, 1.0, 0.0, 0.0, 0.0], (6, 1))
    q = b.copy()
    # Strong Qwen displaces the true BGE leader, the gate cannot veto it.
    b[2] = [1, 1, 1, 1, 1]
    q[2] = [0, 5, 0, 0, 0]
    # Weak Qwen preferences open two gates. GDN declines a good swap, then accepts a bad one.
    q[3:5] = [0, 1, 0, 0, 0]
    z = np.tile([2.0, 1.0, 0.0, 0.0, 0.0], (3, 6, 1))
    z[:, 4, 1] = 4
    return audit(
        ids,
        gold,
        rows,
        b,
        q,
        dict.fromkeys(("gdn", "mha", "la", "mlp", "hybrid"), z),
        np.arange(7) + 10,
    )


def test_disjoint_misses_and_action_upper_bounds():
    block = synthetic(np.arange(1, 7))
    assert block["miss_indices"] == {
        "outside_route": [10],
        "missing_top5": [11],
        "neither_leader_nor_pool": [12],
        "blocked_by_gate": [13],
        "verifier_error": [14, 15],
    }
    assert block["gate_open"] == 2
    assert block["actual_hits"] == 1
    assert block["oracle_hits"] == {
        "current_gate": 3,
        "bge_or_qwen_or_pool": 4,
        "routed_top5": 5,
        "global_top5": 6,
    }


def test_repeated_rows_rejected():
    with pytest.raises(ValueError, match="routed rows"):
        synthetic(np.ones(6, dtype=int))


def test_pre_bge_ranks_are_independent_of_reranking():
    ids = np.tile(np.arange(50), (4, 1))
    logits = np.zeros((4, 6))
    logits[0, 5] = 3
    report = candidate_coverage(ids, logits, np.array([5, 5, 7, 30]))
    assert report["bge_top5"] == 1
    assert report["pre_bge_coverage"] == {"6": 2, "10": 3, "20": 3, "50": 4}

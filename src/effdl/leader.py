"""Fixed, label-free checks of the proposed Qwen winner in a BGE-sorted shortlist."""

import numpy as np

from .gdn_xquad import probabilities

ARCH = {
    "gdn": "gated_deltanet",
    "mha": "full_attn",
    "la": "linear_attn",
    "mlp": "pointwise",
    "hybrid": "hybrid",
}
CONTROLS = {
    "check": "bge_gap",
    "signed": "bge_gap",
    "vote": "odds",
    "unanimous": "qwen",
    "pool": "pool2",
}


def decisions(b, q, z=None):
    """Candidate indices, not document IDs. Last axis follows BGE order."""
    b = np.asarray(b, dtype=float)
    q = np.asarray(q, dtype=float)
    if (
        b.ndim != 2
        or b.shape[1] != 5
        or q.shape != b.shape
        or not np.isfinite([b, q]).all()
        or (np.diff(b, axis=1) > 0).any()
    ):
        raise ValueError("Expected finite Qwen scores and sorted BGE logits, both [N, 5]")
    i = np.arange(len(q))
    j = q.argmax(1)
    lead = q[i, j] - q[:, 0]
    cost = b[:, 0] - b[i, j]
    high = lead > np.log(10.0)
    pool = probabilities(b) + probabilities(q)
    if z is None:
        return {"qwen": j, "bge_gap": j * (lead > cost), "odds": j * high, "pool2": pool.argmax(1)}
    z = np.asarray(z, dtype=float)
    if z.shape not in ((1, len(i), 5), (3, len(i), 5)) or not np.isfinite(z).all():
        raise ValueError("Expected one or three aligned finite document signals")
    diff = z[:, :, 0] - z[:, i, j]
    d = diff.mean(0)
    return {
        "check": j * (lead > cost + np.maximum(d, 0)),
        "signed": j * (lead > cost + d),
        "vote": j * ((np.mean(diff < 0, axis=0) > 0.5) | high),
        "unanimous": j * ~np.all(diff > 0, axis=0),
        "pool": (pool + probabilities(z).mean(0)).argmax(1),
    }


def promote(wide, used, choice):
    """Stable move-to-front of one element, leaving all other ranks in BGE order."""
    if len(used) != len(np.unique(used)) or (
        len(used) and (used.min() < 0 or used.max() >= len(wide))
    ):
        raise ValueError("Invalid selected rows")
    if (
        choice.shape != (len(used),)
        or not np.issubdtype(choice.dtype, np.integer)
        or not np.isin(choice, np.arange(5)).all()
    ):
        raise ValueError("Invalid choice")
    pos = np.arange(5)[None, :]
    order = np.where(pos == 0, choice[:, None], pos - (pos <= choice[:, None]))
    result = wide.copy()
    result[used, :5] = np.take_along_axis(wide[used, :5], order, axis=1)
    return result


def packed(b, q, zs):
    labels = decisions(b, q)
    for name, z in zs.items():
        labels.update({name + "_" + k: v for k, v in decisions(b, q, z).items()})
    return labels

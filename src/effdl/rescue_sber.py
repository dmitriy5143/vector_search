"""Transfer the fixed rescue policy to random ambiguous SberQuAD questions."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .leader import ARCH
from .leader_infer import CACHE, RUN, invoke, jobs

FILE = RUN / "rescue_sber.npz"


def sample():
    with np.load(RUN.parent / "local_cascade.npz") as pool:
        routed = np.flatnonzero(pool["depth"] > 0)
        b = pool["logits"][routed, :6]
        assert np.isfinite(b).all()
        order = np.argsort(-b, kind="stable")[:, :5]
        ranked = np.take_along_axis(b, order, axis=1)
        available = np.flatnonzero(ranked[:, 0] - ranked[:, 1] < 3)
        if len(available) != 445:
            raise ValueError("Unexpected routing set")
        sub = np.sort(np.random.default_rng(47831).choice(available, 64, replace=False))
        ids = np.take_along_axis(pool["ids"][routed, :6], order, axis=1)[sub]
    z = {
        name: np.take_along_axis(np.load(RUN / f"routed_{arch}.npy"), order[None], axis=2)[:, sub]
        for name, arch in ARCH.items()
    }
    return routed[sub], ids, ranked[sub], z


def prompts():
    import pyarrow.parquet as pq

    from src.experiment.data import CACHE as ROOT

    table = pq.read_table(ROOT / "sberquad/validation.parquet", columns=["question", "context"])
    corpus = sorted(set(table["context"].to_pylist()))
    idx, ids, _, _ = sample()
    qs = table["question"].to_pylist()
    return jobs([qs[i] for i in idx], [[corpus[j] for j in row] for row in ids])


def run(live):
    from src.experiment import xquad_listwise as lw
    from src.experiment.select_reader import check_model

    requests = prompts()
    idx, ids, _, _ = sample()
    if live:
        CACHE.mkdir(parents=True, exist_ok=True)
        srv = lw.QwenReader()
        check_model(srv)
        with ThreadPoolExecutor(3) as pool:
            results = []
            for i, res in enumerate(pool.map(lambda p: invoke(p, srv.base), requests)):
                results.append(res)
                if (i + 1) % 4 == 0:
                    print(i + 1, "/64", flush=True)
        np.savez_compressed(
            FILE,
            idx=idx,
            ids=ids,
            **{
                k: np.asarray([r[k] for r in results])
                for k in ("scores", "observed", "cached", "tokens", "key")
            },
        )
    with np.load(FILE) as pred:
        np.testing.assert_array_equal(idx, pred["idx"])
        np.testing.assert_array_equal(ids, pred["ids"])
        np.testing.assert_array_equal([lw.cache_key(p) for p in requests], pred["key"])
        print(int(pred["tokens"].sum()), "tokens")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    run(**vars(p.parse_args()))

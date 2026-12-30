"""Secondary scale sensitivity of the 16-bank diagnostic, using already fitted gates."""

import argparse
import hashlib
import json

import numpy as np
import torch

from ..scaling.portable import check_logits
from ..scaling.temperature import restore
from .run import ROOT, Q, base, delta_read, delta_store, make_stream


@torch.inference_mode()
def run(frozen=None, capture=None):
    path = base.ROOT / "temperature_weights.npz"
    result = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bank_count": 16,
        "results": {},
    }
    with np.load(ROOT / "predictions.npz") as original:
        for index, mode in enumerate(base.MODES):
            stream, queries = make_stream(index)
            y = stream.labels.numpy()
            np.testing.assert_array_equal(original[f"labels_{mode}"], y)
            accuracy = {}
            for method in ("gdn", "gdn2"):
                accuracy[method] = (original[f"{mode}_16_{method}"] == y).mean(axis=(0, 2, 3))
                out = []
                for seed in base.SEEDS:
                    model, scale = restore(base.ROOT, method, seed)
                    if not scale > 0:
                        raise ValueError("Nonpositive multiplier")
                    state = delta_store(stream.pairs, model, 16)
                    # The scalar is positive, it has no effect on argmax at inference.
                    out.append(torch.stack([delta_read(state, q) for q in queries]))
                scores = torch.stack(out)
                key = f"{mode}_{method}"
                if capture is not None:
                    capture[key] = scores.numpy()
                prediction = scores.argmax(-1).numpy()
                if frozen is not None:
                    # Exact elsewhere. Only the noisy overwrite probe contains near-zero
                    # ties for the learned-temperature checkpoints.
                    ref = frozen[key]
                    if mode == "overwrite":
                        np.testing.assert_array_equal(prediction[:, 0], ref[:, 0].argmax(-1))
                        prediction = check_logits("temperature_" + key, scores, ref)
                    else:
                        np.testing.assert_array_equal(prediction, ref.argmax(-1))
                        torch.testing.assert_close(
                            scores, torch.from_numpy(ref), atol=2e-6, rtol=2e-6
                        )
                accuracy[method + "_learned"] = (prediction == y).mean(axis=(0, 2, 3))
            for j, name in enumerate(Q):
                result["results"][mode + "_" + name] = {k: float(v[j]) for k, v in accuracy.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    report = ROOT / "temperature.json"
    archive = ROOT / "temperature_logits.npz"
    if args.write:
        capture = {}
        values = run(capture=capture)
        np.savez_compressed(archive, **capture)
    else:
        with np.load(archive, allow_pickle=False) as frozen:
            values = run(frozen=frozen)
    if args.write:
        report.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    elif json.loads(report.read_text()) != values:
        raise ValueError("Changed metrics")
    print(values)

"""Sensitivity of GDN and GDN-2 to classification temperature on fresh streams."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .run import (
    LENGTHS,
    MODES,
    ROOT,
    SEEDS,
    STEPS,
    STREAMS,
    Data,
    Gates,
    confidence,
    initial,
    load_model,
    read,
    sample,
    save_json,
    write,
)

ARCHS = ("gdn", "gdn2")


def train(arch, seed):
    """Same schedule as run.fit, with one extra log-scale parameter."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Gates(arch)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(8.0)))
    params = [*model.parameters(), log_scale]
    optimizer = torch.optim.Adam(params, lr=0.01)
    for _ in range(STEPS):
        parts = [sample(16, 32, m, generator) for m in MODES]
        data = Data(*[torch.cat(col) for col in zip(*parts, strict=True)])
        state = write(data.pairs, arch, model, initial(data.pairs, arch), train=True)
        scores = read(state, data.queries, arch, 32)
        loss = F.cross_entropy(scores.flatten(0, 1) * log_scale.exp(), data.labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        optimizer.step()
    return model.eval(), float(log_scale.detach().exp())


def fit_all(folder):
    weights = {}
    for arch in ARCHS:
        for seed in SEEDS:
            model, scale = train(arch, seed)
            print(arch, seed, "final logit multiplier", scale, flush=True)
            prefix = f"{arch}_{seed}"
            for k, v in model.state_dict().items():
                weights[prefix + "." + k] = v.numpy()
            weights[prefix + "_scale"] = np.asarray(scale)
    np.savez_compressed(folder / "temperature_weights.npz", **weights)


def restore(folder, arch, seed):
    model = Gates(arch)
    prefix = f"{arch}_{seed}"
    with np.load(folder / "temperature_weights.npz", allow_pickle=False) as archive:
        model.load_state_dict(
            {k: torch.from_numpy(archive[prefix + "." + k]) for k in model.state_dict()}
        )
        return model.eval(), float(archive[prefix + "_scale"])


@torch.inference_mode()
def evaluate(folder):
    models = {}
    scales = {}
    for arch in ARCHS:
        for seed in SEEDS:
            baseline = load_model(ROOT, arch, seed)
            models.setdefault(arch, []).append(baseline)
            adjusted, scale = restore(folder, arch, seed)
            models.setdefault(arch + "_scaled", []).append(adjusted)
            scales.setdefault(arch, []).append(scale)

    rows = []
    archive = {}
    for length in LENGTHS:
        for mode in MODES:
            seed = 1100000 + 10 * length + MODES.index(mode)
            data = sample(STREAMS, length, mode, torch.Generator().manual_seed(seed))
            group = f"{mode}_{length}"
            labels = data.labels.numpy().astype(np.uint8)
            archive[group + "_labels"] = labels
            row = {"mode": mode, "length": length}
            by_stream = {}
            for name, group_models in models.items():
                arch = name.removesuffix("_scaled")
                predictions = []
                erase = []
                for model in group_models:
                    state = write(data.pairs, arch, model, initial(data.pairs, arch))
                    scores = read(state, data.queries, arch, length)
                    predictions.append(scores.argmax(-1).numpy().astype(np.uint8))
                    if length == 64:
                        keys, values = data.pairs.unbind(2)
                        _, e, _ = model(keys, values)
                        erase.append(float((keys.square() * e).sum(-1).mean()))
                pred = np.stack(predictions)
                archive[group + "_" + name] = pred
                correct = pred == labels
                row[name] = {
                    "accuracy": float(correct.mean()),
                    "seed_scores": correct.mean((1, 2)).tolist(),
                }
                if erase:
                    row[name]["mean_erase_along_key_by_seed"] = erase
                by_stream[name] = correct.mean((0, 2))
            fixed = by_stream["gdn2"] - by_stream["gdn"]
            scaled = by_stream["gdn2_scaled"] - by_stream["gdn_scaled"]
            for title, delta in (
                ("fixed_gap", fixed),
                ("scaled_gap", scaled),
                ("change", scaled - fixed),
            ):
                row[title] = {"delta": float(delta.mean()), "ci95": confidence(delta, seed + 987)}
            rows.append(row)
            print(group, round(fixed.mean() * 100, 2), round(scaled.mean() * 100, 2), flush=True)
    return {"multipliers": scales, "rows": rows}, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT)
    options = parser.parse_args()
    folder = options.out
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if not options.verify:
        folder.mkdir(parents=True, exist_ok=True)
        fit_all(folder)
    summary, archive = evaluate(folder)
    expected = folder / "temperature.json"
    preds = folder / "temperature_predictions.npz"
    if options.verify:
        with np.load(preds, allow_pickle=False) as frozen:
            if set(frozen) != set(archive):
                raise ValueError("Missing or unexpected predictions")
            for key, arr in archive.items():
                np.testing.assert_array_equal(frozen[key], arr, err_msg=key)
        if summary != json.loads(expected.read_text()):
            raise ValueError("Sensitivity summary changed.")
        print("All sensitivity metrics match.")
    else:
        save_json(expected, summary)
        np.savez_compressed(preds, **archive)


if __name__ == "__main__":
    main()

"""Reduced CPU replication of EffDL_AttentionBenchmark's synth_v2.

The two generators below are from dmitriy5143/EffDL_AttentionBenchmark,
commit a4d30c0, synth/tasks.py. Training follows its WSD train_synth.py loop.
"""

import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .model import build_lm

LENGTHS = (64, 128, 256)
STEPS = 4000
BATCH = 32
WARMUP = 200
DECAY = 600
LR = 1e-3
EVAL_BATCHES = 32


def mqar(B, L, vocab, num_kv_pairs, num_queries, device, gen):
    P, Q = num_kv_pairs, num_queries
    if 2 * P + Q > L:
        raise ValueError(f"mqar: 2*P + Q = {2 * P + Q} > L = {L}")
    n_key = (vocab - 1) // 3  # [1, 1+n_key) keys, then values, then filler
    k_lo, v_lo, f_lo = 1, 1 + n_key, 1 + 2 * n_key
    keys = (
        torch.rand(B, n_key, device=device, generator=gen).argsort(-1)[:, :P] + k_lo
    )  # distinct keys per row
    vals = torch.randint(v_lo, v_lo + n_key, (B, P), device=device, generator=gen)
    x = torch.randint(f_lo, vocab, (B, L), device=device, generator=gen)
    y = torch.full((B, L), -100, device=device, dtype=torch.long)
    x[:, 0 : 2 * P : 2], x[:, 1 : 2 * P : 2] = keys, vals
    # query positions: Q distinct positions in [2P, L); which pair each query asks about: uniform
    qpos = torch.rand(B, L - 2 * P, device=device, generator=gen).argsort(-1)[:, :Q] + 2 * P
    which = torch.randint(0, P, (B, Q), device=device, generator=gen)
    rows = torch.arange(B, device=device)[:, None]
    x[rows, qpos] = keys.gather(1, which)
    y[rows, qpos] = vals.gather(1, which)
    return x, y


def selective_copy(B, L, vocab_data, num_tokens, device, gen):
    N = num_tokens
    if 2 * N > L:
        raise ValueError(f"selective_copy: 2*N = {2 * N} > L = {L}")
    blank, marker, d_lo = 0, 1, 2
    data = torch.randint(d_lo, d_lo + vocab_data, (B, N), device=device, generator=gen)
    pos = (
        torch.rand(B, L - N, device=device, generator=gen).argsort(-1)[:, :N].sort(-1).values
    )  # in order
    x = torch.full((B, L), blank, device=device, dtype=torch.long)
    rows = torch.arange(B, device=device)[:, None]
    x[rows, pos] = data
    x[:, L - N :] = marker
    y = torch.full((B, L), -100, device=device, dtype=torch.long)
    y[:, L - N :] = data
    return x, y


def make_batch(task, length, gen):
    if task == "mqar":
        return mqar(BATCH, length, 64, 4, 4, "cpu", gen)
    if task == "selective_copy":
        return selective_copy(BATCH, length, 16, 4, "cpu", gen)
    raise ValueError(f"Unknown synthetic task: {task}")


def multiplier(step):
    if step < WARMUP:
        return (step + 1) / WARMUP
    return min(1.0, max(0.0, (STEPS - step) / DECAY))


@torch.inference_mode()
def evaluate(model, task, length, gen, batches):
    model.eval()
    hits, total, loss = 0, 0, 0.0
    for _ in range(batches):
        x, y = make_batch(task, length, gen)
        mask = y != -100
        logits, gold = model(x)[mask], y[mask]
        hits += (logits.argmax(-1) == gold).sum().item()
        total += len(gold)
        loss += F.cross_entropy(logits, gold, reduction="sum").item()
    model.train()
    return {"hits": hits, "targets": total, "accuracy": hits / total, "loss": loss / total}


def frequent_value(task):
    """Use only the four observed data values; ignore keys and temporal order."""
    gen = torch.Generator().manual_seed(2)
    result = {}
    for length in LENGTHS:
        hits = total = 0
        for _ in range(EVAL_BATCHES):
            x, y = make_batch(task, length, gen)
            values = x[:, 1:8:2] if task == "mqar" else x[x > 1].view(BATCH, 4)
            # Lowest ID wins ties. All four values are visible before any query.
            pred = F.one_hot(values, 64).sum(1).argmax(-1, keepdim=True)
            hits += int((pred == y).sum())
            total += int((y != -100).sum())
        result[str(length)] = {"hits": hits, "targets": total, "accuracy": hits / total}
    return result


def train(task, arch):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = build_lm(arch, vocab=64 if task == "mqar" else 18)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim >= 2 and "embedding" not in name else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=LR,
        betas=(0.9, 0.98),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    curve = []
    seconds = 0.0
    for step in range(1, STEPS + 1):
        x, y = make_batch(task, LENGTHS[0], gen)
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        seconds += perf_counter() - start
        if step % 500 == 0 or step == STEPS:
            val = evaluate(model, task, LENGTHS[0], torch.Generator().manual_seed(1), 8)
            curve.append({"step": step, "train_batch_loss": loss.item(), "validation": val})
            print(task, arch, step, round(val["accuracy"], 4), round(seconds, 2), flush=True)
    test_gen = torch.Generator().manual_seed(2)
    result = {
        str(length): evaluate(model, task, length, test_gen, EVAL_BATCHES) for length in LENGTHS
    }
    print(task, arch, {key: row["accuracy"] for key, row in result.items()}, flush=True)
    return {
        "arch": arch,
        "task": task,
        "train_seconds": seconds,
        "non_embedding_params": model.non_embedding_params(),
        "curve": curve,
        "test": result,
    }


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    spec = {
        "torch": torch.__version__,
        "device": "cpu",
        "dtype": "float32",
        "threads": 2,
        "width": 128,
        "layers": 2,
        "head_dim": 32,
        "training_seed": 0,
        "validation_seed": 1,
        "test_seed": 2,
        "batch": BATCH,
        "steps": STEPS,
        "lr": LR,
        "warmup": WARMUP,
        "decay": DECAY,
        "training_length": LENGTHS[0],
        "test_lengths": LENGTHS,
        "test_batches": EVAL_BATCHES,
        "mqar": {"vocab": 64, "pairs": 4, "queries": 4},
        "selective_copy": {"data_vocab": 16, "tokens": 4},
    }
    controls = {task: frequent_value(task) for task in ("mqar", "selective_copy")}
    runs = []
    path = Path("results/effdl_synthetic.json")
    path.parent.mkdir(exist_ok=True)
    for task in ("mqar", "selective_copy"):
        for arch in ("full_attn", "linear_attn", "gated_deltanet"):
            runs.append(train(task, arch))
            path.write_text(
                json.dumps(
                    {"config": spec, "frequent_value": controls, "runs": runs},
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()

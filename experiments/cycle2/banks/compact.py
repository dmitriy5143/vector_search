"""Diagnostic control for discrete one-hot values and normalized keys."""

import argparse
import json

import torch
import torch.nn.functional as F

from .run import ROOT, Q, base, make_stream


def compress(pairs):
    k, v = pairs.unbind(2)
    if k.abs().max() > 1 or not k.isfinite().all():
        raise ValueError("Expected bounded keys")
    label = v[:, :, 0, :].argmax(-1)
    if not torch.equal(F.one_hot(label, base.DIM).unsqueeze(2).expand_as(v).float(), v):
        raise ValueError("Requires shared one-hot values")
    nibbles = (7 + (7 * k.flatten(-2)).round()).byte()
    return torch.cat(
        ((nibbles[..., ::2] << 4) | nibbles[..., 1::2], label.unsqueeze(-1).byte()), -1
    )


def lookup(records, q):
    code = records[..., :-1]
    key = (
        torch.stack((code >> 4, code & 15), -1)
        .unflatten(-2, (base.HEADS, base.DIM // 2))
        .flatten(-2)
    )
    vectors = F.normalize(key.float() - 7, dim=-1)
    return nearest(vectors, records[..., -1], q)


def nearest(vectors, labels, q):
    # Reverse traversal resolves identical-key ties in favour of the latest write.
    dots = q.transpose(1, 2) @ vectors.permute(0, 2, 3, 1)
    pos = dots.mean(1).flip(-1).argmax(-1)
    return labels.flip(-1).gather(1, pos)


def evaluate():
    report = {}
    for i, mode in enumerate(base.MODES):
        stream, queries = make_stream(i)
        records = compress(stream.pairs)
        info = {"state_bytes": records[0].numel() * records.element_size()}
        for name, q in zip(Q, queries, strict=True):
            info[name] = (lookup(records, q) == stream.labels).double().mean().item()
        # Secondary post-hoc check: same retrieval rule and labels without key quantisation.
        keys, values = stream.pairs.unbind(2)
        classes = values[:, :, 0, :].argmax(-1).byte()
        for capacity in (128, 1024):
            info[f"fp32_{capacity}"] = {"state_bytes": (keys[0, 0].numel() * 4 + 1) * capacity}
            for name, q in zip(Q, queries, strict=True):
                pred = nearest(keys[:, -capacity:], classes[:, -capacity:], q)
                info[f"fp32_{capacity}"][name] = (pred == stream.labels).double().mean().item()
        report[mode] = info
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    path = ROOT / "compact.json"
    values = evaluate()
    if args.write:
        path.write_text(json.dumps(values, indent=2) + "\n")
    elif json.loads(path.read_text()) != values:
        raise ValueError("Unexpected compact metrics")
    print(values)

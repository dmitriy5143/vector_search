import json

import pytest
import torch

from . import measure as m
from . import notebook as nb


def archive():
    return json.loads((m.HERE / "cuda.json").read_text())


def test_cuda_archive_and_notebook():
    assert nb.notebook() == json.loads(nb.NB.read_text())
    assert nb.check(archive()) == json.loads((m.HERE / "summary.json").read_text())


@pytest.mark.parametrize("damage", ["source", "grid", "nan", "flips", "count", "time", "memory"])
def test_damage_detected(damage):
    log = archive()
    sample = log["rows"][0]
    if damage == "source":
        log["sha256"]["weights.npz"] = ""
    elif damage == "grid":
        log["rows"].pop()
    elif damage == "nan":
        sample["check"]["state_max"] = float("nan")
    elif damage == "flips":
        sample["check"]["flips"] = 1
    elif damage == "count":
        sample["check"]["correct"][0] = 0
    elif damage == "time":
        sample["us"]["torch_scan"].pop()
    else:
        sample["peak_extra_bytes"]["gate"] = -1
    with pytest.raises(ValueError):
        nb.check(log)


@pytest.mark.parametrize("mode", m.base.MODES)
@torch.inference_mode()
def test_cpu_scan(mode):
    model = m.base.load_model(m.base.ROOT, "gdn2", 42, "cpu")
    pairs, q, labels = m.inputs(2, 64, mode, "cpu")
    assert m.validate_cpu(pairs, q, model)["flips"] == 0
    coeff = m.project(pairs, model)
    state = m.scan(pairs, coeff)
    kv = pairs.permute(0, 2, 3, 1, 4)
    check = m.validate_gpu(state, state, q, kv, labels)
    assert check["queries"] == 2 * m.base.NQUERY and check["flips"] == 0
    with pytest.raises(ValueError):
        m.fused(pairs, coeff)

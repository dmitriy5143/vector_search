"""Network-free checks on a tiny, randomly initialized CPU Qwen3."""

import hashlib

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from . import giga


@pytest.fixture
def model():
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        head_dim=8,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=2,
        eos_token_id=2,
        bos_token_id=1,
        attn_implementation="sdpa",
        use_cache=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return giga.bidirectional(Qwen3Model(config))


@torch.inference_mode()
def test_bidirectional_and_padding(model):
    assert all(not layer.self_attn.is_causal for layer in model.layers)
    ids = torch.tensor([[1, 3, 5, 2], [1, 3, 4, 2]])
    states = giga.hidden(model, ids, torch.ones_like(ids, dtype=torch.bool))
    # Changing a later token changes the first state only with noncausal attention.
    assert not torch.allclose(states[0, 0], states[1, 0])
    expected = torch.nn.functional.normalize(states.mean(dim=1), dim=-1).numpy()
    padded = giga.embed(model, [*ids.tolist(), [1, 5, 7, 9, 12, 4, 2]])
    np.testing.assert_allclose(padded[:2], expected, atol=1e-6)


def test_local_checkpoint_and_resume(model, tmp_path, monkeypatch):
    # Minimal local checkpoint with real tokenizer and synthetic weights.
    raw = Tokenizer(models.WordLevel({"<unk>": 0, "x": 1, "<pad>": 2, "y": 3}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>")
    tok.save_pretrained(tmp_path)
    model.save_pretrained(tmp_path)
    digests = {
        key: hashlib.sha256((tmp_path / key).read_bytes()).hexdigest()
        for key in giga.weights.DIGEST
    }
    monkeypatch.setattr(giga.weights, "DIGEST", digests)
    enc, tok = giga.load(tmp_path, "cpu")
    data = ["x", "y x x y", "x y", "y"]

    def run():
        return giga.encode(enc, tok, data, "test", 4, tmp_path)

    original = run()
    assert len(list(tmp_path.glob("test-*/*.npz"))) == 3
    expected = np.concatenate([giga.embed(enc, tok([text])["input_ids"]) for text in data])
    np.testing.assert_allclose(original, expected, atol=5e-3)
    first = next(tmp_path.glob("test-*/0001.npz"))
    first.unlink()
    calls = []
    embed = giga.embed

    def record(net, tokens):
        calls.append(len(tokens))
        return embed(net, tokens)

    monkeypatch.setattr(giga, "embed", record)
    np.testing.assert_array_equal(run(), original)
    np.testing.assert_array_equal(run(), original)
    assert calls == [1]
    assert giga.cache_key(enc, data, 4) != giga.cache_key(enc, data[::-1], 4)
    assert giga.cache_key(enc, data, 4) != giga.cache_key(enc, data, 8)


def test_top_100_and_tie_break():
    docs = np.zeros((101, 2), dtype=np.float32)
    docs[0, 0] = 1
    ids, sims = giga.rank(np.eye(2, dtype=np.float32), docs)
    assert ids.shape == sims.shape == (2, 100)
    assert ids.dtype == np.int16 and sims.dtype == np.float32
    assert ids[0, :3].tolist() == [0, 99, 98]
    assert ids[1, :3].tolist() == [99, 98, 97]
    np.testing.assert_array_equal(sims, np.take_along_axis(docs.T, ids, axis=1))

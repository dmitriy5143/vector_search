"""File recovery does not replace existing models and can retry a partial transfer."""

import hashlib
import sys

import pytest

from scripts import qwen_weights as weights


def test_recovery(tmp_path, monkeypatch):
    data = b"test model"
    meta = ("org/model", "revision", "stub.gguf", len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(weights.MODELS, "stub", meta)
    monkeypatch.setattr(
        sys, "argv", ["download", "stub", "--directory", str(tmp_path), "--download"]
    )

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, block_size):
            yield self.content

    server = Response()
    server.content = data[:3]
    monkeypatch.setattr(weights.requests, "get", lambda *a, **kw: server)
    with pytest.raises(ValueError, match="Incorrect size"):
        weights.main()
    assert not list(tmp_path.iterdir())
    server.content = data
    weights.main()
    dest = tmp_path / "stub.gguf"
    assert dest.read_bytes() == data
    dest.write_bytes(b"x" * len(data))
    with pytest.raises(ValueError, match="Incorrect SHA-256"):
        weights.main()
    assert dest.read_bytes() == b"x" * len(data)

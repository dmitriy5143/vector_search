"""Isolated CUDA harness adapted from EffDL's GatedDeltaNetPrepAdapter.

Only the benchmark installs this context-local dispatcher. Importing the package
or calling the standalone kernels does not change any function in FLA.
"""

from contextvars import ContextVar
from functools import wraps

import torch

_fused_preparation = ContextVar("gdn_fused_preparation", default=None)
_MODES = {"fla": None, "fused_prep": "contiguous", "fused_strided": "strided"}


def _install_dispatch():
    import fla.layers.gated_deltanet as gdn

    native_chunk = gdn.chunk_gated_delta_rule
    if getattr(native_chunk, "_gdn_prep_dispatch", False):
        return

    @wraps(native_chunk)
    def chunk(q, k, v, g, beta, **kwargs):
        mode = _fused_preparation.get()
        if mode:
            from . import kernel

            if not (
                kwargs.get("use_qk_l2norm_in_kernel") and kwargs.get("use_beta_sigmoid_in_kernel")
            ):
                raise RuntimeError("expected stock FLA in-kernel normalization and beta activation")
            scale = 2.0 if kwargs.get("allow_neg_eigval") else 1.0
            if mode == "strided":
                q, k, beta = kernel.fused_qk_beta_strided(q, k, beta, beta_scale=scale)
            else:
                q, k, beta = kernel.fused_qk_beta(
                    q.contiguous(), k.contiguous(), beta.contiguous(), beta_scale=scale
                )
            kwargs["use_qk_l2norm_in_kernel"] = False
            kwargs["use_beta_sigmoid_in_kernel"] = False
            kwargs["allow_neg_eigval"] = False
        return native_chunk(q=q, k=k, v=v, g=g, beta=beta, **kwargs)

    chunk._gdn_prep_dispatch = True
    gdn.chunk_gated_delta_rule = chunk


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _tensors(value)


class GatedDeltaNetPrepAdapter:
    """Same GDN build, state and gating choices as the source layer benchmark."""

    def __init__(self, params, impl, device, dtype):
        from fla.layers import GatedDeltaNet

        self.impl = impl
        self.mode = _MODES[impl]
        if self.mode:
            _install_dispatch()
        self.module = GatedDeltaNet(
            mode="chunk",
            hidden_size=params["d_model"],
            num_heads=params["heads"],
            head_dim=params["head_dim"],
            expand_v=1,
            use_short_conv=True,
            layer_idx=0,
        ).to(device, dtype)

    def forward(self, x):
        token = _fused_preparation.set(self.mode)
        try:
            return self.module(x)[0]
        finally:
            _fused_preparation.reset(token)

    def prefill(self, x):
        from fla.models.utils import FLACache

        token = _fused_preparation.set(self.mode)
        try:
            cache = FLACache()
            return self.module(x, past_key_values=cache, use_cache=True)[0], cache
        finally:
            _fused_preparation.reset(token)

    def decode(self, x, state):
        return self.module(x, past_key_values=state, use_cache=True)[0], state

    def state_tensors(self, state):
        return list(_tensors(state[0]))

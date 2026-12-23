# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of RelayVSR (see LICENSE).
"""Fused adaLN arithmetic for Wan's blocks, bit-identical to the eager one.

The eager code computes in FP32 and writes every step to memory:
``(normed * (1 + scale) + shift)`` and ``(hidden + output * gate)``, each then
rounded to BF16, take 3 to 5 kernels. These do the same arithmetic in one
pass. FP fusion is disabled: a multiply-add would skip the rounding of a
product. The modulation must be shared by all tokens (streaming inference).
"""

import torch
import triton
import triton.language as tl

_ROWS, _COLUMNS = 8, 512  # per program


@triton.jit(do_not_specialize=["T"])
def _scale_add(
    X, FACTOR, ADD, OUT, T, D, GATED: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr
):
    """GATED: ADD[t, d] + X[t, d] * FACTOR[d]; else X[t, d] * FACTOR[d] + ADD[d]."""
    batch = tl.program_id(2).to(tl.int64)
    tokens = (tl.program_id(0) * BT + tl.arange(0, BT))[:, None]
    columns = (tl.program_id(1) * BD + tl.arange(0, BD))[None, :]
    valid_columns = columns < D
    valid = (tokens < T) & valid_columns
    offsets = (batch * T + tokens) * D + columns
    shared = batch * D + columns
    x = tl.load(X + offsets, valid, 0.0).to(tl.float32)
    factor = tl.load(FACTOR + shared, valid_columns, 0.0)
    if GATED:
        add = tl.load(ADD + offsets, valid, 0.0).to(tl.float32)
    else:
        add = tl.load(ADD + shared, valid_columns, 0.0)
    tl.store(OUT + offsets, (x * factor + add).to(OUT.dtype.element_ty), valid)


def _run(x, factor, add, dtype, gated):
    batch, tokens, dim = x.shape
    output = torch.empty(x.shape, dtype=dtype, device=x.device)
    grid = (triton.cdiv(tokens, _ROWS), triton.cdiv(dim, _COLUMNS), batch)
    with torch.cuda.device(x.device):
        _scale_add[grid](
            x, factor, add, output, tokens, dim, gated, _ROWS, _COLUMNS,
            num_warps=4, enable_fp_fusion=False,
        )
    return output


def _shared(x, *modulation):
    """CUDA inference on contiguous [B,T,D] with contiguous FP32 [B,1,D] modulation."""
    return (
        x.is_cuda
        and x.ndim == 3
        and x.is_contiguous()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and all(
            m.shape == (x.shape[0], 1, x.shape[2]) and m.dtype == torch.float32
            for m in modulation
        )
    )


def modulate(normed, scale, shift, dtype):
    """(normed * (1 + scale) + shift).to(dtype), normed in FP32."""
    if normed.dtype == torch.float32 and _shared(normed, scale, shift):
        return _run(normed, (1 + scale).contiguous(), shift.contiguous(), dtype, False)
    return (normed * (1 + scale) + shift).to(dtype)


def add_gated(hidden_states, output, gate):
    """(hidden_states.float() + output * gate) in hidden_states' dtype."""
    if (
        output.shape == hidden_states.shape
        and output.is_contiguous()
        and _shared(hidden_states, gate)
    ):
        return _run(output, gate.contiguous(), hidden_states, hidden_states.dtype, True)
    return (hidden_states.float() + output.float() * gate).type_as(hidden_states)

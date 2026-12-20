# Added in this fork (2026-12-20). Licensed under the Apache License, Version 2.0,
# like the rest of RelayVSR (see LICENSE).
"""Fused 3D RoPE for inference, bit-identical to _RotaryEmbedding3D.apply.

The eager version runs a kernel per product, sum and strided store and leaves
the result in the input's (often transposed) layout, which the attention
kernel then copies. This kernel rounds every product and every sum to the
tensor's dtype exactly like the eager operations, and writes a contiguous
result. FP fusion is disabled so that no product is fused into a sum.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rope(X, COS, SIN, OUT, T, H, xs0, xs1, xs2, ts0, HALF: tl.constexpr, BT: tl.constexpr):
    pid_t, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    t = pid_t * BT + tl.arange(0, BT)
    i = tl.arange(0, HALF)
    valid = (t < T)[:, None]
    x = X + b * xs0 + h * xs1 + t[:, None] * xs2
    even = tl.load(x + 2 * i[None, :], valid, 0).to(tl.float32)
    odd = tl.load(x + 2 * i[None, :] + 1, valid, 0).to(tl.float32)
    table = t[:, None] * ts0
    cos_even = tl.load(COS + table + 2 * i[None, :], valid, 0).to(tl.float32)
    sin_even = tl.load(SIN + table + 2 * i[None, :], valid, 0).to(tl.float32)
    cos_odd = tl.load(COS + table + 2 * i[None, :] + 1, valid, 0).to(tl.float32)
    sin_odd = tl.load(SIN + table + 2 * i[None, :] + 1, valid, 0).to(tl.float32)
    dtype = OUT.dtype.element_ty
    # rotated[..., 0::2] = even * cos[..., 0::2] - odd * sin[..., 0::2]
    first = (even * cos_even).to(dtype).to(tl.float32)
    second = (odd * sin_even).to(dtype).to(tl.float32)
    rotated_even = (first - second).to(dtype)
    # rotated[..., 1::2] = even * sin[..., 1::2] + odd * cos[..., 1::2]
    first = (even * sin_odd).to(dtype).to(tl.float32)
    second = (odd * cos_odd).to(dtype).to(tl.float32)
    rotated_odd = (first + second).to(dtype)
    out = OUT + (bh * T + t[:, None]) * (2 * HALF)
    tl.store(out + 2 * i[None, :], rotated_even, valid)
    tl.store(out + 2 * i[None, :] + 1, rotated_odd, valid)


def supported(tensor, cosines, sines):
    """Whether rope() applies: CUDA BF16/FP16 [B,H,T,D] and [T,D] tables, no autograd."""
    return (
        tensor.is_cuda
        and tensor.dtype in (torch.bfloat16, torch.float16)
        and tensor.ndim == 4
        and tensor.stride(-1) == 1
        and tensor.shape[-1] % 2 == 0
        and triton.next_power_of_2(tensor.shape[-1] // 2) == tensor.shape[-1] // 2
        and cosines.shape == sines.shape == tensor.shape[2:]
        and cosines.dtype == sines.dtype == tensor.dtype
        and cosines.device == tensor.device
        and not (torch.is_grad_enabled() and tensor.requires_grad)
    )


def rope(tensor, cosines, sines):
    """tensor [B,H,T,D] (any strides, D contiguous), tables [T,D] -> contiguous result."""
    batch, heads, tokens, dim = tensor.shape
    output = torch.empty((batch, heads, tokens, dim), dtype=tensor.dtype, device=tensor.device)
    cosines, sines = cosines.contiguous(), sines.contiguous()
    block = 64
    with torch.cuda.device(tensor.device):
        _rope[(triton.cdiv(tokens, block), batch * heads)](
            tensor, cosines, sines, output, tokens, heads,
            tensor.stride(0), tensor.stride(1), tensor.stride(2), cosines.stride(0),
            dim // 2, block, num_warps=4, enable_fp_fusion=False,
        )
    return output

# Added in this fork (2026-12-20; rope_quantize and quantize 2026-12-21). Licensed
# under the Apache License, Version 2.0, like the rest of RelayVSR (see LICENSE).
"""Fused 3D RoPE for inference, bit-identical to _RotaryEmbedding3D.apply.

The eager version runs a kernel per product, sum and strided store and leaves
the result in the input's (often transposed) layout, which the attention
kernel then copies. This kernel rounds every product and every sum to the
tensor's dtype exactly like the eager operations, and writes a contiguous
result. FP fusion is disabled so that no product is fused into a sum.

rope_quantize() also rotates, then subtracts an optional per-head vector and
quantizes every token to INT8 with its own scale, for the INT8 local
attention (--flash-attention int8).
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


@triton.jit
def _rope_quantize(
    X, COS, SIN, SHIFT, OUT, SCALE, T, H, xs0, xs1, xs2, ts0,
    HAS_SHIFT: tl.constexpr, HALF: tl.constexpr, BT: tl.constexpr,
):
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
    dtype = X.dtype.element_ty
    # The rotation is rounded like _rope (and the eager code).
    first = (even * cos_even).to(dtype).to(tl.float32)
    second = (odd * sin_even).to(dtype).to(tl.float32)
    rotated_even = (first - second).to(dtype).to(tl.float32)
    first = (even * sin_odd).to(dtype).to(tl.float32)
    second = (odd * cos_odd).to(dtype).to(tl.float32)
    rotated_odd = (first + second).to(dtype).to(tl.float32)
    if HAS_SHIFT:
        shift = SHIFT + bh * (2 * HALF)
        rotated_even -= tl.load(shift + 2 * i)[None, :]
        rotated_odd -= tl.load(shift + 2 * i + 1)[None, :]
    largest = tl.maximum(tl.max(tl.abs(rotated_even), 1), tl.max(tl.abs(rotated_odd), 1))
    scale = tl.maximum(largest, 1e-12) / 127.0
    inverse = (1.0 / scale)[:, None]
    # Round half away from zero (the conversion truncates).
    quantized_even = rotated_even * inverse
    quantized_even = tl.where(quantized_even >= 0, quantized_even + 0.5, quantized_even - 0.5)
    quantized_odd = rotated_odd * inverse
    quantized_odd = tl.where(quantized_odd >= 0, quantized_odd + 0.5, quantized_odd - 0.5)
    out = OUT + (bh * T + t[:, None]) * (2 * HALF)
    tl.store(out + 2 * i[None, :], quantized_even.to(tl.int8), valid)
    tl.store(out + 2 * i[None, :] + 1, quantized_odd.to(tl.int8), valid)
    tl.store(SCALE + bh * T + t, scale, t < T)


def rope_quantize(tensor, cosines, sines, shift=None):
    """Rotate tensor [B,H,T,D] like rope(), subtract shift [B,H,D] (FP32) if
    given, and quantize each token: (INT8 [B,H,T,D], FP32 scales [B,H,T]).
    The token is about scale * its INT8 values."""
    batch, heads, tokens, dim = tensor.shape
    output = torch.empty((batch, heads, tokens, dim), dtype=torch.int8, device=tensor.device)
    scales = torch.empty((batch, heads, tokens), dtype=torch.float32, device=tensor.device)
    cosines, sines = cosines.contiguous(), sines.contiguous()
    if shift is not None:
        shift = shift.to(torch.float32).contiguous()
    block = 64
    with torch.cuda.device(tensor.device):
        _rope_quantize[(triton.cdiv(tokens, block), batch * heads)](
            tensor, cosines, sines, shift, output, scales, tokens, heads,
            tensor.stride(0), tensor.stride(1), tensor.stride(2), cosines.stride(0),
            shift is not None, dim // 2, block, num_warps=4, enable_fp_fusion=False,
        )
    return output, scales


def quantize(tensor, shift=None):
    """quantize [B,H,T,D] per token like rope_quantize, without rotating."""
    values = tensor.to(torch.float32)
    if shift is not None:
        values = values - shift[:, :, None, :]
    scales = values.abs().amax(dim=-1).clamp_(min=1e-12) / 127.0
    scaled = values / scales[..., None]
    rounded = torch.where(scaled >= 0, scaled + 0.5, scaled - 0.5).trunc_()
    return rounded.to(torch.int8), scales

# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of RelayVSR (see LICENSE).
"""Fused rotary embedding for Wan's self-attention, bit-identical to the eager one.

_apply_wan_rotary multiplies by FP32 tables, so its products and sums are FP32
and only the result is rounded to the tensor's dtype, in eight kernels that
write FP32 intermediates. This kernel does the same arithmetic in one pass. FP
fusion is disabled: a multiply-add would skip the rounding of a product.

rotate_quantize() rotates and quantizes every token of every head to INT8 with
its own scale, for the INT8 spatial attention (--wan-attention int8).
"""

import torch
import triton
import triton.language as tl

_TOKENS = 16  # per program


@triton.jit(do_not_specialize=["T"])
def _rotate(
    X, COS, SIN, OUT, T, H, x_batch_stride, x_token_stride, x_head_stride, table_stride,
    HALF: tl.constexpr, BT: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    tokens = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)[:, None]
    pairs = 2 * tl.arange(0, HALF)[None, :]
    valid = tokens < T
    # The tables hold every value twice; the eager version reads cos at even
    # and sin at odd positions. All heads share them.
    cosine = tl.load(COS + tokens * table_stride + pairs, valid, 0.0)
    sine = tl.load(SIN + tokens * table_stride + pairs + 1, valid, 0.0)
    source = X + batch * x_batch_stride + tokens * x_token_stride + pairs
    target = OUT + (batch * T + tokens) * H * (2 * HALF) + pairs
    dtype = OUT.dtype.element_ty
    for _ in range(0, H):
        first = tl.load(source, valid, 0.0).to(tl.float32)
        second = tl.load(source + 1, valid, 0.0).to(tl.float32)
        tl.store(target, (first * cosine - second * sine).to(dtype), valid)
        tl.store(target + 1, (first * sine + second * cosine).to(dtype), valid)
        source += x_head_stride
        target += 2 * HALF


@triton.jit(do_not_specialize=["T"])
def _rotate_quantize(
    X, COS, SIN, OUT, SCALE, T, H, x_batch_stride, x_token_stride, x_head_stride, table_stride,
    HALF: tl.constexpr, BT: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    rows = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    tokens = rows[:, None]
    pairs = 2 * tl.arange(0, HALF)[None, :]
    valid = tokens < T
    cosine = tl.load(COS + tokens * table_stride + pairs, valid, 0.0)
    sine = tl.load(SIN + tokens * table_stride + pairs + 1, valid, 0.0)
    source = X + batch * x_batch_stride + tokens * x_token_stride + pairs
    target = OUT + (batch * H * T + tokens) * (2 * HALF) + pairs
    target_scale = SCALE + batch * H * T + rows
    for _ in range(0, H):
        first = tl.load(source, valid, 0.0).to(tl.float32)
        second = tl.load(source + 1, valid, 0.0).to(tl.float32)
        even = first * cosine - second * sine
        odd = first * sine + second * cosine
        largest = tl.maximum(tl.max(tl.abs(even), 1), tl.max(tl.abs(odd), 1))
        scale = tl.maximum(largest, 1e-12) / 127.0
        inverse = (1.0 / scale)[:, None]
        even = even * inverse
        odd = odd * inverse
        # Round half away from zero (the conversion truncates).
        even = tl.where(even >= 0, even + 0.5, even - 0.5)
        odd = tl.where(odd >= 0, odd + 0.5, odd - 0.5)
        tl.store(target, even.to(tl.int8), valid)
        tl.store(target + 1, odd.to(tl.int8), valid)
        tl.store(target_scale, scale, rows < T)
        source += x_head_stride
        target += T * (2 * HALF)
        target_scale += T


def supported(tensor, cosines, sines):
    """Whether rotate() applies: CUDA BF16/FP16 [B,T,H,D], FP32 tables [1,T,1,D], no autograd."""
    return (
        tensor.is_cuda
        and tensor.dtype in (torch.bfloat16, torch.float16)
        and tensor.ndim == 4
        and tensor.stride(-1) == 1
        and tensor.shape[-1] % 2 == 0
        and triton.next_power_of_2(tensor.shape[-1] // 2) == tensor.shape[-1] // 2
        and cosines.shape == sines.shape == (1, tensor.shape[1], 1, tensor.shape[3])
        and cosines.dtype == sines.dtype == torch.float32
        and cosines.device == sines.device == tensor.device
        and cosines.is_contiguous()
        and sines.is_contiguous()
        and not (torch.is_grad_enabled() and tensor.requires_grad)
    )


def rotate(tensor, cosines, sines):
    """tensor [B,T,H,D] (any strides, D contiguous) rotated, contiguous."""
    batch, tokens, heads, dim = tensor.shape
    output = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    with torch.cuda.device(tensor.device):
        _rotate[(triton.cdiv(tokens, _TOKENS), batch)](
            tensor, cosines, sines, output, tokens, heads,
            tensor.stride(0), tensor.stride(1), tensor.stride(2), dim,
            dim // 2, _TOKENS, num_warps=4, enable_fp_fusion=False,
        )
    return output


def rotate_quantize(tensor, cosines, sines):
    """tensor [B,T,H,D] rotated and quantized: (INT8 [B,H,T,D], FP32 scales [B,H,T])."""
    batch, tokens, heads, dim = tensor.shape
    output = torch.empty((batch, heads, tokens, dim), dtype=torch.int8, device=tensor.device)
    scales = torch.empty((batch, heads, tokens), dtype=torch.float32, device=tensor.device)
    with torch.cuda.device(tensor.device):
        _rotate_quantize[(triton.cdiv(tokens, _TOKENS), batch)](
            tensor, cosines, sines, output, scales, tokens, heads,
            tensor.stride(0), tensor.stride(1), tensor.stride(2), dim,
            dim // 2, _TOKENS, num_warps=4,
        )
    return output, scales

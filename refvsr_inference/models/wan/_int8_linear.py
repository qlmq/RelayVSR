# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of RelayVSR (see LICENSE).
"""INT8 linear layers for Wan's transformer blocks (``--wan-linear int8``).

Weights are quantized once per output channel and activations per token
(row), both symmetric to [-127, 127]; the matrix product accumulates in
INT32, which GeForce Ada GPUs run at twice the rate of BF16 with an FP32
accumulator. One Triton kernel quantizes the activations, another multiplies
and applies the two scales and the bias (and GELU, for the feed-forward's
first layer) before writing BF16, so no INT32 product reaches memory.

``quantize_block`` replaces a WanTransformerBlock's ten linear layers with
seven: self-attention's Q, K and V and cross-attention's K and V are fused
(one activation quantization each), as diffusers' fuse_projections does.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Block sizes of the product: the fastest on an RTX 4070 Ti Super over Wan's
# shapes at 1080p and 4K (2,040 and 8,160 rows), as fast as cuBLAS's INT8
# product (torch._int_mm) without its INT32 output.
_BM, _BN, _BK, _GROUP, _WARPS, _STAGES = 256, 128, 128, 8, 8, 3


@triton.jit
def _quantize_rows(X, Q, S, K, x_stride, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BK)
    mask = offsets < K
    x = tl.load(X + row * x_stride + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1e-12) / 127.0
    y = x * (1.0 / scale)
    y = tl.where(y >= 0, tl.floor(y + 0.5), tl.ceil(y - 0.5))  # half away from zero
    tl.store(Q + row * K + offsets, y.to(tl.int8), mask=mask)
    tl.store(S + row, scale)


@triton.jit
def _matmul(
    A, B, C, A_SCALE, B_SCALE, BIAS, M, N, K, GELU: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    """C[M, N] = (A[M, K] @ B[N, K]^T) * a_scale[:, None] * b_scale + bias."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_n = tl.cdiv(N, BN)
    per_group = GROUP * tiles_n
    first_m = (pid // per_group) * GROUP
    group_m = min(tiles_m - first_m, GROUP)
    tile_m = first_m + (pid % per_group) % group_m
    tile_n = (pid % per_group) // group_m
    rows = tile_m * BM + tl.arange(0, BM)
    columns = tile_n * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    row_valid = rows < M
    a_pointer = A + tl.where(row_valid, rows, 0).to(tl.int64)[:, None] * K + depth[None, :]
    # B's rows are read along K (contiguous) and transposed: 15% faster than
    # reading [BK, BN] tiles directly.
    b_pointer = B + columns.to(tl.int64)[:, None] * K + depth[None, :]
    accumulator = tl.zeros([BM, BN], dtype=tl.int32)
    for _ in range(0, K, BK):
        accumulator = tl.dot(tl.load(a_pointer), tl.trans(tl.load(b_pointer)), accumulator)
        a_pointer += BK
        b_pointer += BK
    a_scale = tl.load(A_SCALE + rows, mask=row_valid, other=0.0)
    b_scale = tl.load(B_SCALE + columns)
    bias = tl.load(BIAS + columns).to(tl.float32)
    y = accumulator.to(tl.float32) * a_scale[:, None] * b_scale[None, :] + bias[None, :]
    if GELU:  # tanh approximation, as diffusers' GELU(approximate="tanh")
        inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
        y = 0.5 * y * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    output = C + rows.to(tl.int64)[:, None] * N + columns[None, :]
    tl.store(output, y.to(C.dtype.element_ty), mask=row_valid[:, None])


def quantize_rows(tensor):
    """(INT8 [rows, K], FP32 scales [rows]) of a CUDA tensor [..., K]."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    count, depth = rows.shape
    quantized = torch.empty((count, depth), device=rows.device, dtype=torch.int8)
    scales = torch.empty((count,), device=rows.device, dtype=torch.float32)
    if count:
        with torch.cuda.device(rows.device):
            _quantize_rows[(count,)](
                rows, quantized, scales, depth, rows.stride(0),
                BK=triton.next_power_of_2(depth), num_warps=8,
            )
    return quantized, scales


class Int8Linear(torch.nn.Module):
    """A CUDA linear layer with an INT8 weight [N, K] (per-row FP32 scales)
    and INT8 activations; ``gelu`` applies GELU (tanh) to the output."""

    def __init__(self, weight, bias, gelu=False):
        super().__init__()
        out_features, in_features = weight.shape
        if not weight.is_cuda:
            raise ValueError("INT8 linear layers need a CUDA device.")
        if in_features % _BK or out_features % _BN:
            raise ValueError(f"Unsupported INT8 linear shape {tuple(weight.shape)}.")
        quantized, scales = quantize_rows(weight)
        self.register_buffer("weight", quantized)
        self.register_buffer("weight_scale", scales)
        self.register_buffer("bias", bias.detach().clone())
        self.in_features, self.out_features, self.gelu = in_features, out_features, gelu

    def forward(self, hidden_states):
        quantized, scales = quantize_rows(hidden_states)
        rows = quantized.shape[0]
        output = torch.empty(
            (rows, self.out_features), device=quantized.device, dtype=hidden_states.dtype
        )
        if rows:
            grid = (triton.cdiv(rows, _BM) * (self.out_features // _BN),)
            with torch.cuda.device(quantized.device):
                _matmul[grid](
                    quantized, self.weight, output, scales, self.weight_scale, self.bias,
                    rows, self.out_features, self.in_features, GELU=self.gelu,
                    BM=_BM, BN=_BN, BK=_BK, GROUP=_GROUP, num_warps=_WARPS, num_stages=_STAGES,
                )
        return output.view(*hidden_states.shape[:-1], self.out_features)

    def extra_repr(self):
        gelu = ", gelu" if self.gelu else ""
        return f"in_features={self.in_features}, out_features={self.out_features}, int8{gelu}"


def _linear(*layers, gelu=False):
    weight = torch.cat([layer.weight for layer in layers])
    bias = torch.cat([layer.bias for layer in layers])
    return Int8Linear(weight, bias, gelu=gelu)


@torch.no_grad()
def quantize_block(block):
    """Replace a CUDA WanTransformerBlock's linear layers with Int8Linear."""
    self_attention, cross_attention = block.attn1, block.attn2
    self_attention.to_qkv = _linear(self_attention.to_q, self_attention.to_k, self_attention.to_v)
    cross_attention.to_kv = _linear(cross_attention.to_k, cross_attention.to_v)
    cross_attention.to_q = _linear(cross_attention.to_q)
    for attention in (self_attention, cross_attention):
        attention.to_out[0] = _linear(attention.to_out[0])
        attention.fused_projections = True
    del self_attention.to_q, self_attention.to_k, self_attention.to_v
    del cross_attention.to_k, cross_attention.to_v
    feed_forward = block.ffn.net
    if feed_forward[0].approximate != "tanh":
        raise ValueError("Expected Wan's tanh-approximated GELU.")
    feed_forward[0] = _linear(feed_forward[0].proj, gelu=True)
    feed_forward[2] = _linear(feed_forward[2])
    return block


# The checkpoint's names of the weights quantize_block stores in INT8.
QUANTIZED_WEIGHTS = tuple(
    f"{name}.weight"
    for name in (
        "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
        "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
        "ffn.net.0.proj", "ffn.net.2",
    )
)

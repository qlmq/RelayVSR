# Added in this fork (2027-01-02). Licensed under the Apache License, Version 2.0,
# like the rest of RelayVSR (see LICENSE). Adapted from the FlashVSR+ fork's
# models/fused_blocks.py and models/product_kernels.py (Apache License 2.0).
"""Wan's blocks for the tile attention, with INT8 linear layers whose kernels also do everything
that stands between two of them (refvsr_inference/kernels/wan_products.cu):

    Q, K, V      -> for ``prepare`` and ``attend`` (_tile_kernels.py), the input of ``out``
    out          -> hidden + gate * out, the input of the cross-attention's Q (LayerNorm)
    cross Q      -> ``cross_attend``: the attention's weights for the prompt's tokens
    cross out    -> hidden + out, the input of the feed-forward (LayerNorm)
    expand       -> GELU, the input of ``contract``
    contract     -> hidden + gate * contract, the input of the next block's Q, K and V (LayerNorm)

What never changes is in the weights: the modulation of the one timestep, and the prompt. The
cross-attention multiplies its weights straight by the values times ``out``'s weights.

Rows have a scale for each 128 channels, weights one for each output. The input of a product are
the channels of the hidden state times a factor for each, which has the modulation and balances
the weights' columns, and then times a Hadamard matrix in groups of 8, which spreads the largest
ones. The LayerNorm itself is applied to the result.
"""

from __future__ import annotations

import math

import torch

ROWS = 128  # tokens of a window
STEP = 128  # channels of a product's input that are multiplied at a time
TILE = 256  # outputs of a tile
STEP_BYTES = ROWS * STEP + ROWS * 4
LOWEST = 0.17  # GELU is above -LOWEST: its rows have no sign, and are that much higher
KEYS = 64  # of the cross-attention: the prompt's different tokens


def windows(tokens):
    return -(-tokens // ROWS)


def block_bytes(dim, ffn_dim, heads):
    """Of a FusedBlock: the weights, four numbers for each output, and the prompt's keys."""
    products = (3 * dim, dim), (dim, dim), (dim, dim), (dim, heads * KEYS), (ffn_dim, dim), (dim, ffn_dim)
    return sum(count * (depth + 16) for count, depth in products) + heads * KEYS * (dim // heads + 16)


def _by_bytes(x):
    """Channels [..., K] in the order of the bytes of a step: 32 j + 2 n + e has 8 n + 2 j + e."""
    return x.unflatten(-1, (-1, 16, 4, 2)).transpose(-3, -2).flatten(-4)


def _rotated(x):
    """Channels [..., K] times the Hadamard matrix, in the order of the bytes."""
    v = x.unflatten(-1, (-1, 2, 8, 4, 2))
    h = torch.ones(1, 1, device=x.device, dtype=x.dtype)
    for _ in range(3):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    v = torch.einsum("...nje,nm->...mje", v, h)
    return _by_bytes(v.flatten(-5))


def _by_heads(x):
    """Channels [..., D] in the order of the queries' registers: byte b of register c of lane j
    has (2 c + b / 2) * 8 + 2 j + b % 2. The same for the prompt's tokens in cross_attend's rows."""
    return x.unflatten(-1, (-1, 2, 4, 2)).transpose(-3, -2).flatten(-4)


def _by_strips(x):
    """Channels [..., D] in the order of the tile attention: 32 g + 8 j + 2 i + e has
    32 g + 8 i + 2 j + e."""
    return x.unflatten(-1, (-1, 4, 4, 2)).transpose(-3, -2).flatten(-4)


class Product(torch.nn.Module):
    """The weights and tables of one product, for the kernel ``product``."""

    def __init__(self, weight, bias, *, affine=None, gate=None, norm=None, rows="hidden"):
        """``weight`` [outputs, K] and ``bias`` in FP32. ``affine``: factor and shift after the
        LayerNorm of the input, None without one. ``gate``: of what is added to the hidden state.
        ``norm``: the weights of the RMSNorm that follows (then 1 / norm^2 is in ``factors``).
        ``rows``: where the input comes from: "hidden", the hidden state; "gelu"; or "given", with
        the columns of ``weight`` in the order of the bytes."""
        super().__init__()
        factor = torch.ones(weight.shape[1], device=weight.device)
        if affine is not None:
            bias = bias + weight @ affine[1]
            factor = affine[0].clone()
        if rows == "hidden":
            # Columns with large weights get a more precise input, and smaller weights.
            balance = weight.square().mean(0).sqrt().clamp_min(1e-6).sqrt()
            balance /= balance.mean()
            factor *= balance
            weight = _rotated(weight / balance) / 8
        elif rows == "gelu":
            weight = _by_bytes(weight)
        gain = weight.abs().amax(1).clamp_min(1e-12) / 127
        numbers = (weight / gain[:, None]).round_()
        others = None
        if affine is not None:  # the product with a row of ones
            others = (numbers @ _rotated(factor)) * gain
        if rows == "gelu":
            bias = bias - LOWEST * numbers.sum(1) * gain
        if gate is not None:
            gain, bias = gain * gate, bias * gate
            gain = torch.where(gain.abs() < 1e-12, 1e-12, gain)
            others = 1 / gain
        factors = None
        if norm is not None:
            gain, bias, others = gain * norm, bias * norm, others * norm
            factors = norm.square().reciprocal()
        # What the product before this one multiplies its output by: in its ``factors``, as
        # this tensor does not move with the block's weights (runtime.offload).
        self.input_factor = factor
        count, depth = numbers.shape
        packed = numbers.to(torch.int8).view(count // TILE, TILE, depth // STEP, 8, 16)
        self.register_buffer("weight", packed.permute(0, 2, 3, 1, 4).contiguous())
        pairs = torch.stack((gain, bias), 1).view(-1, 2, 2).transpose(1, 2)
        self.register_buffer("columns", pairs.contiguous())
        self.register_buffer("others", others)
        self.register_buffer("factors", factors)


def _halved(product):
    """For GELU: the kernel takes half of the product's result."""
    product.columns /= 2
    product.others /= 2
    return product


class FusedBlock(torch.nn.Module):
    """In place of a WanTransformerBlock, on the GPU. ``temb``: the projected timestep [6, dim],
    ``prompt``: the different tokens of the embedded prompt and how many there are of each."""

    def __init__(self, block, temb, prompt):
        super().__init__()

        def linear(*layers):
            return (torch.cat([getattr(layer, name).float() for layer in layers])
                    for name in ("weight", "bias"))

        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = block.scale_shift_table[0].float() + temb
        attention, cross, (expand, _, contract) = block.attn1, block.attn2, block.ffn.net
        norms = [norm.weight.float() for norm in (attention.norm_q, attention.norm_k)]
        ones = torch.ones_like(shift)
        self.project = Product(
            *linear(attention.to_q, attention.to_k, attention.to_v), affine=(1 + scale, shift),
            norm=torch.cat((*norms, ones)),
        )
        weight, bias = linear(attention.to_out[0])
        self.out = Product(_by_bytes(_by_strips(weight)), bias, gate=gate, rows="given")
        self.query = Product(
            *linear(cross.to_q), affine=(block.norm2.weight.float(), block.norm2.bias.float()),
            norm=cross.norm_q.weight.float(),
        )
        self.cross_out = self._prompt(cross, prompt, linear)
        self.expand = _halved(Product(*linear(expand.proj), affine=(1 + ffn_scale, ffn_shift)))
        self.contract = Product(*linear(contract), gate=ffn_gate, rows="gelu")
        self.out.factors = self.query.input_factor.clone()
        self.cross_out.factors = self.expand.input_factor.clone()
        # Of the block after this one, whose ``project`` reads what ``contract`` writes.
        self.contract.factors = torch.ones_like(shift)

    def _prompt(self, cross, prompt, linear):
        """The prompt's keys, and the product of the attention's weights with its values times
        ``to_out``'s weights."""
        tokens, counts = prompt
        heads, count = cross.heads, len(tokens)
        if count > KEYS:
            raise ValueError(f"Wan's tile attention takes prompts of up to {KEYS} different tokens.")
        keys, values = (
            torch.nn.functional.linear(tokens.float(), *linear(layer)) for layer in (cross.to_k, cross.to_v)
        )
        keys = keys * (keys.square().mean(-1, keepdim=True) + cross.norm_k.eps).rsqrt()
        keys = keys * cross.norm_k.weight.float()
        keys, values = (
            torch.nn.functional.pad(part.view(count, heads, -1).transpose(0, 1), (0, 0, 0, KEYS - count))
            for part in (keys, values)
        )
        # [heads][16 keys][32 channels][lane]: the registers of two times 8 keys.
        scale = keys.abs().amax(-1).clamp_min(1e-8) / 127
        packed = _by_heads((keys / scale[..., None]).round()).to(torch.int8)
        packed = packed.view(heads, KEYS // 16, 2, 8, -1, 2, 4, 4).permute(0, 1, 4, 3, 6, 2, 5, 7)
        self.register_buffer("keys", packed.contiguous())
        bias = torch.full((KEYS,), -1e9, device=keys.device)
        bias[:count] = counts.float().log2()
        terms = scale * (math.log2(math.e) / math.sqrt(keys.shape[-1])), bias.expand_as(scale)
        self.register_buffer("terms", torch.cat([t.reshape(heads, -1, 2) for t in terms], -1))

        # The weights of a row add up to 1, and the padding has most of it: its value becomes a
        # bias, and the others are differences from it. Each column is as large as the next, so
        # that the keys with large values, which have little weight, do not set the scales alone.
        weight, bias = linear(cross.to_out[0])
        products = torch.einsum("hkc,nhc->nhk", values, weight.view(len(weight), heads, -1))
        padding = products[:, :, counts.argmax(), None]
        products = products - padding
        products[:, :, count:] = 0
        sizes = products.square().mean(0).sqrt()
        products = _by_heads(products / sizes.clamp_min(1e-12)).flatten(1)
        self.register_buffer("sizes", sizes.contiguous())
        bias = bias + padding.sum((1, 2))
        return Product(products, bias, gate=torch.ones_like(bias), rows="given")

    def forward(self, tiles, *, self_attn_cache):
        """For the hidden state in ``tiles``, the TileKernels of this frame."""
        tiles.run(self, self_attn_cache)


def to_state(tokens):
    """The hidden state (wan_rows.cu) of tokens [T, C]."""
    count, channels = tokens.shape
    rows = tokens.new_zeros(windows(count) * ROWS, channels)
    rows[:count] = tokens
    rows = rows.view(-1, ROWS, channels // 32, 4, 4, 2).permute(0, 2, 4, 1, 3, 5)
    return rows.to(torch.float16).contiguous()


def from_state(state, count, dtype):
    """The inverse of to_state()."""
    rows = state.view(-1, state.shape[1], 4, ROWS, 4, 2).permute(0, 3, 1, 4, 2, 5)
    return rows.reshape(-1, 32 * state.shape[1])[:count].to(dtype)

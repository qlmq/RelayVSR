# Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
# like the rest of RelayVSR (see LICENSE).
"""Wan's spatial self-attention of one streaming frame as two CUDA C kernels
(WanTransformer3DModel.use_tile_attention; refvsr_inference/kernels/wan*.cu).

The queries of 8x16 tokens read the same keys, 24x48 tokens around them in each of the (up
to four) frames, and each query sees those of them that are in its own window of 22x40, the
trained one. ``prepare`` turns the output of the linear layers into INT8: normalized, and
rotated by the frame's own number, so that a KV plane (the INT8 keys and values of a frame,
half the size of BF16) never changes and is all that the cache holds. ``attend`` gives the
rows for the output layer in INT8 as well.

``cross_attend`` is the cross-attention with the fixed prompt: of its 512 tokens, 450 are
padding with the same key and value, which one key stands for.
"""

from __future__ import annotations

import math

import torch

from refvsr_inference.kernels.nvrtc import LATER, Kernels, stream

from ._int8_linear import Chunked

HEADS, HEAD = 24, 128  # attention heads and their channels
TIME, SPACE = 44, 42  # channels that the rotary embedding turns with the frame, the row and the column
WINDOW = 22, 40  # tokens that a query sees around it (the trained spatial window)
STRIPS = 6, 12  # strips of 4x4 tokens that a tile of 2x4 strips reads in each frame
THETA = 10000.0
SOFTMAX_SCALE = math.log2(math.e) / math.sqrt(HEAD)
KEYS = 64  # of the cross-attention


def tile_tables(height, width):
    """STRIPS and SEEN of wan_attention.cu for a grid of tokens, the most work first."""
    rows, columns = -(-height // 4), -(-width // 4)
    seen_rows, seen_columns = min(WINDOW[0], height), min(WINDOW[1], width)

    def within(value, high):
        return max(min(value, high), 0)

    def window(first, size, seen, half):  # of the first and the last query of a strip
        return (within(4 * first - half, size - seen), within(4 * first + 3 - half, size - seen))

    tiles = []
    for ty in range(0, rows, 2):
        for tx in range(0, columns, 4):
            y0 = within(ty - (STRIPS[0] - 2) // 2, rows - STRIPS[0])
            x0 = within(tx - (STRIPS[1] - 4) // 2, columns - STRIPS[1])
            pairs = [
                (y, x)
                for y in range(y0, min(y0 + STRIPS[0], rows))
                for x in range(x0, min(x0 + STRIPS[1], columns), 2)
            ]
            pairs.sort(key=lambda pair: abs(pair[0] - ty - 0.5) + 0.6 * abs(pair[1] - tx - 1))
            strips = [y * columns + x | (y - y0) << 24 | (x - x0) // 2 << 28 for y, x in pairs]
            strips += [0] * (STRIPS[0] * STRIPS[1] // 2 - len(strips))
            seen, work = [], 0
            for by, bx in ((ty + warp // 4, tx + warp % 4) for warp in range(8)):
                some = whole = 0
                if by < rows and bx < columns:
                    top, last_top = window(by, height, seen_rows, WINDOW[0] // 2)
                    left, last_left = window(bx, width, seen_columns, WINDOW[1] // 2)
                    for i, (y, x) in enumerate(pairs):
                        end = 4 * min(x + 2, columns)
                        some |= (
                            4 * y + 4 > top and 4 * y < last_top + seen_rows
                            and end > left and 4 * x < last_left + seen_columns
                        ) << i
                        whole |= (
                            4 * y >= last_top and 4 * y + 4 <= top + seen_rows
                            and 4 * x >= last_left and 4 * x + 8 <= left + seen_columns
                        ) << i
                work += some.bit_count()
                low = 0xFFFFFFFF
                seen.append((some & low, some >> 32 | y0 << 8 | by << 20,
                             whole & low, whole >> 32 | x0 << 8 | bx << 20))
            tiles.append((work, strips, seen))
    tiles.sort(key=lambda tile: -tile[0])
    return [strips for _, strips, _ in tiles], [seen for _, _, seen in tiles]


class TileKernels:
    """For one grid of tokens. Before a frame's first block: start(frame)."""

    FILES = "common.cu", "wan.cu", "wan_attention.cu"

    @staticmethod
    def supports(transformer):
        config, attention = transformer.config, transformer.blocks[0].attn1
        return (
            (config.num_attention_heads, config.attention_head_dim) == (HEADS, HEAD)
            and tuple(transformer.spatial_window or ()) == WINDOW
            and 1 <= transformer.temporal_context_frames <= 4
            and isinstance(attention.norm_q, torch.nn.RMSNorm)
        )

    @staticmethod
    def plane_bytes(height, width):
        """Of a KV plane: INT8 keys and values and four floats for each strip and head, and
        four zeros."""
        count = -(-height // 4) * -(-width // 4)
        return -(-(HEADS * count * (2 * 16 * HEAD + 16) + 16) // 256) * 256

    def __init__(self, height, width, eps, device):
        self.grid, self.device = (height, width), torch.device(device)
        self.frame = self.angles = None
        self.bytes = self.plane_bytes(height, width)
        count, tokens = -(-height // 4) * -(-width // 4), height * width
        with torch.cuda.device(self.device):
            kernels = Kernels(
                self.FILES, HEADS=HEADS, WINDOW_ROWS=WINDOW[0], WINDOW_COLUMNS=WINDOW[1],
                STRIP_ROWS=STRIPS[0], STRIP_COLUMNS=STRIPS[1],
                SOFTMAX_SCALE=f"{SOFTMAX_SCALE}f",
            )
        make = {"device": self.device}
        self.time_frequencies = self._frequencies(TIME)
        space = torch.arange(max(height, width), dtype=torch.float64, **make)[:, None]
        space = self._turns(space * self._frequencies(SPACE))
        grid = height, width, SPACE // 2, 2
        self.space = space[:height, None].expand(grid), space[None, :width].expand(grid)
        queries = torch.empty(HEADS, count, 4 * 32 * 16, dtype=torch.int8, **make)
        query_scales = torch.empty(HEADS, count, 16, **make)
        self.rows = torch.empty(tokens, HEADS * HEAD, dtype=torch.int8, **make)
        self.row_scales = torch.empty(tokens, HEADS, **make)
        strips, seen = tile_tables(height, width)
        counter = torch.zeros(1, dtype=torch.int32, **make)
        processors = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.squares = torch.empty(tokens, 3 * HEADS, **make)
        self._prepare = kernels.bind(
            "prepare", (processors,), 16 * 32,
            (LATER, self.squares, LATER, LATER, eps, eps, LATER, queries, query_scales, LATER,
             height, width),
        )
        shared = 3 * 4 * (2 * 16 * HEAD + 16) + 4 * (STRIPS[0] * STRIPS[1] // 2 + 7)
        self._attend = kernels.bind(
            "attend", (2 * processors,), 8 * 32,
            (queries, query_scales, LATER, LATER, LATER, LATER, self.rows, self.row_scales,
             torch.tensor(strips, dtype=torch.int32, **make),
             torch.tensor(seen, dtype=torch.uint32, **make), counter, len(strips), height, width),
            shared,
        )
        self.query_squares = self.squares.flatten()[: tokens * HEADS].view(tokens, HEADS)
        parts = min(-(-tokens // 16), max(1, round(2 * processors / HEADS)))
        self._cross_attend = kernels.bind(
            "cross_attend", (parts, HEADS), 8 * 32,
            (LATER, self.query_squares, LATER, LATER, LATER, self.rows, self.row_scales, eps,
             tokens),
        )

    def _frequencies(self, channels):
        steps = torch.arange(0, channels, 2, dtype=torch.float64, device=self.device)
        return THETA ** (-steps / channels)

    @staticmethod
    def _turns(angles):
        return torch.stack((angles.cos(), angles.sin()), -1).half()

    def start(self, frame):
        """The number of the frame whose blocks come next: its angles, by the GPU itself."""
        time = self._turns(self.time_frequencies * float(frame)).expand(*self.grid, -1, -1)
        self.frame, self.angles = frame, torch.cat((time, *self.space), -2)
        return self

    def __call__(self, projections, cache, query_norm, key_norm):
        """The attention output, as a Chunked, of the linear layers' [tokens, Q K V] in BF16,
        with the sums of its squares in ``self.squares``; the frame's keys and values go into
        ``cache``. The norms: the FP32 weights of the RMSNorms."""
        planes = cache.planes(self.bytes, self.device, self.frame)
        launches = stream()
        self._prepare(launches, projections, query_norm, key_norm, self.angles, planes[0])
        self._attend(launches, *planes, *[None] * (4 - len(planes)))
        return self._output()

    def _output(self):
        return Chunked(
            self.rows, self.row_scales, self.rows.shape[0], HEAD, HEADS * HEAD, HEAD, HEADS, 1
        )

    @staticmethod
    def cross_terms(key, value, query_weight):
        """What cross() takes of the projected prompt: ``key`` (normalized) and ``value``
        [tokens, HEADS, HEAD], with the weight of the queries' RMSNorm."""
        same = ((key == key[-1]) & (value == value[-1])).all(-1).all(-1)
        padding = int(same.flip(0).long().cumprod(0).sum())  # tokens at the end that are the same
        count = len(key) - padding + 1
        if count > KEYS:
            raise ValueError(f"Wan's tile attention takes prompts of up to {KEYS} tokens.")
        device = key.device
        key = key[:count].float() * query_weight.float().view(HEADS, HEAD) * SOFTMAX_SCALE
        pad = (0, 0, 0, 0, 0, KEYS - count)
        key = torch.nn.functional.pad(key, pad).to(torch.bfloat16).transpose(0, 1)
        value = torch.nn.functional.pad(value[:count].float(), pad).half().permute(1, 2, 0)
        # The lanes of cross_attend take the channels of a key, and give those of the output, in
        # this order; pieces of 16 bytes are shuffled as by place() in common.cu.
        lanes, two = range(4), range(2)
        order = [8 * j + 4 * s + 2 * b + e for s in two for b in two for j in lanes for e in two]
        key = key[..., [32 * g + c for g in lanes for c in order]]
        value = value[:, [64 * (n // 8) + 16 * j + 2 * (n % 8) + e
                          for n in range(HEAD // 8) for j in lanes for e in two]]

        def shuffled(rows):  # [..., rows, 8 pieces of 8]
            count = rows.shape[-2]
            row = torch.arange(count, device=device)[:, None]
            return rows.unflatten(-1, (8, 8))[..., row, torch.arange(8, device=device) ^ row % 8, :]

        key = shuffled(key.unflatten(-1, (2, 64)).transpose(1, 2)).contiguous()
        bias = torch.full((KEYS,), -1e6, device=device)
        bias[: count - 1] = 0
        bias[count - 1] = math.log2(padding)
        return key, shuffled(value).contiguous(), bias

    def cross(self, queries, terms):
        """The cross-attention output, as a Chunked, of the queries' linear layer [tokens, 3072]
        in BF16, with the sums of its squares in ``self.query_squares``."""
        self._cross_attend(stream(), queries, *terms)
        return self._output()

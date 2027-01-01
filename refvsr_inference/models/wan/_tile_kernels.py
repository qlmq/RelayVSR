# Added in this fork (2026-12-31; the fused products 2027-01-02). Licensed under the Apache
# License, Version 2.0, like the rest of RelayVSR (see LICENSE).
"""The CUDA C kernels of Wan's blocks (_fused_blocks.py) for a streaming frame: the products of
their INT8 linear layers, and the spatial self-attention in tiles (refvsr_inference/kernels/wan*.cu).

The queries of a tile of 8x16 tokens read the same keys in each of the (up to four) frames, and
each query sees those of them that are in its own window of 22x40, the trained one. Of the
frame itself they read all that is in their windows, of the earlier ones only the nearest keys
(READS). ``prepare`` turns the output of the linear layers into INT8: normalized, and
rotated by the frame's own number, so that a KV plane (the INT8 keys and values of a frame,
half the size of BF16) never changes and is all that the cache holds. ``attend`` gives the
rows for the output layer in INT8 as well.

``cross_attend`` is the cross-attention with the fixed prompt: of its 512 tokens, 450 are
padding with the same key and value, which one key stands for.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import torch

from refvsr_inference.kernels.nvrtc import LATER, Kernels, stream

from ._fused_blocks import ROWS, STEP_BYTES, TILE, from_state, to_state, windows

HEADS, HEAD = 24, 128  # attention heads and their channels
TIME, SPACE = 44, 42  # channels that the rotary embedding turns with the frame, the row and the column
WINDOW = 22, 40  # tokens that a query sees around it (the trained spatial window)
STRIPS = 8, 14  # strips of 4x4 tokens around a tile of 2x4 strips: all that its queries see
# How many times 4 of these strips a tile reads at most, of the frame and of those before it.
# Fewer in the blocks that hardly use the earlier frames would save another 1% of a keyframe.
READS = STRIPS[0] * STRIPS[1] // 4, 18, 10, 10
THETA = 10000.0
SOFTMAX_SCALE = math.log2(math.e) / math.sqrt(HEAD)
ADD, GELU, PROJECT, QUERY = 1, 2, 3, 4  # KIND of wan_products.cu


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
            warps = []
            for by, bx in ((ty + warp // 4, tx + warp % 4) for warp in range(8)):
                if by < rows and bx < columns:
                    top, last_top = window(by, height, seen_rows, WINDOW[0] // 2)
                    left, last_left = window(bx, width, seen_columns, WINDOW[1] // 2)
                    some = {
                        (y, x) for y, x in pairs
                        if 4 * y + 4 > top and 4 * y < last_top + seen_rows
                        and 4 * min(x + 2, columns) > left and 4 * x < last_left + seen_columns
                    }
                    whole = {
                        (y, x) for y, x in some
                        if 4 * y >= last_top and 4 * y + 4 <= top + seen_rows
                        and 4 * x >= last_left and 4 * x + 8 <= left + seen_columns
                    }
                    warps.append((some, whole))
                else:
                    warps.append((set(), set()))
            pairs = [pair for pair in pairs if any(pair in some for some, _ in warps)]
            # By the weight that the trained windows give them, on average.
            pairs.sort(key=lambda pair: abs(pair[0] - ty - 0.5) + 0.49 * abs(pair[1] - tx - 1))
            strips = [y * columns + x | (y - y0) << 24 | (x - x0) // 2 << 28 for y, x in pairs]
            strips = [len(pairs), *strips, *[0] * (STRIPS[0] * STRIPS[1] // 2 - len(pairs))]
            seen = []
            for masks in warps:
                some, whole = (sum((pair in mask) << i for i, pair in enumerate(pairs)) for mask in masks)
                low = 0xFFFFFFFF
                seen.append((some & low, some >> 32 | ty << 24, whole & low, whole >> 32 | tx << 24))
            tiles.append((sum(len(some) for some, _ in warps), strips, seen))
    tiles.sort(key=lambda tile: -tile[0])
    return [strips for _, strips, _ in tiles], [seen for _, _, seen in tiles]


class TileKernels:
    """For one grid of tokens. A frame: begin(its tokens, its number), run() for every block, and
    end()."""

    @staticmethod
    def supports(transformer):
        config, block = transformer.config, transformer.blocks[0]
        return (
            (config.num_attention_heads, config.attention_head_dim) == (HEADS, HEAD)
            and tuple(transformer.spatial_window or ()) == WINDOW
            and 1 <= transformer.temporal_context_frames <= 4
            and config.ffn_dim % (7 * TILE) == 0
            and isinstance(block.attn1.norm_q, torch.nn.RMSNorm)
            and isinstance(block.norm2, torch.nn.LayerNorm)
        )

    @staticmethod
    def plane_bytes(height, width):
        """Of a KV plane: INT8 keys and values and four floats for each strip and head, and
        four zeros."""
        count = -(-height // 4) * -(-width // 4)
        return -(-(HEADS * count * (2 * 16 * HEAD + 16) + 16) // 256) * 256

    def __init__(self, height, width, ffn_dim, eps, device):
        self.grid, self.device = (height, width), torch.device(device)
        self.frame = self.angles = None
        self.bytes = self.plane_bytes(height, width)
        self.tokens = height * width
        count, self.windows = -(-height // 4) * -(-width // 4), windows(self.tokens)
        processors = torch.cuda.get_device_properties(self.device).multi_processor_count
        macros = {"HEADS": HEADS, "EPS": f"{float(eps)!r}f"}

        def product(name, kind, steps, tiles, norm=0, unsigned=0):
            # As they are written, the loads overlap the products: ptxas moves them.
            options = [] if kind == GELU else ["-Xptxas", "-O1"]
            with torch.cuda.device(self.device):
                kernels = Kernels(
                    ("common.cu", "wan_rows.cu", "wan_products.cu"), options, KIND=kind, STEPS=steps,
                    NORM=norm, UNSIGNED=unsigned, GROUP=7 if kind == GELU else 6, product=name, **macros,
                )
            return kernels.bind(
                name, (min(processors, self.windows * tiles),), 256,
                (*[LATER] * 10, self.windows, tiles), 2 * (STEP_BYTES + TILE * 128) if steps else 0,
            )

        def attention():
            with torch.cuda.device(self.device):
                return Kernels(
                    ("common.cu", "wan_rows.cu", "wan.cu", "wan_attention.cu"),
                    WINDOW_ROWS=WINDOW[0], WINDOW_COLUMNS=WINDOW[1], STRIP_ROWS=STRIPS[0],
                    STRIP_COLUMNS=STRIPS[1], SOFTMAX_SCALE=f"{SOFTMAX_SCALE}f", **macros,
                )

        dim = HEADS * HEAD
        with ThreadPoolExecutor() as pool:  # the first time takes seconds, later they are on disk
            kernels = pool.submit(attention)
            products = [
                pool.submit(product, *given)
                for given in (
                    ("first_rows", ADD, 0, dim // TILE),
                    ("project", PROJECT, dim // 128, 3 * dim // TILE, 1),
                    ("out", ADD, dim // 128, dim // TILE),
                    ("query", QUERY, dim // 128, dim // TILE, 1),
                    ("cross_out", ADD, HEADS // 2, dim // TILE, 0, 1),
                    ("expand", GELU, dim // 128, ffn_dim // TILE, 1),
                    ("contract", ADD, ffn_dim // 128, dim // TILE, 0, 1),
                )
            ]
            kernels = kernels.result()
            (self._first_rows, self._project, self._out, self._query, self._cross_out, self._expand,
             self._contract) = (job.result() for job in products)
        make = {"device": self.device}
        self.time_frequencies = self._frequencies(TIME)
        space = torch.arange(max(height, width), dtype=torch.float64, **make)[:, None]
        space = self._turns(space * self._frequencies(SPACE))
        grid = height, width, SPACE // 2, 2
        self.space = space[:height, None].expand(grid), space[None, :width].expand(grid)
        queries = torch.empty(HEADS, count, 4 * 32 * 16, dtype=torch.int8, **make)
        query_scales = torch.empty(HEADS, count, 16, **make)
        size = self.windows, HEADS
        # The input of the next product, the sums for its LayerNorm, and that of an output layer.
        self.rows = torch.empty(*size, STEP_BYTES, dtype=torch.uint8, **make)
        self.stats = torch.empty(self.windows, ROWS, HEADS, 2, **make)
        self.attended = torch.empty(*size, STEP_BYTES, dtype=torch.uint8, **make)
        self.squares = torch.empty(2, self.windows, ROWS, HEADS, **make)
        self.queries = torch.empty(*size, ROWS, HEAD, dtype=torch.int8, **make)
        self.query_scales = torch.empty(*size, ROWS, **make)
        self.project_bytes = 2 * 3 * dim * self.windows * ROWS
        self.expanded_bytes = self.windows * (ffn_dim // 128) * STEP_BYTES
        strips, seen = tile_tables(height, width)
        counter = torch.zeros(1, dtype=torch.int32, **make)
        self._prepare = kernels.bind(
            "prepare", (processors,), 16 * 32,
            (LATER, self.squares, LATER, queries, query_scales, LATER, height, width),
        )
        shared = 3 * 4 * (2 * 16 * HEAD + 16) + 4 * (STRIPS[0] * STRIPS[1] // 2 + 8)
        strips, seen = (
            torch.tensor(table, dtype=dtype, **make)
            for table, dtype in ((strips, torch.int32), (seen, torch.uint32))
        )
        reads = [sum(n << 8 * i for i, n in enumerate(READS[:frames])) for frames in range(1, 5)]
        self._attend = [
            kernels.bind(
                "attend", (2 * processors,), 8 * 32,
                (queries, query_scales, *[LATER] * 4, self.attended, strips, seen, counter, units,
                 len(strips), height, width),
                shared,
            )
            for units in reads
        ]
        self._cross_attend = kernels.bind(
            "cross_attend", (self.windows, HEADS // 2), 8 * 32,
            (self.queries, self.query_scales, self.squares, LATER, LATER, LATER, self.attended),
        )

    def _frequencies(self, channels):
        steps = torch.arange(0, channels, 2, dtype=torch.float64, device=self.device)
        return THETA ** (-steps / channels)

    @staticmethod
    def _turns(angles):
        return torch.stack((angles.cos(), angles.sin()), -1).half()

    def begin(self, tokens, frame, block):
        """A frame's tokens [T, C] and its number. ``block``: the first one."""
        time = self._turns(self.time_frequencies * float(frame)).expand(*self.grid, -1, -1)
        angles = torch.cat((time, *self.space), -2)  # [H, W, D / 2, 2]
        # In the order that _by_strips() gives the channels.
        self.angles = angles.unflatten(-2, (4, 4, 4)).transpose(-3, -2).contiguous()
        self.frame, self.state = frame, to_state(tokens)
        factors = block.project.input_factor
        self._first_rows(stream(), None, None, None, None, None, factors, self.state, self.rows, None, self.stats)

    def end(self, dtype):
        """The frame's tokens after the last block."""
        tokens, self.state = from_state(self.state, self.tokens, dtype), None
        return tokens

    def run(self, block, cache):
        """A block. The frame's keys and values go into ``cache``."""
        launches, state, rows, stats = stream(), self.state, self.rows, self.stats

        def tables(product):
            return product.weight, product.columns, product.others, product.factors

        planes = cache.planes(self.bytes, self.device, self.frame)
        heads = torch.empty(self.project_bytes, dtype=torch.uint8, device=self.device)
        self._project(launches, rows, stats, *tables(block.project), None, heads, None, self.squares)
        self._prepare(launches, heads, self.angles, planes[0])
        del heads
        self._attend[len(planes) - 1](launches, *planes, *[None] * (4 - len(planes)))
        self._out(launches, self.attended, None, *tables(block.out), state, rows, None, stats)

        self._query(launches, rows, stats, *tables(block.query), None, self.queries, self.query_scales, self.squares)
        self._cross_attend(launches, block.keys, block.terms, block.sizes)
        self._cross_out(launches, self.attended, None, *tables(block.cross_out), state, rows, None, stats)

        expanded = torch.empty(self.expanded_bytes, dtype=torch.uint8, device=self.device)
        self._expand(launches, rows, stats, *tables(block.expand), None, expanded, None, None)
        self._contract(launches, expanded, None, *tables(block.contract), state, rows, None, stats)

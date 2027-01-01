# Added in this fork (2026-12-31; other areas 2027-01-02). Licensed under the Apache License,
# Version 2.0, like the rest of RelayVSR (see LICENSE).
"""Flash's transformer and pixel head in INT8, with one key area per query tile
(FlashVSRConditionNet.use_tile_attention).

The CUDA C kernels of refvsr_inference/kernels do everything but the two encoders' convolutions:
the ten layers, for the keyframes and for the frames, and the pixel head up to finished RGB. From
one kernel to the next the tokens stay in the order in which the registers hold them (flash_rows.cu).

The queries of a tile of 8x16 tokens share the keys around it (AREAS); every other layer moves
these tiles by half a tile, so that their edges do not add up. A query sees a video key only
within the trained window's columns.

What a layer remembers of a frame or a keyframe, its KV plane, is INT8 too: the keys rotated
(those of the previous frame stay at its position: the queries turn back instead) and minus
SHIFT, about their mean, which changes no softmax and uses the range better. The mean is
almost the same in all videos, so it comes from a neutral keyframe (zeros).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from types import SimpleNamespace

import torch

from refvsr_inference.color import RGB48_WHITE
from refvsr_inference.kernels.nvrtc import LATER, Kernels, stream

DIM, HEADS, GROUPS, HEAD = 512, 8, 2, 64  # channels, heads of queries and of keys, their channels
FEATURES = 1024  # of the pixel head
PIXELS = 16 * 16 * 3  # of a token
MAGIC = 12582912.0  # common.cu
# The order in which a product takes 32 channels: its byte 16 (m // 2) + 4 j + 2 (m % 2) + e is
# channel 8 m + 2 j + e.
_ORDER = [
    8 * m + 2 * j + e for half in (0, 2) for j in range(4) for m in (half, half + 1) for e in (0, 1)
]

# The keys that the queries of a tile see, in strips of 4x4 tokens (a tile is 2x4 of them): how
# many on each side of the tile in its own rows, in the next ones above and below, and so on.
# For each layer: in the two keyframes, in the frame itself and in the one before it. The
# layers need very different ones: each area was made smaller where that changed the output the
# least, and larger where it brought it closest to that of the trained windows. Smaller ones
# for the keyframes in the last two layers cost detail (1 to 2%), although not PSNR.
AREAS = (
    ((2, 0), (1, 1), (1, 1)),
    ((2, 0), (1, 1), (0,)),
    ((3, 1, 0), (3, 2, 1), (0, 0)),
    ((2, 1), (1, 1), (1, 1)),
    ((2, 0), (1, 1), (1, 1)),
    ((3, 1, 0), (1, 1), (1, 1)),
    ((2, 0), (1, 1, 0), (1, 1)),
    ((2, 0), (2, 1, 0), (1, 1)),
    ((2, 2, 2), (1, 1), (1, 1)),
    ((2, 2, 2), (1, 1), (1, 1)),
)
KEYFRAME = (2, 1, 0)  # of a keyframe itself, in all layers


def strips_of(area):
    return sum(2 * (4 + 2 * beside) for beside in area)


MOST_STRIPS = max(strips_of(area) for areas in (*AREAS, (KEYFRAME,)) for area in areas)
# The kernel takes 8 strips of a plane at a time.
MOST_UNITS = max(
    sum(-(-strips_of(area) // 8) for area in (still, still, *video)) for still, *video in AREAS
)


def lane_order(values, tile=128):
    """[N] -> [N / tile][j][n][e]: output 8 n + 2 j + e of a tile, as the lanes read them."""
    return values.float().view(-1, tile // 8, 4, 2).transpose(1, 2).contiguous()


def int8_weights(weight, bias=None, *, tile=128):
    """(W, TABLE) of products.cu for a linear layer, ``tile`` outputs at a time."""
    weight = weight.float()
    outputs, inputs = weight.shape
    scale = weight.abs().amax(1).clamp_min(1e-12) / 127
    order = torch.tensor(_ORDER, device=weight.device)
    order = (torch.arange(0, inputs, 32, device=weight.device)[:, None] + order).flatten()
    pieces = torch.round(weight / scale[:, None]).to(torch.int8)[:, order]
    pieces = pieces.view(outputs, inputs // 128, 8, 16)
    rows, columns = torch.arange(outputs), torch.arange(8)
    place = (columns[None] ^ (rows[:, None] & 7)).to(weight.device)
    pieces = pieces.gather(2, place[:, None, :, None].expand_as(pieces))
    bias = torch.zeros_like(scale) if bias is None else bias
    table = [lane_order(values, tile) for values in (scale, -MAGIC * scale, bias)]
    return pieces.reshape(outputs, inputs).contiguous(), torch.stack(table, 1).contiguous()


def tile_items(rows, columns, shifted, areas):
    """(ITEMS, STRIPS) of attend for a grid of strips. ``areas``: for each plane, the strips
    that a tile reads beside itself in its own rows, in the next ones outside of it, and so on."""

    def area(y, x, beside):
        return [
            row * columns + column | column << 20
            for row in range(max(y - len(beside) + 1, 0), min(y + 1 + len(beside), rows))
            for out in [beside[max(y - row, row - y - 1, 0)]]
            for column in range(max(x - out, 0), min(x + 4 + out, columns))
        ]

    across = (columns + 2 * shifted + 3) // 4
    work, table = [], []
    for tile in range((rows + shifted + 1) // 2 * across):
        y, x = 2 * (tile // across) - shifted, 4 * (tile % across) - 2 * shifted
        queries = len(area(y, x, (0,)))
        seen = [area(y, x, beside) for beside in areas]
        table += [strips + [0] * (MOST_STRIPS - len(strips)) for strips in seen + [[]] * (4 - len(seen))]
        if not queries:
            continue
        heads = HEADS // GROUPS if queries <= 4 else HEADS // GROUPS // 2  # for 16 warps
        halves = sum(-(-len(strips) // 4) for strips in seen)
        counts = sum(len(strips) << 8 * plane for plane, strips in enumerate(seen))
        work += [
            (-halves, tile | first << 16 | heads << 20, counts) for first in range(0, HEADS, heads)
        ]
    return [item for _, *item in sorted(work, key=lambda entry: entry[0])], table


def cubic_weights(scale, a=-0.75):
    """[scale][4]: PyTorch's bicubic weights of the input rows around each output row."""

    def near(t):
        return ((a + 2) * t - (a + 3)) * t * t + 1

    def far(t):
        return ((a * t - 5 * a) * t + 8 * a) * t - 4 * a

    offsets = [(2 * k + 1) / (2 * scale) for k in range(scale)]
    return [(far(t + 1), near(t), near(1 - t), far(2 - t)) for t in offsets]


class FrameKernels:
    """The layers and the pixel head of ``net``, a FlashVSRConditionNet, as INT8 kernels.
    Finished frames are RGB [height, width, 3] in uint8, or with ``deep`` in uint16 with white
    at RGB48_WHITE."""

    PRODUCTS = "common.cu", "flash_rows.cu", "products.cu", "flash.cu", "flash_pixels.cu"
    ATTENTION = "common.cu", "flash_rows.cu", "flash_attention.cu"
    PART = 512  # strips of 16 tokens that the FFN takes at a time, to stay in the GPU's cache

    @staticmethod
    def supports(net):
        block = net.backbone.blocks[0]
        attention, hidden = block.attention, block.feed_forward.down.weight.shape[1]
        return (
            net.spatial_attention is not None
            and net.condition_mode == "endpoints"
            and net.backbone.max_video_frames == 2
            and (net.dim, attention.num_heads, attention.num_kv_groups) == (DIM, HEADS, GROUPS)
            and hidden % 64 == 0
            and net.residual_projection.weight.shape == (PIXELS, FEATURES)
        )

    @staticmethod
    def plane_bytes(count):
        """Of a KV plane with ``count`` strips: INT8 keys and values, and their scales."""
        return -(-GROUPS * (2 * 16 * HEAD * count + 4 * count + 4 * HEAD) // 64) * 64

    def __init__(self, net, *, deep=False):
        blocks = net.backbone.blocks
        self.device = net.residual_projection.weight.device
        self.scale, self.deep, self.rope = net.upscale_factor, deep, net.backbone.rope
        self.half_window = net.spatial_attention.video[1] // 2
        self.hidden = blocks[0].feed_forward.down.weight.shape[1]
        self.encoders = [
            [layer for layer in encoder if isinstance(layer, torch.nn.Conv2d)]
            for encoder in (net.lr_encoder.layers, [net.condition_encoder.projection])
        ]
        self.starts = [
            (*map(lane_order, (layers[-1].bias, norm.weight)), float(norm.eps), lane_order(embedding))
            for layers, norm, embedding in zip(
                self.encoders,
                (net.lr_encoder.norm, net.condition_encoder.norm),
                (net.video_type_embedding, net.condition_type_embedding),
                strict=True,
            )
        ]
        self.layers = [self._layer(block) for block in blocks]
        self.features = int8_weights(net.spatial_head[0].weight, net.spatial_head[0].bias)
        # The outputs by row of a token's pixels, then by pixel, instead of by color.
        values = torch.arange(48, device=self.device)
        order = torch.cat([values % 3 * 256 + row * 16 + values // 3 for row in range(16)])
        head = net.residual_projection
        self.pixels = int8_weights(head.weight[order], head.bias[order], tile=96)
        self.grid = self.size = None

    def _layer(self, block):
        attention, feed_forward = block.attention, block.feed_forward

        def joined(*layers):
            weights, biases = ([getattr(x, name) for x in layers] for name in ("weight", "bias"))
            return int8_weights(torch.cat(weights), torch.cat(biases))

        # 8 channels of the gate, the same 8 of up, and so on.
        gate_up = feed_forward.gate_up_proj.weight.view(2, -1, 8, DIM).transpose(0, 1)
        key_norm, value_norm = attention.key_norm, attention.value_norm
        return SimpleNamespace(
            norms=[
                (lane_order(norm.weight), float(norm.eps))
                for norm in (block.attention_norm, block.feed_forward_norm)
            ],
            video=joined(attention.query, attention.key, attention.value),
            still=joined(attention.query, attention.condition_key, attention.condition_value),
            shift=torch.zeros(GROUPS, HEAD, device=self.device),
            key_weight=key_norm.weight.float().contiguous(),
            value_weight=value_norm.weight.float().contiguous(),
            epsilons=(float(key_norm.eps), float(value_norm.eps)),
            output=int8_weights(attention.output.weight, attention.output.bias),
            up=int8_weights(gate_up.reshape(-1, DIM)),
            down=int8_weights(feed_forward.down.weight, tile=64),
        )

    def _buffer(self, *shape, dtype=torch.int8):
        return torch.zeros(shape, dtype=dtype, device=self.device)

    def _prepare(self, height, width):
        """The buffers and launches for frames of ``height`` x ``width`` tokens."""
        if self.grid == (height, width):
            return
        self.launches = self.size = None
        self.grid = height, width
        rows, columns = -(-height // 4), -(-width // 4)
        self.columns, self.count = columns, rows * columns
        count, buffer = self.count, self._buffer

        def kernels(files, *options):
            with torch.cuda.device(self.device):
                return Kernels(
                    files, options, HIDDEN=self.hidden, FEATURES=FEATURES,
                    HALF_WINDOW=self.half_window, MOST_STRIPS=MOST_STRIPS, MOST_UNITS=MOST_UNITS,
                    PARTIAL=int(height % 4 != 0 or width % 4 != 0), UPSCALE=self.scale,
                    SOFTMAX_SCALE=f"{math.log2(math.e) / math.sqrt(HEAD)}f", DEEP=int(self.deep),
                    WHITE=f"{float(RGB48_WHITE)}f",
                )

        with ThreadPoolExecutor() as pool:  # the first time takes seconds, later they are on disk
            attention = pool.submit(kernels, self.ATTENTION)
            # The products run faster in the order in which they are written.
            self.kernels = k = kernels(self.PRODUCTS, "-Xptxas", "-O1")
            attention = attention.result()
        self.processors = (torch.cuda.get_device_properties(self.device).multi_processor_count,)

        def rows_of(*shape):  # INT8, with a scale for each token and the last dimension
            return buffer(*shape), buffer(*shape[:-1], 16, dtype=torch.float32)

        def angles(positions, inverse_frequencies):
            positions = torch.tensor(positions, dtype=torch.float32, device=self.device)
            table = torch.outer(positions, inverse_frequencies.float().to(self.device))
            return torch.stack((table.cos(), table.sin()), -1).contiguous()

        rope = (
            angles(range(4 * rows), self.rope.height_inv_freq),
            angles(range(4 * columns), self.rope.width_inv_freq),
            angles([-1], self.rope.temporal_inv_freq),
        )
        parts = max(1, round(count / self.PART))
        part = -(-count // parts)
        self.x = x = buffer(count, 16 * DIM, dtype=torch.bfloat16)
        self.a = a = rows_of(count, 16 * DIM)
        q, out = rows_of(HEADS, count, 16 * HEAD), rows_of(HEADS, count, 16 * HEAD)
        q += rows_of(HEADS, count, 16 * 16)  # what the previous frame's keys need of it
        values = buffer(count, 16 * GROUPS * HEAD, dtype=torch.bfloat16)
        highest = [buffer(GROUPS, HEAD, dtype=torch.float32) for _ in range(2)]
        hidden = rows_of(part, self.hidden // 64, 16 * 64)
        taken = buffer(1, dtype=torch.int32)

        @lru_cache(None)
        def attend(shifted, areas):
            items, strips = (
                torch.tensor(table, dtype=torch.int32, device=self.device)
                for table in tile_items(rows, columns, shifted, areas)
            )
            planes = [LATER] * len(areas) + [None] * (4 - len(areas))
            arguments = *q, *planes, *out, items, strips, len(items), taken, height, width, shifted
            shared = 4 * 16 * 1024 + 4 * (2 * 4 * HEAD + 2 * 512 + 16 * 16)
            shared += 4 * (2 * 8 * MOST_UNITS + 1 + 2 * 4)
            return attention.bind("attend", self.processors, 512, arguments, shared)

        def attends(index):
            """By the number of planes: a keyframe itself, or two and one or two frames."""
            still, now, before = AREAS[index]
            areas = (KEYFRAME,), (still, still, now), (still, still, now, before)
            return {len(seen): attend(index % 2, seen) for seen in areas}

        def launches(index, layer):
            own, other = highest[index % 2], highest[1 - index % 2]

            def qkv(weights):
                after = (
                    *rope, layer.shift, layer.key_weight, *layer.epsilons, *q, LATER, values,
                    own, other, height, width,
                )
                return self._product("qkv", weights, a, after, extra=4 * GROUPS * HEAD)

            def feed_forward(first):
                number = min(part, count - first)
                yield k.bind("quantize", (number,), 128, (x[first:], *layer.norms[1], *a))
                yield self._product("up", layer.up, a, (*hidden, number))
                yield self._product("down", layer.down, hidden, (x[first:], number))

            return SimpleNamespace(
                quantize=k.bind("quantize", (count,), 128, (x, *layer.norms[0], *a)),
                video=qkv(layer.video),
                still=qkv(layer.still),
                values=k.bind(
                    "quantize_values", (count,), 32 * GROUPS,
                    (values, own, layer.value_weight, LATER, count),
                ),
                attend=attends(index),
                rest=[
                    self._product("project", layer.output, out, (x, count)),
                    *(launch for first in range(0, count, part) for launch in feed_forward(first)),
                ],
            )

        self.launches = [launches(index, layer) for index, layer in enumerate(self.layers)]
        self.begin_video, self.begin_still = (
            k.bind("begin", (columns, rows), 128, (LATER, height, width, *start, x))
            for start in self.starts
        )
        self.activations, pixels = [], height * width  # of a convolution's output
        for layer, after in zip(self.encoders[0][-2::-1], self.encoders[0][:0:-1], strict=True):
            pixels *= after.stride[0] * after.stride[1]
            groups = layer.out_channels // 8
            vectors = pixels * groups
            arguments = LATER, layer.bias.float().contiguous(), groups, vectors
            self.activations.insert(0, k.bind("activate", (-(-vectors // 1024),), 256, arguments))
        self._find_shift()

    def _product(self, name, weights, before, after, extra=0):
        """The launch of a kernel of products.cu's kind."""
        outputs, inputs = weights[1].shape[2:].numel(), weights[0].shape[1]
        shared = outputs * inputs + 3 * 4 * outputs + 4 + extra
        return self.kernels.bind(name, self.processors, 512, (*before, *weights, *after), shared)

    def _prepare_finish(self, size):
        """The pixel head's buffers and launches for frames cut to ``size`` in pixels."""
        if self.size == size:
            return
        self.size = size
        height, width = self.grid
        k, factor = self.kernels, 16 // self.scale  # input pixels of a token
        ones = torch.ones(DIM, device=self.device)
        head = self._buffer(self.count, FEATURES // 64, 16 * 64), self._buffer(
            self.count, FEATURES // 64, 16, dtype=torch.float32
        )
        base = self._buffer(*size, 3, dtype=torch.float16)
        cubic = torch.tensor(cubic_weights(self.scale), device=self.device)
        self.head = [
            k.bind("quantize", (self.count,), 128, (self.x, ones, -1.0, *self.a)),
            self._product("features", self.features, self.a, (*head, self.count)),
        ]
        self.enlarge = k.bind(
            "enlarge", (-(-size[1] // 64), -(-size[0] // 8)), 256,
            (LATER, factor * height, factor * width, cubic, base, *size),
        )
        self.finish = self._product(
            "pixels", self.pixels, head, (base, LATER, self.count, self.columns, *size)
        )

    def _new_planes(self):
        size = len(self.layers), self.plane_bytes(self.count)
        return torch.empty(size, dtype=torch.uint8, device=self.device).unbind()

    def _find_shift(self):
        height, width = self.grid
        keys = GROUPS * self.count * 16 * HEAD

        def set_shift(layer, plane):
            key = plane[:keys].view(torch.int8).view(GROUPS, self.count, 16, HEAD).float()
            scale = plane[2 * keys :].view(torch.float32)[: GROUPS * self.count]
            mean = (key * scale.view(GROUPS, self.count, 1, 1)).sum((1, 2)) / (height * width)
            order = [32 * half + channel for half in range(HEAD // 32) for channel in _ORDER]
            layer.shift[:, order] = mean

        for layer in self.layers:
            layer.shift.zero_()
        self._prime(torch.zeros(height, width, DIM, dtype=torch.bfloat16, device=self.device), set_shift)

    def _encode(self, layers, x):
        """The output [height, width, DIM] of an encoder's convolutions, but for the last bias."""
        if x.shape[0] != 1:
            raise ValueError("Tile attention processes one video at a time.")
        x = x.to(torch.bfloat16, memory_format=torch.channels_last)
        for layer, activate in zip(layers, (*self.activations[: len(layers) - 1], None), strict=True):
            x = torch.nn.functional.conv2d(x, layer.weight, None, layer.stride, layer.padding)
            x = x.contiguous(memory_format=torch.channels_last)
            if activate is not None:
                activate(stream(), x)
        return x[0].permute(1, 2, 0)

    def _prime(self, tokens, set_shift=None):
        at, planes = stream(), self._new_planes()
        self.begin_still(at, tokens)
        for layer, run, plane in zip(self.layers, self.launches, planes, strict=True):
            run.quantize(at)
            run.still(at, plane)
            if set_shift is not None:
                set_shift(layer, plane)
                run.still(at, plane)
            run.values(at, plane)
            if plane is not planes[-1]:
                run.attend[1](at, plane)
                for launch in run.rest:
                    launch(at)
        return planes

    def prime(self, latent):
        """The KV planes of a keyframe, one for each layer, from its latent [1, channels,
        height, width]."""
        self._prepare(*latent.shape[-2:])
        return self._prime(self._encode(self.encoders[1], latent))

    def frame(self, lr_frame, still, before, *, size, history_only=False):
        """(the finished frame, cut to ``size`` in pixels, its KV planes) from the padded input
        [1, 3, height, width]. ``still``: for each layer, the planes of the two keyframes;
        ``before``: the previous frame's planes, or None for each layer."""
        self._prepare(*(side * self.scale // 16 for side in lr_frame.shape[-2:]))
        at, planes = stream(), self._new_planes()
        self.begin_video(at, self._encode(self.encoders[0], lr_frame))
        for run, plane, keys, last in zip(self.launches, planes, still, before, strict=True):
            run.quantize(at)
            run.video(at, plane)
            run.values(at, plane)
            if history_only and plane is planes[-1]:
                return None, planes
            keys = (*keys, plane) if last is None else (*keys, plane, last)
            run.attend[len(keys)](at, *keys)
            for launch in run.rest:
                launch(at)
        self._prepare_finish(tuple(size))
        dtype = torch.uint16 if self.deep else torch.uint8
        rgb = torch.empty((*size, 3), dtype=dtype, device=self.device)
        for launch in self.head:
            launch(at)
        self.enlarge(at, lr_frame.to(torch.bfloat16).contiguous())
        self.finish(at, rgb)
        return rgb, planes

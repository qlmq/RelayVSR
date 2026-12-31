# Modified in this fork (2026-12-21): the 2x model (Wan reads the native frame and
# the padding grid follows the scale); optional resizing of the input (lr_size).
# 2026-12-24: the frame two windows share is decoded for its history only, or not
# again (reuse_history). 2026-12-31: the next frame is uploaded ahead (FrameUpload).
"""Bounded-lookahead collaboration with immediate, ordered frame delivery."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice

import torch
import torch.nn.functional as F

from .timing import DeviceSpan


@dataclass(frozen=True)
class InputFrame:
    index: int
    rgb: torch.Tensor  # uint8 CHW, native LR
    source_time: float = 0.0  # seconds relative to the session origin
    arrival_time: float = 0.0


@dataclass(frozen=True)
class OutputFrame:
    index: int
    rgb: torch.Tensor  # GPU/CPU float BCHW in [-1,1]; from Flash's tile kernels, finished HWC
    source_time: float
    arrival_time: float
    window_start: int
    window_end: int
    timings: tuple[tuple[str, DeviceSpan], ...] = ()


def prepare_lr(frame: torch.Tensor, *, device, dtype, stride: int = 8, size=None):
    """Normalize native RGB and pad for the Wan latent/patch grid; with ``size``
    (height, width), resize it to that first, if it is another size."""
    if frame.ndim != 3 or frame.shape[0] != 3 or frame.dtype != torch.uint8:
        raise ValueError("Streaming input must be uint8 RGB [3,H,W].")
    h, w = frame.shape[-2:]
    if min(h, w) <= 0:
        raise ValueError("Frame dimensions must be positive.")
    x = frame.unsqueeze(0).to(device=device, non_blocking=True)
    if size is None or (h, w) == tuple(size):
        x = x.to(dtype).div(127.5).sub(1.0)
    else:
        # antialias: the filter widens when shrinking, so nothing folds back.
        h, w = size
        x = F.interpolate(x.float(), size=(h, w), mode="bicubic", align_corners=False, antialias=True)
        x = x.clamp_(0, 255).div_(127.5).sub_(1.0).to(dtype)
    return F.pad(x, (0, (-w) % stride, 0, (-h) % stride), mode="replicate")


class FrameUpload:
    """Copies input frames to the GPU one frame ahead, on a stream of their own.

    On the compute stream, a frame's upload waited for the download of the frame before
    (a GeForce runs one copy at a time), and the GPU stood still meanwhile. Two buffers
    take turns: a copy waits, on the GPU, until the frame before last has been read.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.slots = [None, None]  # (buffer, the event after which it is free)
        self.ahead = None  # (frame, its buffer, the event after its copy)
        self.turn = 0

    def start(self, frame: torch.Tensor):
        if self.stream is None or self.ahead is not None and self.ahead[0] is frame:
            return
        self.turn = 1 - self.turn
        buffer, free = self.slots[self.turn] or (None, None)
        compute = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self.stream):
            if buffer is None or buffer.shape != frame.shape:
                # This stream's own memory: the compute stream's could still be in use by
                # work that it has yet to do.
                buffer, free = torch.empty_like(frame, device=self.device), None
                buffer.record_stream(compute)  # not reused, once freed, before it was read
            if free is not None:
                self.stream.wait_event(free)
            buffer.copy_(frame, non_blocking=True)
            self.ahead = frame, buffer, self.stream.record_event()

    def read(self, frame: torch.Tensor, convert):
        """convert(the frame on the GPU), which must not return a view of it."""
        if self.stream is None:
            return convert(frame)
        self.start(frame)
        (_, buffer, copied), self.ahead = self.ahead, None
        compute = torch.cuda.current_stream(self.device)
        compute.wait_event(copied)
        converted = convert(buffer)
        self.slots[self.turn] = buffer, compute.record_event()
        return converted


class CollaborativeFrameStream:
    """Model-only generator shared by deployment and paced benchmarking.

    It buffers at most K native frames, retains four (configured) Wan keyframes,
    and resets Flash video history at each overlapping endpoint window. Yielding
    suspends before the next Flash decode, so downstream sees individual frames.
    """

    def __init__(
        self,
        *,
        wan_model,
        flash_model,
        wan_pipeline,
        prompt_embeds,
        device,
        compute_dtype,
        window_size=16,
        seed=42,
        reuse_endpoint_kv=True,
        precompute_rope=True,
        lr_size=None,
        reuse_history=False,
    ):
        """``reuse_history``: a window's first frame, which was the previous window's last,
        is not decoded again; the new window continues with its video KV (a slightly
        different output for one Flash frame less per window)."""
        if window_size < 2:
            raise ValueError("Collaborative window_size must be at least 2.")
        if flash_model.condition_mode != "endpoints":
            raise ValueError("Collaborative streaming requires endpoint conditions.")
        if flash_model.upscale_factor != wan_model.config.upscale_factor:
            raise ValueError("Wan and Flash must have the same upscale factor.")
        if flash_model.training or wan_model.training:
            raise ValueError("Streaming models must be in eval() mode.")
        self.wan = wan_model
        self.flash = flash_model
        self.scale = flash_model.upscale_factor
        # LR pixels per Wan token, the grid the input is padded to: a token is
        # patch_size latents of 16 output pixels.
        patch = wan_model.config.patch_size
        self.stride = 16 * max(int(patch[1]), int(patch[2])) // self.scale
        self.pipeline = wan_pipeline
        self.prompt = prompt_embeds
        self.device = torch.device(device)
        self.dtype = compute_dtype
        self.window_size = int(window_size)
        # (height, width) to resize the frames to before the models; None: as they are.
        self.lr_size = None if lr_size is None else tuple(lr_size)
        self.seed = seed
        self.reuse_endpoint_kv = reuse_endpoint_kv
        self.reuse_history = reuse_history and reuse_endpoint_kv
        self.precompute_rope = precompute_rope
        self.last_keyframe_indices: deque[int] = deque(maxlen=10000)
        self.keyframe_count = 0
        self.capture_state = False

    @torch.no_grad()
    def prepare(self, height, width):
        stride = self.stride
        geometry = (
            height + (-height) % stride,
            width + (-width) % stride,
            self.window_size,
            self.dtype,
            self.device,
        )
        if self.precompute_rope and getattr(self, "_prepared_geometry", None) != geometry:
            self.flash.prepare_streaming(geometry[0], geometry[1], self.window_size)
            self._prepared_geometry = geometry

    @torch.no_grad()
    def frames(self, source: Iterable[InputFrame]) -> Iterator[OutputFrame]:
        iterator = iter(source)
        first = next(iterator, None)
        if first is None:
            raise ValueError("Cannot infer an empty stream.")
        if first.index != 0:
            raise ValueError("A new stream must start at frame 0.")
        shape = tuple(first.rgb.shape)
        h, w = self.lr_size or shape[-2:]
        stride = self.stride
        ph, pw = h + (-h) % stride, w + (-w) % stride
        self.prepare(h, w)
        wan_state = self.pipeline.create_streaming_state(self.wan)
        generator = (
            None
            if self.seed is None
            else [torch.Generator(device=self.device).manual_seed(self.seed)]
        )
        self.last_keyframe_indices.clear()
        self.keyframe_count = 0
        upload = FrameUpload(self.device)

        pending_timings = []

        def keyframe(packet):
            span = DeviceSpan(self.device)
            native = prepare_lr(
                packet.rgb, device=self.device, dtype=self.dtype, stride=stride, size=(h, w)
            )
            if self.scale == 4:
                lq_frame, latent_stride = (
                    F.interpolate(native, scale_factor=4, mode="bilinear", align_corners=False), 16
                )
            else:  # the 2x model reads the native frame
                lq_frame, latent_stride = native, 16 // self.scale
            pending_timings.append(("wan_input", span.finish()))
            span = DeviceSpan(self.device)
            latent = self.pipeline.sample_streaming_latent_step(
                model=self.wan,
                lq_frame=lq_frame.unsqueeze(2),
                spatial_scale_factor=latent_stride,
                prompt_embeds=self.prompt,
                streaming_state=wan_state,
                generator=generator,
                device=self.device,
                compute_dtype=self.dtype,
            )[:, :, 0].to(self.dtype)
            pending_timings.append(("wan", span.finish()))
            self.last_keyframe_indices.append(packet.index)
            self.keyframe_count += 1
            if self.capture_state:
                self.last_wan_latent = latent
            span = DeviceSpan(self.device)
            prepared = self.flash.prepare_condition(latent) if self.reuse_endpoint_kv else None
            pending_timings.append(("flash_condition", span.finish()))
            return latent, prepared

        # First condition can be computed while the producer collects lookahead.
        start_latent, start_prepared = keyframe(first)
        start = first
        first_window = True
        state = None
        while True:
            window = [start, *islice(iterator, self.window_size - 1)]
            for offset, packet in enumerate(window):
                if packet.index != start.index + offset or tuple(packet.rgb.shape) != shape:
                    raise ValueError(
                        "Streaming frames must be consecutive with constant dimensions."
                    )
            if len(window) == 1 and not first_window:
                return
            end = window[-1]
            if end.index == start.index:
                end_latent, end_prepared = start_latent, start_prepared
            else:
                end_latent, end_prepared = keyframe(end)
            count = max(2, len(window))
            span = DeviceSpan(self.device)
            state = (
                self.flash.begin_stream(
                    start_prepared,
                    end_prepared,
                    total_frames=count,
                    input_height=ph,
                    input_width=pw,
                    history=None if first_window or not self.reuse_history else state,
                )
                if self.reuse_endpoint_kv
                else None
            )
            pending_timings.append(("flash_condition", span.finish()))
            length, waiting = len(window), deque(window)
            del window  # the frames can go one by one
            for offset in range(length):
                packet = waiting.popleft()
                # The overlap has already been emitted: only its history matters.
                overlap = offset == 0 and not first_window
                if overlap and self.reuse_history:
                    continue
                span = DeviceSpan(self.device)
                native = upload.read(packet.rgb, lambda rgb: prepare_lr(
                    rgb, device=self.device, dtype=self.dtype, stride=stride, size=(h, w)
                ))
                if waiting:
                    upload.start(waiting[0].rgb)
                kwargs = {}
                if offset == 0 and not self.reuse_endpoint_kv:
                    kwargs = {
                        "condition_latent": start_latent,
                        "end_condition_latent": end_latent,
                        "total_frames": count,
                    }
                pending_timings.append(("flash_input", span.finish()))
                span = DeviceSpan(self.device)
                prediction, state = self.flash.decode_step(
                    native, state, history_only=overlap, size=(h * self.scale, w * self.scale),
                    **kwargs,
                )
                pending_timings.append(("flash", span.finish()))
                if self.capture_state:
                    self.last_flash_state = state
                if not overlap:
                    timings = tuple(pending_timings)
                    pending_timings.clear()
                    yield OutputFrame(
                        packet.index,
                        prediction,
                        packet.source_time,
                        packet.arrival_time,
                        start.index,
                        end.index,
                        timings,
                    )
            first_window = False
            start, start_latent, start_prepared = end, end_latent, end_prepared
            if length < self.window_size:
                return

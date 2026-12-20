"""Incremental RGB input and atomic video output, with rational frame rates."""

from __future__ import annotations

import tempfile
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from .color import RGBDecoder, YUVEncoderInput
from .encoding import CONTAINER_FORMATS, VideoEncoder

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _video_stream(container):
    if not container.streams.video:
        raise ValueError("Input has no video stream.")
    return container.streams.video[0]


def input_fps(path, override=None):
    if override is not None:
        fps = Fraction(str(override))
    else:
        path = Path(path)
        if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES:
            raise ValueError("Image inputs require --fps, for example --fps 24.")
        with av.open(str(path)) as container:
            fps = _video_stream(container).average_rate
            if fps is None:
                raise ValueError("Video frame rate is unavailable; specify --fps.")
    if fps <= 0:
        raise ValueError("FPS must be positive.")
    return fps


def _is_image_input(path):
    return path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES


def _image_paths(path):
    if not path.is_dir():
        return [path]
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


class FrameCount:
    """Number of frames in an input, for progress reports.

    Exact at once for frame directories and for containers that store it (mp4,
    mov). Other videos (mkv, ...) are counted on a background thread by reading
    their packets without decoding them; until that finishes the count is
    estimated from duration x frame rate. Failures leave the count unknown.
    """

    def __init__(self, path):
        path = Path(path)
        self.exact = self.estimate = None
        try:
            if _is_image_input(path):
                self.exact = len(_image_paths(path))
                return
            with av.open(str(path)) as container:
                stream = _video_stream(container)
                if stream.frames > 0:
                    self.exact = int(stream.frames)
                    return
                rate = stream.average_rate or stream.guessed_rate
                if stream.duration is not None and stream.time_base is not None:
                    seconds = float(stream.duration * stream.time_base)
                elif container.duration is not None:
                    seconds = container.duration / av.time_base
                else:
                    seconds = None
                if rate and seconds:
                    self.estimate = max(1, round(seconds * float(rate)))
        except Exception:
            return
        threading.Thread(
            target=self._count_packets, args=(path,), name="frame-count", daemon=True
        ).start()

    def _count_packets(self, path):
        try:
            with av.open(str(path)) as container:
                stream = _video_stream(container)
                count = sum(1 for packet in container.demux(stream) if packet.size)
        except Exception:
            return
        if count:
            self.exact = count

    def total(self, *, start_frame=0, max_frames=None):
        """(frames to expect from iter_frames with these arguments, exact?)."""
        exact = self.exact is not None
        count = self.exact if exact else self.estimate
        if count is not None:
            count = max(0, count - start_frame)
        if max_frames is not None and (count is None or count > max_frames):
            return max_frames, exact and count is not None
        return count, exact


def iter_frames(path, *, max_frames=None, start_frame=0):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if start_frame < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError("Require start_frame >= 0 and max_frames >= 1.")

    def images():
        for image_path in _image_paths(path):
            with Image.open(image_path) as image:
                yield np.asarray(image.convert("RGB")).copy()

    def video():
        with av.open(str(path)) as container:
            stream = _video_stream(container)
            stream.codec_context.thread_count = 1
            to_rgb = RGBDecoder()
            for frame in container.decode(stream):
                yield to_rgb(frame)

    source = images() if _is_image_input(path) else video()
    count = 0
    try:
        for index, rgb in enumerate(source):
            if index < start_frame:
                continue
            yield torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous()
            count += 1
            if count == max_frames:
                break
    finally:
        source.close()
    if count == 0:
        raise ValueError("No frames were decoded from the requested input range.")


class VideoWriter:
    """Writes RGB frames to a temporary file next to ``path`` and moves it into
    place only when the video is complete. The container follows the suffix
    (.mp4, .mov, .mkv); frames are uint8 RGB, or uint16 RGB with white at
    color.RGB48_WHITE for 10-bit output, written as BT.709 limited range."""

    def __init__(self, path, fps, encoder=None):
        self.path, self.fps = Path(path), fps
        self.encoder = encoder or VideoEncoder()
        self.container = self.stream = None
        self.to_yuv = YUVEncoderInput(self.encoder.encoder_pixel_format)
        self.frames = 0

    def __enter__(self):
        suffix = self.path.suffix.lower()
        if suffix not in CONTAINER_FORMATS:
            raise ValueError(f"Output must end with {' / '.join(CONTAINER_FORMATS)}.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".refvsr-", suffix=suffix, dir=self.path.parent, delete=False
        )
        self.temporary = Path(handle.name)
        handle.close()
        self.container = av.open(
            str(self.temporary), mode="w", format=CONTAINER_FORMATS[suffix]
        )
        return self

    def write(self, frame):
        rgb = frame.numpy() if isinstance(frame, torch.Tensor) else frame
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype not in (np.uint8, np.uint16):
            raise ValueError("Expected uint8 or uint16 RGB [H,W,3].")
        h, w = rgb.shape[:2]
        if self.stream is None:
            self.stream = self.container.add_stream(self.encoder.codec, rate=self.fps)
            self.encoder.configure(self.stream.codec_context, w, h)
            if self.encoder.hevc and self.path.suffix.lower() in (".mp4", ".mov"):
                self.stream.codec_context.codec_tag = "hvc1"  # for Apple players
        if (h, w) != (self.stream.height, self.stream.width):
            raise ValueError("Output dimensions changed.")
        yuv = self.to_yuv(rgb)
        # The filter graph's frames carry its 1/1000 time base: number them in
        # the encoder's, 1/fps (add_stream's rate), instead.
        yuv.time_base = 1 / Fraction(self.fps)
        yuv.pts = self.frames
        for packet in self.stream.encode(yuv):
            self.container.mux(packet)
        self.frames += 1

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                if self.stream is None:
                    raise ValueError("Cannot publish an empty video.")
                for packet in self.stream.encode():
                    self.container.mux(packet)
                self.container.close()
                self.container = None
                self.temporary.replace(self.path)
        finally:
            if self.container is not None:
                self.container.close()
            self.temporary.unlink(missing_ok=True)

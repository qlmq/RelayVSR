# Modified in this fork (2026-12-20): frame counting for progress reports,
# input_size(), color-managed decoding and encoding (color.py), the output codec
# choice (encoding.py), .mp4 / .mov / .mkv output, encoding on a background thread,
# decoding ahead on a background thread into pinned memory, and asynchronous
# GPU -> CPU copies of output frames. 2026-12-21: input_pixel_aspect(), and the
# encoder is flushed on the background thread, so a cancel can interrupt it.
"""Incremental RGB input and atomic video output, with rational frame rates."""

from __future__ import annotations

import ctypes
import queue
import tempfile
import threading
import time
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


def input_size(path):
    """(height, width) of the input's frames."""
    path = Path(path)
    if _is_image_input(path):
        images = _image_paths(path)
        if not images:
            raise ValueError(f"No images in {path}.")
        with Image.open(images[0]) as image:
            return image.height, image.width
    with av.open(str(path)) as container:
        context = _video_stream(container).codec_context
        return context.height, context.width


def input_pixel_aspect(path):
    """A pixel's width / height (the sample aspect ratio); 1 if not given."""
    path = Path(path)
    if _is_image_input(path):
        return Fraction(1)
    with av.open(str(path)) as container:
        return Fraction(_video_stream(container).sample_aspect_ratio or 1)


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


def iter_frames(path, *, max_frames=None, start_frame=0, pin_memory=False, prefetch=0):
    """uint8 RGB [3,H,W] tensors. With ``pin_memory`` they are in page-locked
    memory, so a non_blocking copy to the GPU does not stall the host; with
    ``prefetch`` a background thread decodes up to that many frames ahead."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if start_frame < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError("Require start_frame >= 0 and max_frames >= 1.")
    frames = _decode_frames(path, max_frames, start_frame, pin_memory)
    return _prefetch(frames, prefetch) if prefetch > 0 else frames


def _decode_frames(path, max_frames, start_frame, pin_memory):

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
            chw = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
            if pin_memory:
                frame = torch.empty(chw.shape, dtype=chw.dtype, pin_memory=True)
                yield frame.copy_(chw)
            else:
                yield chw.contiguous()
            count += 1
            if count == max_frames:
                break
    finally:
        source.close()
    if count == 0:
        raise ValueError("No frames were decoded from the requested input range.")


def _prefetch(iterator, depth):
    """Run ``iterator`` on a background thread, up to ``depth`` items ahead.
    Its errors are raised here; closing this generator stops the thread.
    Waits have a short timeout so that Ctrl+C interrupts them on Windows."""
    items = queue.Queue(maxsize=depth)
    stop = threading.Event()
    end = object()
    failure = []

    def run():
        try:
            for item in iterator:
                while not stop.is_set():
                    try:
                        items.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
        except BaseException as error:  # raised by the consumer
            failure.append(error)
        finally:
            iterator.close()
        while not stop.is_set():
            try:
                items.put(end, timeout=0.1)
                return
            except queue.Full:
                continue

    thread = threading.Thread(target=run, name="video-reader", daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = items.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is end:
                if failure:
                    raise failure[0]
                return
            yield item
    finally:
        stop.set()
        while thread.is_alive():
            thread.join(timeout=0.1)


class VideoWriter:
    """Writes RGB frames to a temporary file next to ``path`` and moves it into
    place only when the video is complete. The container follows the suffix
    (.mp4, .mov, .mkv); frames are uint8 RGB, or uint16 RGB with white at
    color.RGB48_WHITE for 10-bit output, written as BT.709 limited range.

    Color conversion, encoding and muxing run on a background thread, so the
    encoder works while the model computes the next frames (a CPU encoder at
    4K took as long per frame as the model). ``write`` hands frames over
    through a short queue and raises the thread's error, if it had one. Every
    wait has a short timeout, so Ctrl+C (and "cancel") interrupts it on
    Windows too.

    A CUDA frame is copied into a reused page-locked buffer on a separate
    stream, without waiting for the GPU: the thread waits for the copy, so the
    caller can queue the next frame's work while this one finishes.

    The thread also flushes the encoder at the end, so a cancel works there.
    The CPU encoders cannot always be stopped quickly: freeing SVT-AV1 waits
    for all the frames it holds (80 s for 40 frames at 4K). After an error or
    a cancel the encoder is therefore left running if it does not return
    within a second, and never freed; it ends with the process.
    """

    QUEUE_FRAMES = 4

    def __init__(self, path, fps, encoder=None):
        self.path, self.fps = Path(path), fps
        self.encoder = encoder or VideoEncoder()
        self.container = self.stream = None
        self.to_yuv = YUVEncoderInput(self.encoder.encoder_pixel_format)
        self.frames = 0  # frames handed to write()
        self.encoded = 0  # frames the thread has encoded
        self.error = None
        self.queue = queue.Queue(maxsize=self.QUEUE_FRAMES)
        self.stop = threading.Event()
        self.muxing = threading.Lock()  # guards the container against a late packet
        self.thread = None
        self.copy_stream = None
        self.buffers = None  # free page-locked buffers for CUDA frames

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
        self.thread = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self.thread.start()
        return self

    def write(self, frame):
        """Queue uint8 or uint16 RGB [H,W,3]: a NumPy array, or a CPU or CUDA tensor."""
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype not in (
            np.uint8, np.uint16, torch.uint8, torch.uint16
        ):
            raise ValueError("Expected uint8 or uint16 RGB [H,W,3].")
        if isinstance(frame, torch.Tensor) and frame.is_cuda:
            item = self._copy_from_gpu(frame)
        else:
            item = frame.numpy() if isinstance(frame, torch.Tensor) else frame
        while True:
            self._raise_error()
            try:
                self.queue.put(item, timeout=0.1)
                break
            except queue.Full:
                continue
        self.frames += 1

    def _copy_from_gpu(self, frame):
        """Start copying ``frame`` to a free page-locked buffer; return
        (buffer, copy-done event) without waiting for the copy."""
        if self.buffers is None:
            self.copy_stream = torch.cuda.Stream(frame.device)
            # The queue's frames, the one being encoded, and the one being copied.
            self.buffers = queue.Queue()
            for _ in range(self.QUEUE_FRAMES + 2):
                self.buffers.put(torch.empty(frame.shape, dtype=frame.dtype, pin_memory=True))
        while True:
            self._raise_error()
            try:
                buffer = self.buffers.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        if buffer.shape != frame.shape or buffer.dtype != frame.dtype:
            raise ValueError("Output dimensions changed.")
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(frame.device))
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ready)
            buffer.copy_(frame, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record(self.copy_stream)
        # Keep the GPU memory from being reused before the copy has read it.
        frame.record_stream(self.copy_stream)
        return buffer, copied

    def _raise_error(self):
        if self.error is not None:
            raise RuntimeError(f"Encoding failed: {self.error}") from self.error

    def _run(self):
        try:
            while not self.stop.is_set():
                try:
                    rgb = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if rgb is None:
                    self._flush()
                    return
                if isinstance(rgb, tuple):  # a CUDA frame being copied
                    buffer, copied = rgb
                    copied.synchronize()
                    self._encode(buffer.numpy())
                    self.buffers.put(buffer)
                else:
                    self._encode(rgb)
        except BaseException as error:  # reported by write() / __exit__
            self.error = error

    def _encode(self, rgb):
        h, w = rgb.shape[:2]
        if self.stream is None:
            self.stream = self.container.add_stream(self.encoder.codec, rate=self.fps)
            self.encoder.configure(self.stream.codec_context, w, h)
            # Never freed unless _flush() finishes; see the class.
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(self.stream.codec_context))
            if self.encoder.hevc and self.path.suffix.lower() in (".mp4", ".mov"):
                self.stream.codec_context.codec_tag = "hvc1"  # for Apple players
        if (h, w) != (self.stream.height, self.stream.width):
            raise ValueError("Output dimensions changed.")
        yuv = self.to_yuv(rgb)
        # The filter graph's frames carry its 1/1000 time base: number them in
        # the encoder's, 1/fps (add_stream's rate), instead.
        yuv.time_base = 1 / Fraction(self.fps)
        yuv.pts = self.encoded
        for packet in self.stream.encode(yuv):
            self._mux(packet)
        self.encoded += 1

    def _mux(self, packet):
        with self.muxing:
            if not self.stop.is_set():
                self.container.mux(packet)

    def _flush(self):
        if self.stream is None:
            return
        for packet in self.stream.encode_lazy():
            self._mux(packet)
            if self.stop.is_set():
                return
        ctypes.pythonapi.Py_DecRef(ctypes.py_object(self.stream.codec_context))

    def _join(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while self.thread is not None and self.thread.is_alive():
            if end is not None and time.monotonic() > end:
                return
            self.thread.join(timeout=0.1)

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                while True:  # the end marker, after the queued frames
                    self._raise_error()
                    try:
                        self.queue.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if not self.thread.is_alive():
                            break
                self._join()
                self._raise_error()
                if self.stream is None:
                    raise ValueError("Cannot publish an empty video.")
                self.container.close()
                self.container = None
                self.temporary.replace(self.path)
        finally:
            # On an error or a cancel: stop the thread after its current frame,
            # or leave it waiting for the encoder (SVT-AV1: up to 28 s at 4K).
            self.stop.set()
            self._join(timeout=1)
            with self.muxing:
                if self.container is not None:
                    self.container.close()
            self.temporary.unlink(missing_ok=True)

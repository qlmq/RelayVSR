# Modified in this fork (2026-12-20): frame counting for progress reports,
# input_size(), color-managed decoding and encoding (color.py), the output codec
# choice (encoding.py), .mp4 / .mov / .mkv output, encoding on a background thread,
# decoding ahead on a background thread into pinned memory, and asynchronous
# GPU -> CPU copies of output frames. 2026-12-21: input_pixel_aspect(), and the
# encoder is flushed on the background thread, so a cancel can interrupt it.
# 2026-12-22: the output (VideoWriter) moved to writer.py, the same as ReCaVSR's.
# 2026-12-31: videos are decoded with several threads.
"""Incremental RGB input, with rational frame rates."""

from __future__ import annotations

import queue
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from .color import RGBDecoder

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
DECODER_THREADS = 4  # with one, reading took longer than the models at 1080p output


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
            stream.codec_context.thread_count = DECODER_THREADS
            stream.codec_context.thread_type = "AUTO"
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

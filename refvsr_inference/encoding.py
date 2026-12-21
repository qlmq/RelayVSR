# Added in this fork (2026-12-20; check_size(), SVT-AV1 2026-12-21). Licensed under the Apache
# License, Version 2.0, like the rest of RelayVSR (see LICENSE).
"""Output video encoders: the codec table, per-codec defaults and validation.

The option names and the non-x264 defaults follow FlashVSR+ (``--video-codec``,
``--video-preset``, ``--video-quality``, ``--video-pix-fmt``); libx264 keeps
RelayVSR's original settings (fast, CRF 18, 8-bit 4:2:0).
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from .color import tag_bt709

X26X_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
NVENC_PRESETS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")

# Constant-quality NVENC: VBR with CQ and no bitrate target, a full-resolution
# second pass, spatial and temporal AQ, 20 frames of lookahead, and four
# B-frames, half of them references. Lookahead costs VRAM (FlashVSR+ measured
# about 2.2 GiB for AV1 at 4K with 20 frames).
NVENC_OPTIONS = {
    "rc": "vbr", "b": "0", "multipass": "fullres", "spatial-aq": "1", "temporal-aq": "1",
    "aq-strength": "8", "rc-lookahead": "20", "b_ref_mode": "middle", "bf": "4",
}
# Without a ceiling, hevc_nvenc with multipass and uhq caps a 4K encode near
# 21 Mbps and ignores CQ (measured in FlashVSR+); 80 Mbps leaves CQ 16 free.
HEVC_NVENC_RATE_LIMIT = {"maxrate": "80M", "bufsize": "160M"}
# FFV1 version 3: range coder with the large context model, every frame a
# keyframe, 24 slices encoded in parallel, each with a CRC.
FFV1_OPTIONS = {"level": "3", "coder": "1", "context": "1", "g": "1", "slices": "24", "slicecrc": "1"}

# SVT-AV1: 0 (slowest) to 13. The tuning is FlashVSR+'s: the VQ tune, more bits
# for low-contrast blocks, and parallelism level 5 (same output; level 6, its
# choice on 32 threads, reserves 20 GiB of memory at 4K, 5 reserves 12).
SVTAV1_PRESETS = tuple(str(level) for level in range(14))
SVTAV1_PARAMS = "tune=0:enable-variance-boost=1:lp=5"

CONTAINER_FORMATS = {".mp4": "mp4", ".mov": "mov", ".mkv": "matroska"}
_AV1_CONTAINERS = (".mp4", ".mkv")  # FFmpeg does not write AV1 to .mov

# Accepted --video-pix-fmt names -> the encoder's own pixel format.
_X26X_FORMATS = {
    "yuv420p": "yuv420p", "yuv420p10le": "yuv420p10le",
    "yuv422p10le": "yuv422p10le", "yuv444p10le": "yuv444p10le",
}
_NVENC_10BIT_FORMATS = {"yuv420p": "yuv420p", "yuv420p10le": "p010le"}


@dataclass(frozen=True)
class CodecSpec:
    """What one --video-codec accepts and defaults to."""

    family: str  # x264 | x265 | svtav1 | nvenc | ffv1
    pixel_formats: dict[str, str]
    pixel_format: str
    presets: tuple[str, ...] = ()
    preset: str | None = None  # None: no presets (FFV1)
    quality: float | None = None  # CRF or CQ; None: lossless (FFV1)
    max_quality: int = 51
    tune: str | None = None
    options: dict[str, str] = field(default_factory=dict)
    threads: int = 0  # 0: automatic
    containers: tuple[str, ...] = tuple(CONTAINER_FORMATS)


CODECS = {
    "libx264": CodecSpec(
        "x264", {**_X26X_FORMATS, "yuv444p": "yuv444p"}, "yuv420p",
        X26X_PRESETS, "fast", 18.0,
    ),
    "libx265": CodecSpec(
        "x265", _X26X_FORMATS, "yuv420p10le", X26X_PRESETS, "slow", 16.0,
        options={"x265-params": "log-level=warning"},
    ),
    "hevc_nvenc": CodecSpec(
        "nvenc", _NVENC_10BIT_FORMATS, "yuv420p10le", NVENC_PRESETS, "p7", 16.0,
        tune="uhq", options={**NVENC_OPTIONS, **HEVC_NVENC_RATE_LIMIT},
    ),
    # 10-bit H.264 NVENC needs an RTX 50 series GPU, so it is not offered.
    "h264_nvenc": CodecSpec(
        "nvenc", {"yuv420p": "yuv420p", "yuv444p": "yuv444p"}, "yuv420p", NVENC_PRESETS,
        "p7", 16.0, tune="hq", options=NVENC_OPTIONS,
    ),
    # AV1 NVENC (RTX 40 series and newer): CQ 0-63, 4:2:0 only.
    "av1_nvenc": CodecSpec(
        "nvenc", _NVENC_10BIT_FORMATS, "yuv420p10le", NVENC_PRESETS, "p7", 20.0,
        max_quality=63, tune="uhq", options=NVENC_OPTIONS, containers=_AV1_CONTAINERS,
    ),
    # AV1 on the CPU: integer CRF 0-63, 4:2:0 only.
    "libsvtav1": CodecSpec(
        "svtav1", {"yuv420p": "yuv420p", "yuv420p10le": "yuv420p10le"}, "yuv420p10le",
        SVTAV1_PRESETS, "2", 16.0, max_quality=63, options={"svtav1-params": SVTAV1_PARAMS},
        containers=_AV1_CONTAINERS,
    ),
    # Lossless, intra-only; Matroska only.
    "ffv1": CodecSpec(
        "ffv1", {**_X26X_FORMATS, "yuv444p": "yuv444p"}, "yuv420p10le",
        options=FFV1_OPTIONS, containers=(".mkv",),
    ),
}
VIDEO_CODECS = tuple(CODECS)
DEFAULT_VIDEO_CODEC = "libx264"
PIXEL_FORMATS = tuple(dict.fromkeys(name for spec in CODECS.values() for name in spec.pixel_formats))
PRESETS = X26X_PRESETS + NVENC_PRESETS + SVTAV1_PRESETS


def _quiet_svtav1():
    """Keep only SVT-AV1's warnings and errors.

    It writes about 20 "Svt[info]" lines to stderr whenever it opens, piece by
    piece, which could land inside a progress line where stdout and stderr share
    a pipe. A value the user set wins.
    """
    level = os.environ.setdefault("SVT_LOG", "2")
    if os.name == "nt":
        # PyAV's build reads msvcrt's copy of the environment, not Python's.
        ctypes.CDLL("msvcrt")._putenv(f"SVT_LOG={level}".encode())


def _per_codec(key):
    values = ((codec, getattr(spec, key)) for codec, spec in CODECS.items())
    return ", ".join(
        f"{codec} {value:g}" if isinstance(value, float) else f"{codec} {value}"
        for codec, value in values
        if value is not None
    )


def add_video_encoder_args(parser):
    group = parser.add_argument_group("output video encoding")
    group.add_argument(
        "--video-codec", choices=VIDEO_CODECS, default=DEFAULT_VIDEO_CODEC,
        help="CPU libx264 / libx265 / libsvtav1 (AV1), GPU hevc_nvenc / h264_nvenc / av1_nvenc (RTX 40 series "
        f"and newer), or lossless ffv1 (.mkv output only) (default: {DEFAULT_VIDEO_CODEC})",
    )
    group.add_argument(
        "--video-preset", choices=PRESETS,
        help="ultrafast-placebo for x264 / x265, p1-p7 for NVENC, 0 (slowest)-13 for "
        "libsvtav1; not for ffv1 "
        f"(default: {_per_codec('preset')})",
    )
    group.add_argument(
        "--video-quality", type=float,
        help="CRF for x264 / x265 (0-51) and libsvtav1 (integer 0-63), CQ for NVENC (0-51, "
        f"av1_nvenc 0-63); lower is higher quality; not for ffv1 (default: {_per_codec('quality')})",
    )
    group.add_argument(
        "--video-pix-fmt", choices=PIXEL_FORMATS,
        help="output pixel format; 10-bit keeps the model's output at 16 bits per channel "
        f"until the encoder and reduces banding (default: {_per_codec('pixel_format')})",
    )


@dataclass(frozen=True)
class VideoEncoder:
    codec: str = DEFAULT_VIDEO_CODEC
    preset: str | None = None
    quality: float | None = None
    pixel_format: str | None = None

    @classmethod
    def from_args(cls, args):
        return cls(args.video_codec, args.video_preset, args.video_quality, args.video_pix_fmt)

    @property
    def spec(self):
        return CODECS[self.codec]

    @property
    def resolved_preset(self):
        return self.preset or self.spec.preset

    @property
    def resolved_quality(self):
        return self.spec.quality if self.quality is None else self.quality

    @property
    def resolved_pixel_format(self):
        return self.pixel_format or self.spec.pixel_format

    @property
    def encoder_pixel_format(self):
        return self.spec.pixel_formats[self.resolved_pixel_format]

    @property
    def high_bit_depth(self):
        """True when frames should reach the encoder as 16-bit RGB."""
        return "10" in self.resolved_pixel_format

    @property
    def hevc(self):
        return self.codec in ("libx265", "hevc_nvenc")

    def validate(self, output):
        spec = self.spec
        if self.codec not in av.codecs_available:
            raise ValueError(f"This PyAV build has no {self.codec} encoder.")
        suffix = Path(output).suffix.lower()
        if suffix not in spec.containers:
            raise ValueError(
                f"{self.codec} output must end with {' / '.join(spec.containers)}, not {suffix or 'nothing'}."
            )
        if self.preset is not None and self.preset not in spec.presets:
            raise ValueError(f"--video-preset {self.preset} is not for {self.codec}.")
        if self.quality is not None:
            if spec.quality is None:
                raise ValueError(f"--video-quality is not for {self.codec} (lossless).")
            if not 0 <= self.quality <= spec.max_quality:
                raise ValueError(f"--video-quality for {self.codec} must be 0-{spec.max_quality}.")
            if spec.family == "svtav1" and self.quality != int(self.quality):
                raise ValueError(f"--video-quality for {self.codec} must be an integer.")
        if self.pixel_format is not None and self.pixel_format not in spec.pixel_formats:
            raise ValueError(
                f"--video-pix-fmt {self.pixel_format} is not for {self.codec}; "
                f"choose {' / '.join(spec.pixel_formats)}."
            )

    def check_size(self, height, width):
        """Raise for an output size the encoder cannot open (found out only
        after the first window otherwise)."""
        limit = {"h264_nvenc": 4096, "hevc_nvenc": 8192, "av1_nvenc": 8192}.get(self.codec)
        if limit is not None and max(height, width) > limit:
            raise ValueError(
                f"{self.codec} encodes at most {limit} pixels per side; the output is {width}x{height}."
            )

    def memory_bytes(self, height, width):
        """CPU memory SVT-AV1 reserves when it opens (it holds up to about 140
        frames), 0 for the others; measured at 540p to 4K with lp=5."""
        if self.spec.family != "svtav1":
            return 0
        preset = int(self.resolved_preset)
        per_megapixel = 1.38 if preset <= 2 else 1.24 if preset <= 5 else 1.05 if preset <= 7 else 0.75
        return int((0.35 + per_megapixel * height * width / 1e6) * 1024**3)

    def options(self):
        spec = self.spec
        options = dict(spec.options)
        if spec.preset is not None:
            options["preset"] = self.resolved_preset
        if spec.tune is not None:
            options["tune"] = spec.tune
        if spec.family in ("x264", "x265", "svtav1"):
            options["crf"] = f"{self.resolved_quality:g}"
        elif spec.family == "nvenc":
            options["cq"] = f"{self.resolved_quality:g}"
        return options

    def configure(self, context, width, height):
        """Set up a video CodecContext (a stream's) for frames of this size."""
        if self.spec.family == "svtav1":
            _quiet_svtav1()
        context.width, context.height = width, height
        context.pix_fmt = self.encoder_pixel_format
        context.options = self.options()
        context.thread_count = self.spec.threads
        tag_bt709(context)

    def preflight(self, fps):
        """Encode one small frame, so an unusable encoder (no NVENC GPU, bad
        option) fails before the models load."""
        context = av.CodecContext.create(self.codec, "w")
        context.time_base = 1 / Fraction(fps)
        context.framerate = Fraction(fps)
        self.configure(context, 256, 256)
        if self.spec.family == "x265":  # x265 warns about the small size
            context.options = {**context.options, "x265-params": "log-level=error"}
        dtype, source = (np.uint16, "rgb48le") if self.high_bit_depth else (np.uint8, "rgb24")
        frame = av.VideoFrame.from_ndarray(np.zeros((256, 256, 3), dtype), format=source)
        frame = frame.reformat(format=self.encoder_pixel_format)
        frame.pts = 0
        try:
            context.encode(frame)
            context.encode(None)
        except Exception as error:
            raise RuntimeError(f"Test encode with {self.describe()} failed: {error}") from error

    def describe(self):
        parts = [self.codec]
        if self.spec.preset is not None:
            parts.append(self.resolved_preset)
        if self.spec.tune is not None:
            parts.append(self.spec.tune)
        if self.spec.quality is not None:
            name = "cq" if self.spec.family == "nvenc" else "crf"
            parts.append(f"{name} {self.resolved_quality:g}")
        else:
            parts.append("lossless")
        parts.append(self.resolved_pixel_format)
        return ", ".join(parts)  # ASCII: stdout may be a cp932 pipe on Windows

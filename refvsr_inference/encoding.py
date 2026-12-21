# Added in this fork (2026-12-20; more codecs and options 2026-12-21).
# Licensed under the Apache License, Version 2.0, like the rest of RelayVSR (see LICENSE).
"""Output video encoders: the codec table, per-codec defaults and validation.

The options, the built-in tuning and the non-x264 defaults follow FlashVSR+;
libx264 keeps RelayVSR's original preset, CRF and format (fast, 18, 8-bit 4:2:0).
"""

from __future__ import annotations

import ctypes
import os
import shlex
import warnings
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import av.logging
import numpy as np

from .color import tag_bt709

X26X_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
NVENC_PRESETS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
X265_TUNES = ("none", "grain", "psnr", "ssim", "fastdecode", "zerolatency", "animation")
X264_TUNES = (
    "none", "film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode", "zerolatency",
)
NVENC_TUNES = ("none", "hq", "uhq", "ll", "ull", "lossless")
H264_NVENC_TUNES = ("none", "hq", "ll", "ull", "lossless")
# SVT-AV1's numbers for its tunes; 3 (IQ) is only for all-intra and low delay.
SVTAV1_TUNES = {"vq": "0", "psnr": "1", "ssim": "2", "ms-ssim": "4", "vmaf": "5"}

# On top of the preset and the tune: AQ biased towards dark scenes, psychovisual
# settings that keep grain and texture, no SAO and weaker deblocking (both blur the
# detail super-resolution makes), and more B-frames.
X265_PARAMS = (
    "aq-mode=3:aq-strength=0.8:psy-rd=2.0:psy-rdoq=1.0:sao=0:deblock=-1,-1:bframes=8"
)
X264_PARAMS = "aq-mode=3:bframes=8"

# Constant-quality NVENC: VBR with CQ and no bitrate target, a full-resolution
# second pass, spatial and temporal AQ, 20 frames of lookahead, and four
# B-frames, half of them references. Lookahead costs VRAM (FlashVSR+ measured
# about 2.2 GiB for AV1 at 4K with 20 frames).
NVENC_OPTIONS = {
    "rc": "vbr", "b": "0", "multipass": "fullres", "spatial-aq": "1", "temporal-aq": "1",
    "aq-strength": "8", "rc-lookahead": "20", "b_ref_mode": "middle", "bf": "4",
}
# NVENC refuses adaptive quantization with the lossless tune.
NVENC_LOSSY_OPTIONS = ("spatial-aq", "temporal-aq", "aq-strength")
# Without a ceiling, hevc_nvenc with multipass and uhq caps a 4K encode near
# 21 Mbps and ignores CQ (measured in FlashVSR+); 80 Mbps leaves CQ 16 free.
HEVC_NVENC_RATE_LIMIT = {"maxrate": "80M", "bufsize": "160M"}
# FFV1 version 3: range coder with the large context model, every frame a
# keyframe, 24 slices encoded in parallel, each with a CRC.
FFV1_OPTIONS = {"level": "3", "coder": "1", "context": "1", "g": "1", "slices": "24", "slicecrc": "1"}

# SVT-AV1: 0 (slowest) to 13. The tuning is FlashVSR+'s: more bits for
# low-contrast blocks, and parallelism level 5 (same output; level 6, its
# choice on 32 threads, reserves 20 GiB of memory at 4K, 5 reserves 12).
SVTAV1_PRESETS = tuple(str(level) for level in range(14))
SVTAV1_PARAMS = "enable-variance-boost=1:lp=5"
# Memory by parallelism level, relative to 5 (measured at 1080p and 4K).
SVTAV1_MEMORY = {1: 0.27, 2: 0.38, 3: 0.54, 4: 0.77, 5: 1.0, 6: 1.85}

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
    tunes: tuple[str, ...] = ()
    tune: str | None = None  # None: no tunes (FFV1)
    params: str = ""  # built-in x264 / x265 / SVT-AV1 parameters, "key=value:..."
    options: dict[str, str] = field(default_factory=dict)
    containers: tuple[str, ...] = tuple(CONTAINER_FORMATS)


CODECS = {
    "libx264": CodecSpec(
        "x264", {**_X26X_FORMATS, "yuv444p": "yuv444p"}, "yuv420p",
        X26X_PRESETS, "fast", 18.0, tunes=X264_TUNES, tune="none", params=X264_PARAMS,
    ),
    "libx265": CodecSpec(
        "x265", _X26X_FORMATS, "yuv420p10le", X26X_PRESETS, "slow", 16.0,
        tunes=X265_TUNES, tune="none", params=f"log-level=warning:{X265_PARAMS}",
    ),
    "hevc_nvenc": CodecSpec(
        "nvenc", _NVENC_10BIT_FORMATS, "yuv420p10le", NVENC_PRESETS, "p7", 16.0,
        tunes=NVENC_TUNES, tune="uhq", options={**NVENC_OPTIONS, **HEVC_NVENC_RATE_LIMIT},
    ),
    # 10-bit H.264 NVENC needs an RTX 50 series GPU, so it is not offered.
    "h264_nvenc": CodecSpec(
        "nvenc", {"yuv420p": "yuv420p", "yuv444p": "yuv444p"}, "yuv420p", NVENC_PRESETS,
        "p7", 16.0, tunes=H264_NVENC_TUNES, tune="hq", options=NVENC_OPTIONS,
    ),
    # AV1 NVENC (RTX 40 series and newer): CQ 0-63, 4:2:0 only.
    "av1_nvenc": CodecSpec(
        "nvenc", _NVENC_10BIT_FORMATS, "yuv420p10le", NVENC_PRESETS, "p7", 20.0,
        max_quality=63, tunes=NVENC_TUNES, tune="uhq", options=NVENC_OPTIONS,
        containers=_AV1_CONTAINERS,
    ),
    # AV1 on the CPU: integer CRF 0-63, 4:2:0 only.
    "libsvtav1": CodecSpec(
        "svtav1", {"yuv420p": "yuv420p", "yuv420p10le": "yuv420p10le"}, "yuv420p10le",
        SVTAV1_PRESETS, "2", 16.0, max_quality=63,
        tunes=tuple(SVTAV1_TUNES), tune="vq", params=SVTAV1_PARAMS, containers=_AV1_CONTAINERS,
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
TUNES = tuple(dict.fromkeys(name for spec in CODECS.values() for name in spec.tunes))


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


def _parse_params(text, option):
    """{key: value} of "key=value:key=value"."""
    params = {}
    for item in filter(None, (part.strip() for part in text.split(":"))):
        key, equals, value = item.partition("=")
        if not (key and equals and value):
            raise ValueError(f"{option} must look like key=value:key=value, not {item!r}.")
        params.pop(key, None)  # a later value also moves to the end
        params[key] = value
    return params


def _parse_nvenc_options(text):
    """{name: value} of "-bf 3 -rc-lookahead 48" (ffmpeg's "-b:v" is "b" here)."""
    try:
        words = shlex.split(text)
    except ValueError as error:
        raise ValueError(f"--nvenc-options: {error}.") from error
    names, values = words[::2], words[1::2]
    if len(names) != len(values) or any(len(name) < 2 or name[0] != "-" for name in names):
        raise ValueError(f'--nvenc-options must be pairs like "-bf 3 -rc-lookahead 48", not {text!r}.')
    return {name[1:].removesuffix(":v"): value for name, value in zip(names, values)}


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
    group.add_argument(
        "--video-tune", choices=TUNES,
        help="encoder tune, by codec: "
        + "; ".join(f"{codec} {' '.join(spec.tunes)}" for codec, spec in CODECS.items() if spec.tunes)
        + f" (default: {_per_codec('tune')})",
    )
    group.add_argument(
        "--video-threads", type=int,
        help="libx265 thread pool size (1 or more), libx264 / ffv1 threads (0: automatic); not "
        "for NVENC and libsvtav1 (--svtav1-params lp=N) (default: automatic)",
    )
    for name, spec, builtin in (
        ("x265", "libx265", X265_PARAMS), ("x264", "libx264", X264_PARAMS),
        ("svtav1", "libsvtav1", SVTAV1_PARAMS),
    ):
        group.add_argument(
            f"--{name}-params", default="", metavar="KEY=VALUE:...",
            help=f"extra {spec} parameters, added after the built-in {builtin} and overriding "
            "them; ignored with other codecs",
        )
    group.add_argument(
        "--nvenc-options", default="", metavar="OPTIONS",
        help='extra ffmpeg options for the NVENC encoders, as --nvenc-options="-bf 3 '
        '-rc-lookahead 48", overriding the built-in ones; ignored with other codecs',
    )


@dataclass(frozen=True)
class VideoEncoder:
    codec: str = DEFAULT_VIDEO_CODEC
    preset: str | None = None
    quality: float | None = None
    pixel_format: str | None = None
    tune: str | None = None
    threads: int | None = None
    x265_params: str = ""
    x264_params: str = ""
    svtav1_params: str = ""
    nvenc_options: str = ""

    @classmethod
    def from_args(cls, args):
        return cls(
            args.video_codec, args.video_preset, args.video_quality, args.video_pix_fmt,
            args.video_tune, args.video_threads, args.x265_params, args.x264_params,
            args.svtav1_params, args.nvenc_options,
        )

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
    def resolved_tune(self):
        return self.tune or self.spec.tune

    @property
    def lossless(self):
        return self.spec.quality is None or self.resolved_tune == "lossless"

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
        if self.tune is not None and self.tune not in spec.tunes:
            choices = f"; choose {' / '.join(spec.tunes)}" if spec.tunes else ""
            raise ValueError(f"--video-tune {self.tune} is not for {self.codec}{choices}.")
        if self.threads is not None:
            if spec.family in ("nvenc", "svtav1"):
                hint = " (use --svtav1-params lp=N)" if spec.family == "svtav1" else ""
                raise ValueError(f"--video-threads is not for {self.codec}{hint}.")
            minimum = 1 if spec.family == "x265" else 0
            if self.threads < minimum:
                raise ValueError(f"--video-threads for {self.codec} must be {minimum} or more.")
        self.options()  # raises for malformed extra parameters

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
        frames), 0 for the others; measured at 540p to 4K."""
        if self.spec.family != "svtav1":
            return 0
        preset = int(self.resolved_preset)
        per_megapixel = 1.38 if preset <= 2 else 1.24 if preset <= 5 else 1.05 if preset <= 7 else 0.75
        level = self.params()["lp"]
        # 0 is automatic (6 from 32 threads on); SVT-AV1 takes levels above 6 as 6.
        level = min(int(level), 6) if level.isdecimal() else 6
        scale = SVTAV1_MEMORY.get(level, SVTAV1_MEMORY[6])
        return int((0.35 + per_megapixel * height * width / 1e6) * scale * 1024**3)

    def params(self):
        """x264's / x265's / SVT-AV1's own parameters: built in, then the user's."""
        name = self.spec.family
        params = {"tune": SVTAV1_TUNES[self.resolved_tune]} if name == "svtav1" else {}
        if name == "x265" and self.threads is not None:
            params["pools"] = str(self.threads)
        params |= _parse_params(self.spec.params, "")
        if name == "x265" and self.resolved_tune == "zerolatency":
            del params["bframes"]  # x265 refuses B-frames without lookahead
        for key, value in _parse_params(getattr(self, f"{name}_params"), f"--{name}-params").items():
            params.pop(key, None)  # after the built-in ones, which it may refine
            params[key] = value
        return params

    def options(self):
        spec = self.spec
        options = dict(spec.options)
        if spec.preset is not None:
            options["preset"] = self.resolved_preset
        if spec.family != "svtav1" and self.resolved_tune not in (None, "none"):
            options["tune"] = self.resolved_tune
        if spec.params:
            params = ":".join(f"{key}={value}" for key, value in self.params().items())
            options[f"{spec.family}-params"] = params
        if spec.family in ("x264", "x265", "svtav1"):
            options["crf"] = f"{self.resolved_quality:g}"
        elif spec.family == "nvenc":
            options["cq"] = f"{self.resolved_quality:g}"
            if self.lossless:
                for name in NVENC_LOSSY_OPTIONS:
                    del options[name]
            options |= _parse_nvenc_options(self.nvenc_options)
        return options

    def configure(self, context, width, height):
        """Set up a video CodecContext (a stream's) for frames of this size."""
        if self.spec.family == "svtav1":
            _quiet_svtav1()
        context.width, context.height = width, height
        context.pix_fmt = self.encoder_pixel_format
        context.options = self.options()
        context.thread_count = 0 if self.spec.family == "x265" else self.threads or 0
        tag_bt709(context)

    def preflight(self, fps):
        """Encode one small frame, so an unusable encoder (no NVENC GPU, bad
        option) fails before the models load.

        FFmpeg and PyAV only warn about options they do not know or cannot
        parse, and go on without them; that is an error here.
        """
        context = av.CodecContext.create(self.codec, "w")
        context.time_base = 1 / Fraction(fps)
        context.framerate = Fraction(fps)
        self.configure(context, 256, 256)
        if self.spec.family == "x265":  # x265 warns about the small size
            params = {**self.params(), "log-level": "error"}
            params = ":".join(f"{key}={value}" for key, value in params.items())
            context.options = {**context.options, "x265-params": params}
        dtype, source = (np.uint16, "rgb48le") if self.high_bit_depth else (np.uint8, "rgb24")
        frame = av.VideoFrame.from_ndarray(np.zeros((256, 256, 3), dtype), format=source)
        frame = frame.reformat(format=self.encoder_pixel_format)
        frame.pts = 0
        level = av.logging.get_level()
        av.logging.set_level(av.logging.WARNING)
        try:
            with av.logging.Capture() as logs, warnings.catch_warnings():
                warnings.simplefilter("ignore")  # unused options: checked below
                context.encode(frame)
                context.encode(None)
        except Exception as error:
            reasons = [" ".join(text.split()) for _, _, text in logs]
            raise RuntimeError(
                f"Test encode with {self.describe()} failed: {' '.join(reasons) or error}"
            ) from error
        finally:
            av.logging.set_level(level)
        rejected = [
            " ".join(text.split()) for _, _, text in logs
            if text.startswith(("Error parsing option", "Unknown option", "Invalid value"))
        ]
        rejected += [f"Unknown option: {name}." for name in context.options]
        if rejected:
            raise ValueError(f"{self.codec} did not accept its options: {' '.join(rejected)}")

    def describe(self):
        parts = [self.codec]
        if self.spec.preset is not None:
            parts.append(self.resolved_preset)
        if self.resolved_tune not in (None, "none", "lossless"):
            parts.append(self.resolved_tune)
        if not self.lossless:
            name = "cq" if self.spec.family == "nvenc" else "crf"
            parts.append(f"{name} {self.resolved_quality:g}")
        else:
            parts.append("lossless")
        parts.append(self.resolved_pixel_format)
        if self.threads is not None:
            parts.append(f"threads {self.threads}")
        extra = self.nvenc_options if self.spec.family == "nvenc" else (
            getattr(self, f"{self.spec.family}_params", "")
        )
        if extra.strip():
            parts.append(extra.strip())
        return ", ".join(parts)  # ASCII: stdout may be a cp932 pipe on Windows

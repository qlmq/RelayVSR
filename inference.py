# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = []
# ///
# Modified in this fork (2026-12-20): progress lines and --progress-json events,
# "cancel" on stdin, output codec and pixel format options, color-managed input and
# output, encoding on a background thread, and streaming of Wan's weights and KV cache
# from CPU memory (--wan-offload-blocks / --wan-offload-kv) for 4K output on 16 GB GPUs,
# with PyTorch's expandable_segments and Triton's FP fusion set by default, input
# decoded ahead on a thread, and output frames copied off the GPU without waiting.
# 2026-12-21: --flash-attention int8, --wan-linear int8, --flash-linear int8,
# --wan-attention int8 and --flash-attention-range; Flash's frames replayed as a CUDA
# graph with INT8 attention; the 2x model (--model-scale 2); --height,
# which chooses the model and resizes the input for it; SVT-AV1 in the memory check.
"""Run with `python inference.py` after installing the project environment."""

import _thread
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

# Before torch allocates: growable segments instead of fixed blocks cut the
# allocator's fragmentation (at 4K, 0.5 instead of 1.3 GiB reserved but
# unused) with the same output. A value set by the user wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Triton 3.9 fuses multiply-adds in its kernels by default but warns that 3.10
# will not; keep fusing so the output does not change with the Triton version.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import psutil  # noqa: E402
import torch  # noqa: E402

from refvsr_inference.checkpoints import (  # noqa: E402
    check_pair,
    flash_scale,
    load_checkpoints,
    wan_memory_profile,
    wan_scale,
)
from refvsr_inference.color import RGB48_WHITE, probe_colors  # noqa: E402
from refvsr_inference.encoding import VideoEncoder, add_video_encoder_args  # noqa: E402
from refvsr_inference.media import (  # noqa: E402
    FrameCount,
    VideoWriter,
    input_fps,
    input_pixel_aspect,
    input_size,
    iter_frames,
)
from refvsr_inference.models.flash._frame_graph import FrameGraph  # noqa: E402
from refvsr_inference.models.flash.model import FlashVSRConditionNet  # noqa: E402
from refvsr_inference.models.wan.sampling import WanVSRPipeline  # noqa: E402
from refvsr_inference.runtime.offload import (  # noqa: E402
    GIB,
    MARGIN,
    PROCESS_MEMORY,
    ROOMY_MARGIN,
    available_commit,
    nvenc_bytes,
    plan_offload,
    wan_tokens_per_frame,
)
from refvsr_inference.runtime.streaming import CollaborativeFrameStream, InputFrame  # noqa: E402
from refvsr_inference.sizing import SIZE_MULTIPLE, choose_model_scale, size_for_height  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="RelayVSR 4x / 2x video super-resolution")
    project_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--input", type=Path, default=project_root / "assets" / "demo" / "input.mp4",
        help="Video or ordered frame directory (default: assets/demo/input.mp4)",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output video: .mp4, .mov or .mkv (ffv1: .mkv only; AV1: not .mov)",
    )
    parser.add_argument(
        "--height", type=output_height,
        help="Output height, a multiple of 4, such as 1080 or 2160. The width follows the "
        "input's display aspect ratio, rounded to a multiple of 4, and the input is resized to "
        "what the model needs (default: exactly the model's scale times the input)",
    )
    parser.add_argument(
        "--model-scale", choices=["auto", "2", "4"], default="auto",
        help="Which model: 4 (the original) or 2 (LightX2V's). auto (default): with --height "
        "the better one for the enlargement, otherwise 4. Checkpoints given by hand decide it",
    )
    parser.add_argument(
        "--wan-checkpoint", type=Path,
        help="Wan checkpoint (default: weights/wan.safetensors, for the 2x model "
        "weights/wan_x2.safetensors)",
    )
    parser.add_argument(
        "--flash-checkpoint", type=Path,
        help="Flash checkpoint (default: weights/flash.safetensors, S step-60000 EMA; for "
        "the 2x model weights/flash_x2.safetensors)",
    )
    parser.add_argument("--window-size", type=int, default=16, help="Reference interval + 1")
    parser.add_argument("--fps", help="Override FPS; required for frame directories")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--wan-offload-blocks", type=offload_count, default="auto",
        help="How many of Wan's 30 transformer blocks keep their weights in CPU memory and "
        "are copied to the GPU as they run; the output is the same, only slower "
        "(default: auto, the fewest that fit in the free GPU memory)",
    )
    parser.add_argument(
        "--wan-offload-kv", type=offload_count, default="auto",
        help="Of those, how many also keep their KV cache in CPU memory (needed for 4K "
        "output on 16 GB) (default: auto)",
    )
    parser.add_argument(
        "--flash-attention", choices=["bf16", "int8"], default="bf16",
        help="Flash's local attention: bf16 (default, the original output) or int8 "
        "(INT8 Q/K and FP16 P/V on CUDA: about 10%% faster per frame, the output changes "
        "slightly, and the GPU keeps INT8/FP16 copies of each window's condition KV)",
    )
    parser.add_argument(
        "--flash-attention-range", choices=list(FLASH_ATTENTION_WINDOWS), default="full",
        help="Area of Flash's local attention around each token: full (default, as trained: "
        "48x48 tokens in the keyframes, 24x24 in the video frames), medium (24x24 and 16x16) "
        "or narrow (16x16 in both). Smaller is faster and changes the output slightly; narrow "
        "softens very fast motion",
    )
    parser.add_argument(
        "--wan-linear", choices=["bf16", "int8"], default="bf16",
        help="Linear layers in Wan's transformer blocks: bf16 (default, the original output) "
        "or int8 (INT8 weights and activations on CUDA: faster keyframes, the output changes "
        "slightly, and Wan's weights take half the memory)",
    )
    parser.add_argument(
        "--flash-linear", choices=["bf16", "int8"], default="bf16",
        help="Linear layers in Flash's transformer blocks: bf16 (default, the original output) "
        "or int8 (INT8 weights and activations on CUDA, with RMSNorm, SwiGLU and residuals "
        "fused: faster frames, the output changes slightly)",
    )
    parser.add_argument(
        "--wan-attention", choices=["bf16", "int8"], default="bf16",
        help="Wan's spatial self-attention: bf16 (default, the original output) or int8 "
        "(INT8 Q/K and FP16 P/V on CUDA: faster keyframes, the output changes slightly)",
    )
    parser.add_argument(
        "--progress-json", action="store_true",
        help=f"Also print machine-readable progress lines ('{PROGRESS_PREFIX}{{json}}') "
        "with the events start, temporary, chunk (one per window) and done, and stop "
        f"like Ctrl+C (exit status {CANCELED_EXIT_CODE}) when a 'cancel' line arrives on stdin",
    )
    add_video_encoder_args(parser)
    return parser.parse_args()


WEIGHTS = Path(__file__).resolve().parent / "weights"
PROGRESS_PREFIX = "@@progress "
# Exit status of a canceled run (Ctrl+C, or "cancel" on stdin with --progress-json).
CANCELED_EXIT_CODE = 130
# --flash-attention-range: tokens per side in the (keyframes, video frames).
FLASH_ATTENTION_WINDOWS = {"full": (48, 24), "medium": (24, 16), "narrow": (16, 16)}


def watch_cancel():
    """With --progress-json: a "cancel" line on stdin stops the run like Ctrl+C.

    The KeyboardInterrupt is raised in the main thread once it is back in
    Python (at most one frame later), so the writer removes its temporary file.
    Anything started as a child process must not inherit this stdin: a child
    polling it for key presses can block on this thread's read.
    """
    if sys.stdin is None:
        return

    def watch():
        try:
            for line in sys.stdin:
                if line.strip() == "cancel":
                    _thread.interrupt_main()
                    return
        except (OSError, ValueError):
            pass

    threading.Thread(target=watch, name="cancel-watch", daemon=True).start()


def emit_progress(enabled, event, **fields):
    """Print one '@@progress {json}' line (with --progress-json).

    A single write with the newline, so no other output lands inside the line.
    """
    if enabled:
        line = json.dumps({"event": event, **fields}, ensure_ascii=False)
        sys.stdout.write(PROGRESS_PREFIX + line + "\n")
        sys.stdout.flush()


def print_line(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def offload_count(value):
    if value == "auto":
        return value
    try:
        count = int(value)
    except ValueError:
        count = -1
    if count < 0:
        raise argparse.ArgumentTypeError("expected auto or a count >= 0")
    return count


def output_height(value):
    try:
        height = int(value)
    except ValueError:
        height = 0
    if height < SIZE_MULTIPLE or height % SIZE_MULTIPLE:
        raise argparse.ArgumentTypeError(f"expected a multiple of {SIZE_MULTIPLE}")
    return height


def choose_model(args, input_height):
    """The model's scale (2 or 4). Fills in the checkpoints not given.

    Checkpoints given by hand decide it, then --model-scale; auto takes the 4x
    model without --height and what sizing.choose_model_scale says with it.
    """
    given = [
        (path, read)
        for path, read in ((args.wan_checkpoint, wan_scale), (args.flash_checkpoint, flash_scale))
        if path is not None
    ]
    require_checkpoints([path for path, _ in given])
    wanted = None if args.model_scale == "auto" else int(args.model_scale)
    if given:
        scale = check_pair(given[0][0], given[1][0]) if len(given) == 2 else given[0][1](given[0][0])
        if wanted not in (None, scale):
            raise ValueError(
                f"--model-scale {wanted} was given, but {given[0][0]} is a {scale}x checkpoint."
            )
    elif wanted is not None:
        scale = wanted
    else:
        scale = 4 if args.height is None else choose_model_scale(args.height, input_height)
    suffix = "_x2" if scale == 2 else ""
    args.wan_checkpoint = args.wan_checkpoint or WEIGHTS / f"wan{suffix}.safetensors"
    args.flash_checkpoint = args.flash_checkpoint or WEIGHTS / f"flash{suffix}.safetensors"
    require_checkpoints((args.wan_checkpoint, args.flash_checkpoint), f" (for the {scale}x model)")
    check_pair(args.wan_checkpoint, args.flash_checkpoint)
    return scale


def require_checkpoints(paths, purpose=""):
    missing = [str(p) for p in paths if p.suffix != ".safetensors" or not p.is_file()]
    if missing:
        raise FileNotFoundError(f"RelayVSR checkpoint not found{purpose}: {', '.join(missing)}")


def plan_wan_offload(args, scale, size, lr_size, device, dtype, encoder):
    """(Wan blocks streamed from CPU memory, of those with their KV cache),
    chosen from the size the models see (``lr_size``; ``size`` is the input's)
    and the free GPU memory unless given."""
    given_blocks, given_kv = (
        None if value == "auto" else value for value in (args.wan_offload_blocks, args.wan_offload_kv)
    )
    if device.type != "cuda":
        if given_blocks or given_kv:
            raise ValueError("--wan-offload-blocks / --wan-offload-kv need a CUDA device.")
        return 0, 0
    profile = wan_memory_profile(
        args.wan_checkpoint, args.flash_checkpoint, dtype, wan_linear=args.wan_linear
    )
    height, width = lr_size
    stride = 32 // scale  # LR pixels per Wan token
    if given_blocks is not None:
        given_blocks = min(given_blocks, profile["blocks"])
    if given_kv is not None:
        given_kv = min(given_kv, given_blocks if given_blocks is not None else profile["blocks"])
    free, _ = torch.cuda.mem_get_info(device)
    reserve = nvenc_bytes(scale * height, scale * width) if encoder.spec.family == "nvenc" else 0
    other = profile["other_bytes"]
    if lr_size != size:  # an input frame, as uint8 and FP32, while it is resized
        other += 3 * 5 * size[0] * size[1]
    if args.flash_attention == "int8":
        latent = 16 // scale  # LR pixels per Flash token
        flash_tokens = -(-height // latent) * -(-width // latent)
        other += FlashVSRConditionNet.int8_attention_bytes(profile["flash_variant"], flash_tokens)
        other += FrameGraph.memory_bytes(flash_tokens)
    if args.flash_linear == "int8":
        other += profile["flash_bytes"] // 2  # INT8 copies of (most of) Flash's weights
    sizes = dict(
        height=height, width=width, blocks=profile["blocks"],
        block_bytes=profile["block_bytes"], other_bytes=other,
        kv_block_bytes=profile["kv_bytes_per_token"] * wan_tokens_per_frame(height, width, stride),
        dtype_bytes=torch.empty((), dtype=dtype).element_size(), free_bytes=free,
        reserve_bytes=reserve, streamed_blocks=given_blocks, streamed_kv=given_kv,
        stride=stride,
    )
    available = psutil.virtual_memory().available
    encoding = encoder.memory_bytes(scale * height, scale * width)

    def ram_needed(plan):
        # Loading holds the whole checkpoint in RAM while the streamed part is
        # copied to pinned memory; the KV caches are pinned at the first frame.
        # The encoder opens after that.
        if not plan.pinned:
            return encoding
        return plan.pinned + max(profile["checkpoint_bytes"], encoding)

    plan = None
    if None in (given_blocks, given_kv):
        try:
            plan = plan_offload(**sizes, margin=ROOMY_MARGIN)
        except MemoryError:
            pass
    if plan is None or ram_needed(plan) + 2 * GIB > available:
        plan = plan_offload(**sizes, margin=MARGIN)
    print_line(f"Memory: {plan.describe()}")
    needed = ram_needed(plan)
    if needed and needed + 2 * GIB > available:
        raise MemoryError(
            f"{'Streaming Wan from CPU memory' if plan.pinned else encoder.codec} needs about "
            f"{needed / GIB:.1f} GiB of RAM; "
            f"{available / GIB:.1f} GiB is available."
        )
    commit = available_commit()
    needed = plan.pinned + min(1.1 * plan.peak, free) + reserve + encoding + PROCESS_MEMORY
    if commit is not None and needed > commit:
        raise MemoryError(
            f"This run needs about {needed / GIB:.0f} GiB of virtual memory (RAM and page file; "
            f"Windows counts GPU memory in it); {commit / GIB:.1f} GiB is available. "
            "Close other programs or enlarge the page file."
        )
    if plan.peak > plan.budget:
        sys.stderr.write("Warning: the given offload counts may not fit in GPU memory.\n")
        sys.stderr.flush()
    return plan.streamed_blocks, plan.streamed_kv


@torch.no_grad()
def main(args):
    if args.window_size < 2 or args.cpu_threads < 1:
        raise ValueError("Require window-size >= 2 and cpu-threads >= 1.")
    encoder = VideoEncoder.from_args(args)
    encoder.validate(args.output)
    if args.output.resolve() == args.input.resolve():
        raise ValueError("Input and output must differ.")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {args.output}; use --overwrite to replace it.")
    torch.set_num_threads(args.cpu_threads)
    fps = input_fps(args.input, args.fps)
    size = lr_size = input_size(args.input)
    scale = choose_model(args, size[0])
    if args.height is not None:
        height, width = size_for_height(args.height, *size, input_pixel_aspect(args.input))
        lr_size = height // scale, width // scale
    encoder.check_size(scale * lr_size[0], scale * lr_size[1])
    print_line(f"Output size: {scale * lr_size[1]}x{scale * lr_size[0]}")
    resized = "" if lr_size == size else f", input resized to {lr_size[1]}x{lr_size[0]}"
    print_line(f"Model: x{scale}{resized}")
    encoder.preflight(fps)
    print_line(f"Encoder: {encoder.describe()}, BT.709 limited range")
    colors, hdr = probe_colors(args.input)
    if colors is not None:
        print_line(f"Input colors: {colors}")
    if hdr is not None:
        sys.stderr.write(
            f"Warning: the input is HDR ({hdr}); it is processed as SDR and written as "
            "BT.709 SDR, so its colors and brightness will be wrong.\n"
        )
        sys.stderr.flush()
    count = FrameCount(args.input)

    def frame_total(produced=0):
        """(frames to expect, exact?): an estimate until the input is counted."""
        total, exact = count.total(start_frame=args.start_frame, max_frames=args.max_frames)
        if total is not None and total < produced:
            return produced, False
        return total, exact

    emit = args.progress_json
    total, exact = frame_total()
    emit_progress(
        emit, "start", input=str(args.input), output=str(args.output),
        total_frames=total, total_exact=exact,
    )
    device = torch.device(args.device)
    if device.type != "cuda" and "int8" in (args.wan_linear, args.flash_linear, args.wan_attention):
        raise ValueError("The --wan-* int8 and --flash-linear int8 options need a CUDA device.")
    if args.wan_attention == "int8" and args.dtype == "fp32":
        raise ValueError("--wan-attention int8 needs --dtype bf16 or fp16.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    streamed_blocks, streamed_kv = plan_wan_offload(
        args, scale, size, lr_size, device, dtype, encoder
    )
    wan, flash = load_checkpoints(
        args.wan_checkpoint, args.flash_checkpoint, device=device, dtype=dtype,
        wan_streamed_blocks=streamed_blocks, wan_streamed_kv=streamed_kv,
        wan_linear=args.wan_linear,
    )
    if args.flash_attention_range != "full":
        condition, video = FLASH_ATTENTION_WINDOWS[args.flash_attention_range]
        flash.use_attention_windows(condition=condition, video=video)
    if args.flash_attention == "int8":
        flash.use_int8_attention()
    if args.flash_linear == "int8":
        flash.use_int8_linear()
    if args.flash_attention == "int8":
        flash.use_frame_graph()  # after the other options: it records their kernels
    if args.wan_attention == "int8":
        wan.use_int8_attention()
    sampler = WanVSRPipeline(
        scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
        sampling={
            "execution_mode": "streaming",
            "num_inference_steps": 1,
            "timesteps": [1000],
            "guidance_scale": 1.0,
            "seed": args.seed,
            "kv_cache_window_size": wan.temporal_context_frames,
        },
    )
    sampler.prepare_streaming(
        model=wan, prompt_embeds=wan.prompt_embeds, device=device, compute_dtype=dtype
    )
    stream = CollaborativeFrameStream(
        wan_model=wan,
        flash_model=flash,
        wan_pipeline=sampler,
        prompt_embeds=wan.prompt_embeds,
        device=device,
        compute_dtype=dtype,
        window_size=args.window_size,
        seed=args.seed,
        lr_size=lr_size,
    )
    # Decoding ahead into page-locked memory keeps the GPU from waiting for
    # the next input frame and makes its upload asynchronous.
    frames = iter_frames(
        args.input, max_frames=args.max_frames, start_frame=args.start_frame,
        pin_memory=device.type == "cuda", prefetch=8,
    )
    packets = (InputFrame(i, rgb, source_time=i / float(fps)) for i, rgb in enumerate(frames))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        with VideoWriter(args.output, fps, encoder) as writer:
            emit_progress(emit, "temporary", path=str(writer.temporary))
            window, window_frames, window_started = 0, 0, time.perf_counter()
            for result in stream.frames(packets):
                # HWC from the start: the first operation reads the CHW output
                # and writes HWC, the same values as converting first and
                # transposing after, without a separate transposing copy.
                chw = result.rgb[0]
                if encoder.high_bit_depth:
                    # 16-bit RGB, so the 10-bit encode is not limited to 8-bit steps.
                    rgb = chw.new_empty(chw.shape[1:] + (3,), dtype=torch.float32)
                    rgb.copy_(chw.permute(1, 2, 0)).add_(1).mul_(RGB48_WHITE / 2)
                    rgb = rgb.round_().clamp_(0, RGB48_WHITE).to(torch.uint16)
                else:
                    rgb = chw.new_empty(chw.shape[1:] + (3,))
                    torch.add(chw.permute(1, 2, 0), 1, out=rgb)
                    rgb = rgb.mul_(127.5).clamp_(0, 255).to(torch.uint8)
                # A CUDA tensor: the writer copies it off the GPU without waiting.
                writer.write(rgb)
                window_frames += 1
                if result.index != result.window_end:
                    continue
                # The last frame of a window: report the window.
                now = time.perf_counter()
                seconds = now - window_started
                total, exact = frame_total(writer.frames)
                if total is None:
                    status = f"frames {writer.frames}"
                else:
                    status = f"frames {writer.frames}/{total}"
                    status += "" if exact else " (estimated total)"
                print_line(f"{status} (window {window}: {window_frames} frames in {seconds:.2f}s)")
                emit_progress(
                    emit, "chunk", index=window, frames=window_frames, produced=writer.frames,
                    seconds=round(seconds, 3), total_frames=total, total_exact=exact,
                )
                window, window_frames, window_started = window + 1, 0, now
    finally:
        packets.close()
        frames.close()
    seconds = time.perf_counter() - started
    extra = {}
    if device.type == "cuda":
        extra["vram_peak_gib"] = round(torch.cuda.max_memory_allocated(device) / 1024**3, 2)
        extra["vram_reserved_peak_gib"] = round(torch.cuda.max_memory_reserved(device) / 1024**3, 2)
    emit_progress(
        emit, "done", frames=writer.frames, fps=round(writer.frames / seconds, 4), output=str(args.output),
        inference_seconds=round(seconds, 3), **extra,
    )
    print_line(f"Saved {writer.frames} frames to {args.output} ({seconds:.2f}s)")


if __name__ == "__main__":
    args = parse_args()
    if args.progress_json:
        watch_cancel()
    try:
        main(args)
    except KeyboardInterrupt:
        sys.stderr.write("\nCanceled\n")
        sys.stderr.flush()
        raise SystemExit(CANCELED_EXIT_CODE)

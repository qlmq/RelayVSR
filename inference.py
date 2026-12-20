# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = []
# ///
"""Run with `python inference.py` after installing the project environment."""

import _thread
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import torch

from refvsr_inference.checkpoints import load_checkpoints
from refvsr_inference.color import RGB48_WHITE, probe_colors
from refvsr_inference.encoding import VideoEncoder, add_video_encoder_args
from refvsr_inference.media import FrameCount, VideoWriter, input_fps, iter_frames
from refvsr_inference.models.wan.sampling import WanVSRPipeline
from refvsr_inference.runtime.streaming import CollaborativeFrameStream, InputFrame


def parse_args():
    parser = argparse.ArgumentParser(description="RelayVSR 4x video super-resolution")
    project_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--input", type=Path, default=project_root / "assets" / "demo" / "input.mp4",
        help="Video or ordered frame directory (default: assets/demo/input.mp4)",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output video: .mp4, .mov or .mkv (.mkv only for --video-codec ffv1)",
    )
    weights = project_root / "weights"
    parser.add_argument(
        "--wan-checkpoint", type=Path, default=weights / "wan.safetensors",
        help="Wan checkpoint (default: weights/wan.safetensors)",
    )
    parser.add_argument(
        "--flash-checkpoint", type=Path, default=weights / "flash.safetensors",
        help="Flash checkpoint (default: weights/flash.safetensors, S step-60000 EMA)",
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
        "--progress-json", action="store_true",
        help=f"Also print machine-readable progress lines ('{PROGRESS_PREFIX}{{json}}') "
        "with the events start, temporary, chunk (one per window) and done, and stop "
        f"like Ctrl+C (exit status {CANCELED_EXIT_CODE}) when a 'cancel' line arrives on stdin",
    )
    add_video_encoder_args(parser)
    return parser.parse_args()


PROGRESS_PREFIX = "@@progress "
# Exit status of a canceled run (Ctrl+C, or "cancel" on stdin with --progress-json).
CANCELED_EXIT_CODE = 130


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
    for checkpoint in (args.wan_checkpoint, args.flash_checkpoint):
        if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
            raise FileNotFoundError(f"RelayVSR checkpoint not found: {checkpoint}")
    torch.set_num_threads(args.cpu_threads)
    fps = input_fps(args.input, args.fps)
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
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    wan, flash = load_checkpoints(
        args.wan_checkpoint, args.flash_checkpoint, device=device, dtype=dtype
    )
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
    )
    frames = iter_frames(args.input, max_frames=args.max_frames, start_frame=args.start_frame)
    packets = (InputFrame(i, rgb, source_time=i / float(fps)) for i, rgb in enumerate(frames))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        with VideoWriter(args.output, fps, encoder) as writer:
            emit_progress(emit, "temporary", path=str(writer.temporary))
            window, window_frames, window_started = 0, 0, time.perf_counter()
            for result in stream.frames(packets):
                if encoder.high_bit_depth:
                    # 16-bit RGB, so the 10-bit encode is not limited to 8-bit steps.
                    rgb = result.rgb[0].float().add_(1).mul_(RGB48_WHITE / 2)
                    rgb = rgb.round_().clamp_(0, RGB48_WHITE).to(torch.uint16)
                else:
                    rgb = result.rgb[0].add(1).mul_(127.5).clamp_(0, 255).to(torch.uint8)
                writer.write(rgb.permute(1, 2, 0).contiguous().cpu())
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
    emit_progress(
        emit, "done", frames=writer.frames, fps=float(fps), output=str(args.output),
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

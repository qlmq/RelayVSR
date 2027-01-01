# Command line

[← README](../README.md) · [Installation](installation.md) · [Command line](usage.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

```bash
python inference.py --input input.mp4 --output output_x4.mp4
python inference.py --input input.mp4 --height 2160 --output output_4k.mp4
```

The output is exactly 4× the input in each direction (2× with `--model-scale 2`),
or as high as `--height` says (see [Output size](#output-size)), and keeps the input's
frame rate. Only video is written: audio, subtitles and chapters are not
copied (mux them from the input afterwards if needed). The output is written to
a temporary file `.refvsr-*.<extension>` next to it and renamed when complete,
so an interrupted run never leaves a partial output.

Options marked *fork* were added in this fork; the rest are the original's.

## Input and output

| Option | Default | |
|---|---|---|
| `--input` | `assets/demo/input.mp4` | A video, or a directory of images in name order (then `--fps` is required). |
| `--output` | (required) | `.mp4`, `.mov` or `.mkv` (*fork*: the original wrote `.mp4` only). `ffv1` and AV1 go into `.mp4` or `.mkv` only. |
| `--height` | — | *Fork.* Output height, a multiple of 4. See [Output size](#output-size). |
| `--overwrite` | off | Replace an existing output. |
| `--fps` | the input's | Override the frame rate; required for image directories. |
| `--start-frame` | 0 | Skip frames at the start. |
| `--max-frames` | all | Process at most this many frames. |

## Model

| Option | Default | |
|---|---|---|
| `--model-scale` | `auto` | *Fork.* `4`: the original model. `2`: LightX2V's 2× model ([Model files](installation.md#model-files)). `auto`: with `--height`, `4` from an enlargement of 4 on and `2` below; without it, `4`. Checkpoints given by hand decide the scale (one is enough: the other default follows), and a contradiction is an error before the models load. Speed and GPU memory depend on the output size, not on the scale ([measurements](performance.md#2-model)). |
| `--wan-checkpoint` | `weights/wan.safetensors` | `weights/wan_x2.safetensors` for the 2× model. |
| `--flash-checkpoint` | `weights/flash.safetensors` | S, step 60000, EMA. `weights/flash_x2.safetensors` for the 2× model. |
| `--window-size` | 16 | Wan generates a reference frame every `window-size − 1` frames; Flash produces the frames in between. |
| `--dtype` | `bf16` | `fp16` and `fp32` are also supported (FP32 doubles the memory). |
| `--flash-attention` | `bf16` | `int8`: Flash's local attention with INT8 queries and keys and FP16 probabilities and values (CUDA). Windows about 12% faster at 1080p and 4K output; the output changes slightly (about 54 dB PSNR against `bf16`); the GPU keeps INT8/FP16 copies of each window's condition keys and values (about 64 MB at 1080p, 256 MB at 4K output). Up to about 1440p output, it also replays Flash's frames as a CUDA graph (faster, about 0.1 GB, same output; see [Speed and memory](performance.md#flash-frames-as-a-cuda-graph)). See [Speed and memory](performance.md#int8-local-attention). |
| `--flash-attention-range` | `full` | Area of Flash's local attention around each token, in the two keyframes and in the video frames: `full` 48×48 and 24×24 tokens (as trained), `medium` 24×24 and 16×16, `narrow` 16×16 in both (one token is 16×16 output pixels: 4×4 input pixels at 4×, 8×8 at 2×). `tile`: every 8×16 tokens share one area around them, in each layer as large as that layer needs (384 to 768 tokens of a keyframe, 128 to 768 of a video frame), and all of Flash but its encoders' convolutions runs in INT8 kernels of its own: by far the fastest, and closer to `full` than `medium`. It needs `--flash-attention int8`, `--flash-linear int8` and an RTX 30 series GPU or later. The others work with `bf16` and `int8` attention. With all four `int8` options, windows are 10% / 11% faster at 1080p with libx264, 19% / 28% with hevc_nvenc, and 21% / 25% at 4K (`medium` / `narrow`). Detail drops by about 0.4% / 2% on average; `narrow` softens very fast motion. See [Speed and memory](performance.md#smaller-attention-range-in-flash) and [Shared attention range](performance.md#shared-attention-range). |
| `--flash-overlap` | `decode` | The last frame of a window is also the first of the next. `decode`: Flash runs it again for the new window, as the original does. `reuse`: the new window continues with what Flash remembers of it, one frame less per window; the output changes very little, in the first frames of each window (47 dB PSNR in the worst frame of eight clips at `--window-size 24`, 41 dB at 16). Works with every other option. |
| `--wan-linear` | `bf16` | `int8`: the linear layers in Wan's transformer blocks with INT8 weights (one scale per output channel) and INT8 activations (one scale per token) (CUDA). Windows about 15% faster at 1080p and 4K output (27–28% with `--flash-attention int8`); the output changes slightly (about 50 dB PSNR against `bf16`); Wan's block weights take 4.6 instead of 9.2 GiB, so more stays on the GPU and less page-locked CPU memory is needed. See [Speed and memory](performance.md#int8-linear-layers-in-wan). |
| `--flash-linear` | `bf16` | `int8`: the linear layers in Flash's transformer blocks with INT8 weights and activations, with the RMSNorms, SwiGLU and residual additions fused into the quantization and the products (CUDA). Windows about 10% faster at 1080p and 4K output (about 35% at 1080p and 42% at 4K with the other two `int8` options); the output changes slightly (about 52 dB PSNR against `bf16`). See [Speed and memory](performance.md#int8-linear-layers-in-flash). |
| `--wan-attention` | `bf16` | `int8`: Wan's spatial self-attention with INT8 queries and keys and FP16 probabilities and values (CUDA, `--dtype` `bf16` or `fp16`). Windows about 5% faster on its own, 7–8% on top of the other three `int8` options (about 45% at 1080p, with the CUDA graph, and 47% at 4K for all four); the output changes slightly (about 54 dB PSNR against `bf16`). See [Speed and memory](performance.md#int8-spatial-attention-in-wan). |
| `--wan-attention-range` | `full` | Area of Wan's spatial attention, 22×40 tokens (32×32 output pixels each) in the current and the last three keyframes: `full` centered on each token, as trained; `tile`: every 8×16 tokens share what they read, all that is in their 22×40 of the current keyframe and the nearest 1152, 640 and 640 tokens of the earlier ones, and all of Wan's blocks runs in INT8 kernels of its own (needs `--wan-attention int8`, `--wan-linear int8` and an RTX 30 series GPU or later). A keyframe takes about 40% less time than with those two options alone, and the KV cache half the memory. See [Shared attention range](performance.md#shared-attention-range). |
| `--seed` | 42 | |
| `--device` | `cuda` | |
| `--cpu-threads` | 8 | CPU threads for PyTorch. |

## Output size

*Fork.* With `--height`, the width follows the input's display aspect ratio (its
sample aspect ratio is applied, so a 720×480 DVD with SAR 32:27 becomes
1920×1080), rounded to a multiple of 4. Each model has a fixed scale, so the
input is resized to a half (2× model) or a quarter (4× model) of the output
first: bicubic, with antialiasing when it shrinks; an input that already has that
size is left as it is.

| Input → output height | Model (`auto`) | Input resized to |
|---|---|---|
| 270 → 1080, 540 → 2160 | 4× | — |
| 540 → 1080, 1080 → 2160 | 2× | — |
| 480 → 1080, 720 → 1080, 1080 → 1080 | 2× | 540 lines |
| 720 → 2160 | 2× | 1080 lines |

Why the 2× model below 4×: [Which model](performance.md#which-model-for-which-enlargement).
Only the chosen model is loaded, and only its checkpoints have to exist. Two
lines on stdout tell the result:

```text
Output size: 1920x1080
Model: x2, input resized to 960x540
```

Without `--height`, the sample aspect ratio is ignored, as in the original.
`h264_nvenc` encodes at most 4096 pixels per side, `hevc_nvenc` and `av1_nvenc`
8192; larger outputs are an error before the models load.

## Colors

*Fork.* The original converted every input with the BT.601 matrix and wrote
the output without color tags, so players treated HD output as BT.709 and hues
shifted. Now:

- **Input:** converted to RGB with the stream's own matrix, range and chroma
  siting. Untagged input is treated as BT.709 from 720 lines up and BT.601
  below; 4:2:0 / 4:2:2 chroma is left-sited (center for `yuvj*`). A line such
  as `Input colors: bt601 limited range (untagged, chosen by height)` says what
  was used.
- **Output:** BT.709, limited range, left-sited chroma, tagged as such (matrix,
  primaries, transfer and range in every container; chroma siting in
  `.mp4` / `.mov`).
- **HDR input** (PQ or HLG) is processed as SDR, with a warning on stderr: its
  colors and brightness will be wrong.

## Encoding

*Fork.* The options follow FlashVSR+. Without any, the encoder settings are the
original's (libx264, `fast`, CRF 18, `yuv420p`).

| Option | |
|---|---|
| `--video-codec` | `libx264` (default, as in the original), `libx265`, `libsvtav1` (AV1 on the CPU), `hevc_nvenc`, `h264_nvenc`, `av1_nvenc` (RTX 40 series and newer), or lossless `ffv1` |
| `--video-preset` | `ultrafast` … `placebo` for x264 / x265, `p1` … `p7` for NVENC, `0` (slowest) … `13` for `libsvtav1`; not for FFV1 |
| `--video-quality` | CRF for x264 / x265, CQ for NVENC: 0–51 (`av1_nvenc` 0–63), CRF for `libsvtav1`: a whole number 0–63; lower is better; not for FFV1 |
| `--video-pix-fmt` | Output pixel format (see below) |
| `--video-tune` | Encoder tune (see below); not for FFV1 |
| `--video-threads` | Size of libx265's thread pool (1 or more), or threads of libx264 / FFV1 (`0`: automatic). Default: automatic. Not for NVENC and `libsvtav1` (use `--svtav1-params lp=N`, 1–6) |
| `--x265-params`, `--x264-params`, `--svtav1-params` | Extra parameters for that encoder, `key=value:key=value` |
| `--nvenc-options` | Extra FFmpeg options for the NVENC encoders, for example `--nvenc-options="-bf 3 -rc-lookahead 48"` (with `=`, since the value starts with a dash) |

The extra parameters come after the built-in ones and override them. Those of an
encoder other than the chosen one are ignored.

Defaults per codec (those of the codecs the original does not have aim at about
the same quality as its libx264; they are estimates, not measured):

| Codec | Preset | Quality | Pixel format | Other pixel formats | Containers |
|---|---|---|---|---|---|
| `libx264` | `fast` | CRF 18 | `yuv420p` | `yuv444p`, `yuv420p10le`, `yuv422p10le`, `yuv444p10le` | mp4, mov, mkv |
| `libx265` | `medium` | CRF 20 | `yuv420p10le` | `yuv420p`, `yuv422p10le`, `yuv444p10le` | mp4, mov, mkv |
| `hevc_nvenc` | `p5`, tune `hq` | CQ 21 | `yuv420p10le` | `yuv420p` | mp4, mov, mkv |
| `h264_nvenc` | `p5`, tune `hq` | CQ 19 | `yuv420p` | `yuv444p` | mp4, mov, mkv |
| `av1_nvenc` | `p5`, tune `hq` | CQ 26 | `yuv420p10le` | `yuv420p` | mp4, mkv |
| `libsvtav1` | `6`, tune `vq` | CRF 25 | `yuv420p10le` | `yuv420p` | mp4, mkv |
| `ffv1` | — | lossless | `yuv420p10le` | `yuv420p`, `yuv444p`, `yuv422p10le`, `yuv444p10le` | mp4, mkv |

Tunes and built-in parameters:

| Codec | Tunes (default first) | Built-in parameters |
|---|---|---|
| `libx264` | `none`, `film`, `animation`, `grain`, `stillimage`, `psnr`, `ssim`, `fastdecode`, `zerolatency` | none |
| `libx265` | `none`, `grain`, `psnr`, `ssim`, `fastdecode`, `zerolatency`, `animation` | none |
| `hevc_nvenc`, `av1_nvenc` | `hq`, `none`, `uhq`, `ll`, `ull`, `lossless` | see below |
| `h264_nvenc` | `hq`, `none`, `ll`, `ull`, `lossless` | see below |
| `libsvtav1` | `vq`, `psnr`, `ssim`, `ms-ssim`, `vmaf` | `enable-variance-boost=1:lp=5` |

- Extra parameters apply after the tune and override what it sets.
- `lossless` ignores `--video-quality` and turns adaptive quantization off, which
  NVENC does not allow with it. The RTX 40 series has no lossless AV1.
- `lp` of `libsvtav1` also sets its memory: at 4K about 11 GiB at 5 and 20 GiB at
  6 (or 0, automatic, with 32 threads). The memory check counts it.
- NVENC encodes with VBR at constant quality, two-pass (`multipass fullres`),
  spatial and temporal AQ, 20 frames of lookahead and 4 B-frames;
  `hevc_nvenc` is capped at 80 Mbit/s. FFV1 is version 3, intra-only, with 24
  slices and CRCs.
- `libsvtav1` holds up to about 140 frames: the upscaling waits when it falls
  behind (at 4K with slow presets), and after the last progress
  line it still encodes those frames ([measured](performance.md#svt-av1)). SVT-AV1
  itself advises against presets 10–13 for normal use, and at 4K uses 9 for them.
- FFmpeg does not write AV1 to `.mov`.
- With a 10-bit pixel format the model's output goes to the encoder at 16 bits
  per channel instead of being rounded to 8 bits, which reduces banding.
- 10-bit H.264 NVENC needs an RTX 50 series GPU and is not offered.
- HEVC in `.mp4` / `.mov` is tagged `hvc1` so that Apple players open it.
- Color conversion and encoding run on two threads of their own, so a
  CPU encoder works while the GPU processes the next frames. libx264 uses all
  CPU threads (the original used one).
- A wrong combination (e.g. `ffv1` or AV1 with `.mov`, an NVENC preset for x264,
  `--video-quality` with FFV1), an extra parameter the encoder does not know or
  accept, and an encoder that cannot open (e.g. no NVENC GPU) fail before the
  models load.

A line such as `Encoder: hevc_nvenc, p5, hq, cq 21, yuv420p10le, BT.709
limited range` shows the settings used.

## Memory planning

*Fork.* Wan's 30 transformer blocks hold 9.2 GiB of weights (4.6 GiB with
`--wan-linear int8`, 3.9 GiB with `--wan-attention-range tile` too), and their KV
caches grow with the frame size (11.2 GiB at 4K output, half of that with
`--wan-attention-range tile`). Blocks can keep
their weights, and their KV caches too, in page-locked CPU memory; they are
copied to the GPU one block at a time, the next one while the current one
runs. The computation is the same, so the output is bit-identical; only speed
changes (see [Speed and memory](performance.md)).

| Option | Default | |
|---|---|---|
| `--wan-offload-blocks` | `auto` | How many blocks keep their weights in CPU memory (0–30). |
| `--wan-offload-kv` | `auto` | How many of those also keep their KV cache in CPU memory. |

`auto` estimates the GPU memory each plan needs from the input size and
picks the fewest blocks that fit in the GPU memory that no program uses before the
models load, keeping 2 GiB of it free in case other programs grow, if there is enough
RAM for it (0.8 GiB otherwise; see
[Speed and memory](performance.md#when-other-programs-use-the-gpu)). With an NVENC
codec it also reserves the encoder's memory (about 0.75 GiB at 1080p, 2.3 GiB at 4K).
The plan is printed:

```text
Memory: Wan weights of 4/30 blocks in CPU memory (1.2 GiB pinned); estimated GPU use 12.3 of 12.6 GiB
Memory: Wan weights of 30/30 blocks and KV caches of 8 in CPU memory (12.1 GiB pinned); estimated GPU use 12.0 of 12.1 GiB
```

If nothing fits (output larger than about 3840×2160 on 16 GB), or the RAM is too
small for the page-locked part, the run stops with a `MemoryError` before the models
load. If it is other programs that leave too little GPU memory, it goes on with a
warning: Windows then pages their memory out, which can be very slow. On Windows it
also stops when the virtual memory (RAM and page file, in which Windows counts GPU
memory too) has too little left: about 21 GiB at 1080p and 32 GiB at 4K (13 and
20 GiB with all the `int8` and `tile` options), 1–2 GiB more with NVENC, and with `libsvtav1` at its default
preset 3 GiB more at 1080p and 9 GiB more at 4K (12 GiB with presets 0–2). Numbers
given by hand are used as given, with a warning if they may not fit.

## Progress and cancellation

*Fork.* After each window a line goes to stdout:

```text
frames 31/80 (window 1: 15 frames in 1.21s)
```

The first window has `--window-size` frames, later ones `--window-size − 1`.
The total is exact for image directories and for `.mp4` / `.mov` input. For
other containers it starts as duration × frame rate, marked
`(estimated total)`, until a background thread has counted the packets; it is
left out when the input has no duration. `--start-frame` and `--max-frames`
are applied. The run ends with `Saved 80 frames to output.mp4 (8.25s)`.

### `--progress-json`

Adds machine-readable lines `@@progress {json}`:

| Event | When | Fields |
|---|---|---|
| `start` | before the models load | `input`, `output`, `total_frames`, `total_exact` |
| `temporary` | the temporary output is created | `path` |
| `chunk` | after each window | `index`, `frames`, `produced`, `seconds`, `total_frames`, `total_exact` |
| `done` | at the end | `frames`, `fps` (processing speed: `frames` / `inference_seconds`, without loading the models), `output`, `inference_seconds`, `vram_peak_gib`, `vram_reserved_peak_gib` |

With `--progress-json`, a line `cancel` on stdin stops the run like Ctrl+C,
within about a second. Keeping stdin open does not delay a normal exit.

### Exit status

| Status | |
|---|---|
| 0 | Done. |
| 1 | Error, including encoding errors and `MemoryError` from the planning. |
| 130 | Canceled (`cancel` or Ctrl+C): `Canceled` on stderr, the temporary file is removed and no output is written. |

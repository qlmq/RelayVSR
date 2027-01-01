# Speed and memory

[← README](../README.md) · [Installation](installation.md) · [Command line](usage.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

Measured on Windows 11 with an RTX 4070 Ti Super (16 GB), 80 frames,
`--window-size 16` and bf16, unless noted. "Window" is the time for one window
of 15 frames after the first; NVENC ran with `p7`, `uhq` and CQ 16; "GPU peak" is the whole GPU's memory use as
`nvidia-smi` reports it (other programs included, about 0.8 GB here).

## Results

| Input → output | Codec | Wan in CPU memory | Window | Per frame | GPU peak |
|---|---|---|---|---|---|
| 480×270 → 1920×1080 | libx264 | weights of 4 blocks (1.2 GiB) | 1.02 s | 0.068 s | 14.0 GB |
| 480×270 → 1920×1080 | hevc_nvenc | weights of 6 blocks (1.8 GiB) | 1.04 s | 0.070 s | 14.0 GB |
| 480×270 → 1920×1080 | ffv1 | weights and KV of all 30 blocks (by hand) | 1.12 s | 0.075 s | 3.4 GB |
| 960×540 → 3840×2160 | libx264 | weights of 30 blocks, KV of 8 (12.1 GiB) | 3.91 s | 0.26 s | 13.5 GB |
| 960×540 → 3840×2160 | hevc_nvenc | weights of 30 blocks, KV of 14 (14.4 GiB) | 4.00 s | 0.27 s | 13.3 GB |

The plans are the ones `auto` chose, except where noted. The first window
takes longer: it has 16 frames, includes warm-up, and on the first run Triton
also compiles its kernels.

## 2× model

With `--model-scale 2` a Wan token still covers 32×32 output pixels and a Flash token
16×16, so both models do the same work as at 4× for the same output size:

| Input → output | Options | Per frame | GPU peak |
|---|---|---|---|
| 960×540 → 1920×1080 | default | 0.066 s | 14.3 GB |
| 480×270 → 1920×1080 (4×) | default | 0.066 s | 14.3 GB |
| 960×540 → 1920×1080 | all four `int8`, `--window-size 24`, `medium` range | 0.036 s | 9.9 GB |
| 1920×1080 → 3840×2160 | default | 0.27 s | 14.8 GB |
| 1920×1080 → 3840×2160 | default, hevc_nvenc | 0.27 s | 14.6 GB |
| 1920×1080 → 3840×2160 | all four `int8`, `--window-size 24`, `medium` range | 0.121 s | 14.7 GB |

(80 frames, libx264 unless noted, window medians without the first and the last
window; the 1080p `default` rows ran twice, alternating. Peaks in GiB, measured
before `auto` left 2 GiB free, which lowers those above 14 to about 14.)

The 2× model reads an input with 4 times the pixels of the 4× model's, so a slow
decoder shows: with an FFV1 1080p input (43 ms per frame to decode) 4K output
with all four `int8` options was about 15% slower than at 4×, with H.264 equal.

What differs from 4×: Wan reads the LR frame itself in 8×8 pixel patches
instead of a 4× bilinear upsampling of it in 16×16 patches, Flash's third
convolution has stride 2, and the input is padded to a multiple of 16 instead
of 8. The layout was taken from the checkpoints and agrees with
[LightX2V's implementation](https://github.com/ModelTC/LightX2V/tree/main/lightx2v/models/networks/relayvsr).
Against LightX2V's published sample output (61 frames, same RGB input) the PSNR is
32.4 dB, what two different seeds (34.4 dB) and the sample's x265 compression
(35.3 dB) account for.

### Which model for which enlargement

Six 1080p clips (Xiph: pedestrian_area, sunflower, tractor, old_town_cross,
park_joy, station2; 46 frames) were shrunk, upscaled to 1080 lines with both
models, and compared with the originals. Means of the six; detail is the mean
absolute Laplacian relative to the original's (1 = as much), flicker the error of
the frame-to-frame change (lower is better):

| Enlargement | Model | PSNR | SSIM | Detail | Flicker |
|---|---|---|---|---|---|
| 2 (540 → 1080) | 2× | 28.61 | 0.833 | 0.77 | 6.21 |
| | 4× | 27.98 | 0.781 | 0.56 | 7.18 |
| 2.25 (480 → 1080) | 2× | 28.36 | 0.818 | 0.68 | 6.50 |
| | 4× | 27.88 | 0.780 | 0.56 | 7.21 |
| 3 (360 → 1080) | 2× | 27.97 | 0.802 | 0.65 | 6.83 |
| | 4× | 27.66 | 0.777 | 0.56 | 7.27 |
| 4 (270 → 1080) | 2× | 27.50 | 0.784 | 0.62 | 7.27 |
| | 4× | 27.42 | 0.777 | 0.58 | 7.32 |

With the inputs compressed first (x264, CRF 27) the order is the same with
smaller differences (at 3: 26.59 / 0.747 / 0.63 / 8.36 against 26.54 / 0.738 /
0.57 / 8.57). The two take the same time for the same output, so `auto` uses the
2× model below 4 and the 4× model, on its native scale, from 4 on.

At 4K, against two native 4K clips (old_town_cross, crowd_run; 31 frames), the 2×
model from 1920×1080 reached 26.55 dB / SSIM 0.723 and the 4× model from
960×540 25.17 dB / 0.640, with no shift (below 0.06 pixels) and no visible window
seams (the change at a seam is 0.99–1.04 times the original's).

Plain bicubic resizing has a higher PSNR (36.0 at 2, 32.5 at 3) but much less
detail (0.41 and 0.25): the models generate detail, which is not pixel for pixel
the original's. Both models also deepen very dark areas (an input level of 17
comes out near 3), the original code included.

## How block streaming works

RelayVSR runs Wan only on reference frames, once per `--window-size − 1`
frames, and Flash on every frame. So Wan's 9.2 GiB of weights are needed only
briefly, which makes it cheap to keep them in CPU memory:

- Each streamed block's weights are packed into one page-locked buffer. Two
  GPU slots of one block each take turns: while block *i* runs in one slot, a
  separate CUDA stream copies block *i + 1* into the other. Events keep a slot
  from being overwritten before its block has run.
- A block's KV cache holds the keys and values of the last 4 reference
  frames: 49,152 bytes per token of a frame, so 0.37 GiB per block at 960×540
  input (8,160 tokens per frame) and 11.2 GiB for all 30. When it is streamed
  too, only the frames it holds are copied in, and only the frame the block
  has just written is copied back.
- The computation is unchanged. Outputs written with FFV1 are bit-identical
  with nothing, everything, or some of the blocks streamed (checked at 1080p
  over 80 frames, which wraps the KV ring buffer).

The copies mostly overlap with computation: at 4K, Wan's blocks never wait for
their weights (1.6–1.8 s of computation per reference frame). At 1080p,
streaming the weights and KV caches of all 30 blocks makes a window about 7%
slower (1.12 instead of 1.05 s) and lowers the GPU peak from 14.8 to 3.4 GB. At 4K, with
PyTorch 2.10 and FFV1 output, weights of 30 blocks with the KV caches of 6, 15
or 30 of them took 5.7, 5.6 and 5.9 s per window.

## How `auto` plans

The estimate for a plan is

```text
Wan outside the blocks and Flash             0.29 GiB
+ resident blocks' weights                   0.305 GiB each (0.153 with --wan-linear int8,
                                               0.131 with --wan-attention-range tile too)
+ resident blocks' KV caches                 tokens per frame × 49,152 bytes each
                                               (24,672 with --wan-attention-range tile)
+ two weight slots (if any block streams)    2 × a block's weights
+ two KV slots (if any KV cache streams)
+ working memory                             0.19 GiB + 2.386e-4 GiB × tokens per frame
```

with tokens per frame = ⌈height / 8⌉ × ⌈width / 8⌉ of the input (bf16; FP32
doubles the working memory). It matched measured peaks within 0.05 GiB. The
plan must fit in the GPU memory that no program uses (asked from the driver through
NVML: on Windows CUDA's own number leaves out what other programs use) minus

- 2 GiB for other programs that grow and what the estimate does not see (cuBLAS
  workspaces, kernels), or 0.8 GiB if that needs more RAM than there is or does
  not fit (a plan that left 0.5 GB free ran 9% slower),
- the allocator's fragmentation: 0.3 × working memory with
  `expandable_segments` (the default), 0.7 × without,
- NVENC's memory with an NVENC codec: 0.25 GiB + 0.25 GiB per output megapixel.

`auto` looks for the fewest streamed KV caches first and then for the fewest
streamed blocks (a KV cache can only be streamed with its block's weights).

## When other programs use the GPU

Windows lets programs overcommit GPU memory and pages it between them. With a
plan that filled the GPU up to 0.8 GiB, a 4K run slowed down badly as soon as
another program took 1 GiB: now `auto` leaves 2 GiB. A second process computed
without a pause on a tensor of 10 MB or 1 GiB meanwhile (4K, 2× model, window
times in seconds):

| Free margin | Options | Alone | 10 MB | 1 GiB |
|---|---|---|---|---|
| 0.8 GiB (before) | default, libx264 | 3.9 | 4.0 | 5.3–26 |
| | all four `int8`, `--window-size 24`, `medium`, libx264 | 2.8 | 2.8 | 11–13 |
| 2 GiB | default, libx264 | 3.9 | 4.0 | 4.9 |
| | default, hevc_nvenc | 4.0 | 4.1 | 5.0 |
| | all four `int8`, `--window-size 24`, `medium`, libx264 | 2.8 | 2.8 | 3.1 |
| | all four `int8`, `--window-size 24`, `medium`, hevc_nvenc | 2.6 | 2.6 | 3.1 |

The 4× model behaves the same. What remains at 1 GiB is the other program's
share of the GPU. A program that takes more than about 2 GiB during a run can
still slow it down; `--wan-offload-blocks 30 --wan-offload-kv 30` then leaves the
most room (4K: 5.3 GB at the same speed, for 20 GiB of page-locked memory).

Since 2026-12-31 `auto` also counts what other programs already use when a run starts:
CUDA's own number, on Windows, does not contain it. Beside a program that kept using
4 GiB of GPU memory, a 4K run (four `int8`, `tile`, `reuse`, `--window-size 24`, av1_nvenc)
had not finished its second window after two minutes before; now it takes 46 ms per frame,
and 39 ms alone.

Windows also counts GPU memory in its limit for virtual memory (RAM + page file),
and refuses allocations beyond it with RAM to spare; NVENC then fails to open
("Cannot allocate memory"). The run checks for that before loading the models.
Page-locked buffers are now registered at their exact size: PyTorch's
`pin_memory=True` rounds each up to a power of two, about 6 GiB more at 4K.

## SVT-AV1

960×540 → 3840×2160 and 480×270 → 1920×1080, 230 frames, all four `int8`,
`--window-size 24`, `medium` range, 32 threads, `libsvtav1` at CRF 16. The time includes writing out the
frames the encoder still holds; "reserved" is what SVT-AV1 allocates when it opens:

| Output | Codec | Time | Frames/s | Reserved | RAM peak of the process |
|---|---|---|---|---|---|
| 4K | `libsvtav1`, preset 2 | 114 s | 2.0 | 11.4 GiB | 17.9 GiB |
| 4K | `libsvtav1`, preset 6 | 36 s | 6.3 | 8.7 GiB | 15.3 GiB |
| 4K | `hevc_nvenc` | 26 s | 8.8 | — | — |
| 1080p | `libsvtav1`, preset 2 | 31 s | 7.4 | 3.2 GiB | — |
| 1080p | `libsvtav1`, preset 6 | 10 s | 23 | 2.4 GiB | — |
| 1080p | `libx264` | 8 s | 28 | — | — |

At 4K with preset 2 the encoder took frames as fast as they came for the first
139, then the windows waited for it (2.3 → 10–12 s) with the RAM constant, and 58 s
passed between the last progress line and the end.

A cancel does not wait for the encoder: freeing SVT-AV1 halfway took 50–80 s at
4K, so the encoder is left to end with the process (exit within 3.2 s, during the
encode and while the last frames are written out).

## Where the time goes

A window spends about 0.43 s in Wan (one reference frame) and 15 × 40 ms in
Flash at 1080p, and 1.6–1.8 s in Wan and 15 × 148 ms in Flash at 4K. In
Flash, 60% of the time is the local attention kernel and
most of the rest matrix multiplications; those are left as they are, because a
different algorithm or block shape would change the rounding of the sums.
(Measured before Wan's RoPE was fused, which takes about 0.04 s off Wan's part
at 1080p and 0.2 s at 4K.)

## Speed-ups with bit-identical output

Each change below was checked to give frame-for-frame identical FFV1 output
(8-bit and 10-bit, 1080p and 4K). Interleaved runs of 80 frames, window
medians over 3 rounds:

| Version | 1080p window | 4K window |
|---|---|---|
| Before these changes | 1.227 s | 4.828 s |
| + input decoded ahead, output copied asynchronously, attention border skip | 1.090 s (−11%) | 4.470 s (−7%) |
| + condition keys rotated once, KV planes not concatenated | 1.073 s | 4.304 s |
| + fused RoPE kernel (Flash) | 1.043 s (−15% in all) | 4.166 s (−14% in all) |

A later change, measured in its own interleaved runs (so its times do not
continue the table above; 3 rounds at 1080p, 2 at 4K):

| Version | 1080p window | 4K window |
|---|---|---|
| Before | 0.975 s | 3.88 s |
| + fused RoPE kernel (Wan) | 0.932 s (−4%) | 3.68 s (−5%) |
| Before, all three `int8` options | 0.635 s | 2.44 s |
| + fused RoPE kernel (Wan), all three `int8` options | 0.591 s (−7%) | 2.24 s (−8%) |

Together that is about −19% at 1080p and −18% at 4K. Fusing the modulation and
gated residuals of Wan's blocks afterwards changed little here (1080p: none,
4K: 3.68 → 3.65 s), but more with `int8` (see below).

- **Input decoded ahead:** a thread decodes up to 8 frames (now a window) ahead into
  page-locked memory, so the GPU does not wait for the next frame (about 7 ms
  per frame at 960×540 input) and its upload is asynchronous.
- **Output copied asynchronously:** the conversion to 8/16-bit RGB writes the
  HWC layout directly (no separate transposing copy, 3.4 ms per 4K frame), and
  the copy to the CPU goes to reused page-locked buffers on its own CUDA stream.
  The encoding thread waits for the copy, so the main loop no longer
  synchronizes with the GPU every frame.
- **Attention border skip:** Flash's local attention kernel skips key blocks
  whose rows are all outside the frame. Fully masked blocks do not change the
  running maximum, sum or accumulator, so the result is the same; the kernel
  is 5–10% faster.
- **Condition keys rotated once, no concatenation:** the start and end
  condition keys have RoPE positions that do not change within a window, so
  they are rotated once (in place, in the stream's own cache) instead of every
  frame, and the attention kernel reads the condition and video KV planes from
  two tensors instead of a 4-plane copy made in every layer of every frame.
- **Fused RoPE kernel (Flash):** one Triton kernel instead of about 8 PyTorch
  kernels, rounding each product and sum exactly as the eager code does, and
  writing a contiguous result (4.6–6× faster than eager RoPE plus the copy).
- **Fused RoPE kernel (Wan):** the same for Wan's self-attention, which rotates
  the queries and the keys of all cached frames in every block. Its tables are
  FP32, so products and sums stay FP32 and only the result is rounded; the
  tables are read once for all 24 heads (7–8× faster for the keys of 4 frames).
- **Fused modulation and gated residuals (Wan):** `normed × (1 + scale) + shift`
  and `hidden + output × gate` are one kernel each instead of 3 to 5 that write
  FP32 intermediates, with the same rounding.
- Changing the attention kernel's `num_warps` / `num_stages` also gives
  identical output, but the current setting (4 / 2) was already the fastest.

On 2026-12-24 (also bit-identical, 171 frames at 1080p and 116 at 4K, per frame, 2
rounds):

| Output | Options | Before | After |
|---|---|---|---|
| 1080p libx264 | default | 62.2 ms | 60.7 ms (−2%) |
| 4K libx264 | default | 244 ms | 235 ms (−4%) |

- **Contiguous tokens in Wan:** its embeddings are transposed views, and every block
  kept that layout, so the fused modulation and residual kernels never ran for them.
  One copy at the start makes a keyframe 6% faster (14% with the `int8` options).
- **Longer queue in front of the encoder:** 12 instead of 4 finished frames wait in
  page-locked memory. While the GPU works on a keyframe no frame arrives, and a CPU
  encoder now has enough to go on with: 30.1 → 24.6 ms per frame at 1080p with all four
  `int8` options, `medium` and libx264. No effect where the GPU is the limit.
- **Overlap frame:** its output was already written with the last window, so only
  its keys and values are computed in Flash's last block, and no pixels.

The GPU memory peak is unchanged; the page-locked output buffers take 14
frames of host memory (350 MB at 4K, 700 MB for 10-bit).

On 2026-12-31 (also bit-identical, av1_nvenc, 140 frames at 1080p and 80 at 4K, per frame,
2 and 3 rounds). These matter more with the `int8` options, where a frame takes less time:

| Output | Options | Before | After |
|---|---|---|---|
| 1080p | default | 62.6 ms | 61.5 ms (−2%) |
| 4K | default | 240 ms | 237 ms (−1%) |

- **A whole window decoded ahead** (at least 8 frames, and up to 256 MB of them) with 4 decoder
  threads instead of one: reading 960×540 H.264 took longer than the models at 1080p.
- **The next frame uploaded ahead** on a CUDA stream of its own. In the compute stream its
  copy waited for the copy of the last output frame, and the GPU stood still meanwhile.
- **Color conversion and encoding on two threads** instead of one, and without a copy of
  the RGB frame, which took longer than the conversion itself.

On 2027-01-02 a run starts sooner (also bit-identical; whole runs with av1_nvenc, 2 rounds;
with the `int8` options 0.3 and 0.7 s of it are faster windows):

| Output | Options | Frames | Before | After |
|---|---|---|---|---|
| 1080p | default | 140 | 23 s | 17 s |
| 4K | default | 80 | 36 s | 33 s |
| 1080p | four `int8`, both `tile`, `reuse` | 140 | 16 s | 9 s |
| 4K | four `int8`, both `tile`, `reuse` | 140 | 25 s | 16 s |

- **Weights from the file straight to the GPU**, in pieces of 8 MB by 8 threads, instead of
  through the RAM, which held all 10 GB of them meanwhile. The layers are no longer filled
  with random numbers first.
- **Without diffusers and accelerate**, which took 2 s to import: the few layers that Wan uses of
  diffusers are in `refvsr_inference/models/wan/_diffusers.py`.

## INT8 local attention

`--flash-attention int8` trades a slight change of the output for speed. Flash's
local attention takes about 39% of a window at 1080p and a third at 4K. On
GeForce GPUs, tensor cores run BF16 and FP16 with FP32 accumulation at half
rate, but INT8 with INT32 accumulation at full rate, so:

- Queries and keys are quantized to INT8 with one scale per token (the dot
  products are exact integers). The queries and the current frames' keys are
  rotated (RoPE) and quantized in one kernel; the condition keys, fixed for a
  window, once per window.
- Every key has the condition keys' mean subtracted first. Subtracting the same
  vector from all keys leaves each query's softmax unchanged, and centred keys
  use the INT8 range better (as in SageAttention).
- Probabilities and values are FP16 with FP16 accumulation within a block of
  64 keys (FP32 across blocks), and the query tile is 8 × 16 instead of 4 × 16.
- The kernel is 1.55× (1080p) to 1.6× (4K) as fast as the BF16 one.

Interleaved runs (80 frames, window medians over 3 rounds, libx264):

| Output | `bf16` | `int8` | GPU peak |
|---|---|---|---|
| 1920×1080 | 0.970 s | 0.851 s (−12%) | +0.1 GB |
| 3840×2160 | 3.87 s | 3.41 s (−12%) | +0.2 GB |

The INT8/FP16 copies of a window's condition keys and values take about 64 MB
at 1080p and 256 MB at 4K output; `auto` plans for them.

Against the `bf16` output (480×270 → 1080p, 241 frames), the difference is
53.8 dB PSNR on average (49.4 dB for the worst frame) and SSIM 0.9992, about
as large as the rounding differences between PyTorch 2.10 and 2.16. Against a
ground truth (a 624×360 clip downscaled to 156×90 and upscaled again), PSNR,
the temporal error and the amount of detail did not change.

## INT8 linear layers in Wan

`--wan-linear int8` does the same for the linear layers in Wan's 30
transformer blocks, which take about a quarter of a window at 1080p and 4K:

- Weights are quantized to INT8 once, at loading, with one scale per output
  channel; activations with one scale per token, by a Triton kernel that reads
  each row once.
- A Triton kernel multiplies with INT32 accumulation and applies both scales
  and the bias (and GELU, for the feed-forward's first layer) before writing
  BF16, so no INT32 product goes through memory. With 256 × 128 tiles it is as
  fast as cuBLAS's INT8 product alone (`torch._int_mm`), whose INT32 output
  would still need that second pass: 2.2–2.4× the BF16 linear layers,
  quantization included.
- Self-attention's Q, K and V, and cross-attention's K and V, are fused into
  one product each, so their input is quantized once.
- The LayerNorm and its modulation (shift and scale) before each layer are
  applied in the kernel that quantizes the result.
- The blocks' weights take 4.6 instead of 9.2 GiB. Streamed blocks pack their
  INT8 weights, FP32 scales and BF16 parameters into one page-locked buffer.

Interleaved runs (80 frames, window medians over 3 rounds, libx264):

| Output | Default | `--wan-linear int8` | with `--flash-attention int8` too | GPU peak (`int8`) |
|---|---|---|---|---|
| 1920×1080 | 0.974 s | 0.826 s (−15%) | 0.700 s (−28%) | 10.3 instead of 14.8 GB |
| 3840×2160 | 3.87 s | 3.30 s (−15%) | 2.83 s (−27%) | the same (15.7 GB) |

At 4K output `auto` still streams the weights of all 30 blocks, but one more
block's KV cache stays on the GPU, and the page-locked memory falls from 11.0
to 6.1 GiB.

Against the `bf16` output (480×270 → 1080p, 241 frames), the difference is
50.1 dB PSNR on average (41.5 dB for the worst frame) and SSIM 0.9981; with
`--flash-attention int8` too, 49.3 dB (41.5 dB) and SSIM 0.9980. Against the
ground truth test above, PSNR fell by 0.005 dB and the temporal error rose
by 0.008 (of 7.51), with or without `--flash-attention int8`; the amount of
detail rose by 0.1%.

## INT8 linear layers in Flash

`--flash-linear int8` uses the same kernels for the linear layers in Flash's
10 transformer blocks, which run on every frame. Flash's layers are narrow
(512 wide), so the work around the products matters as much, and it is fused:

- The RMSNorm before the attention and before the feed-forward is applied in
  the kernel that quantizes its output, so the normalized BF16 tensor is never
  written.
- The query, key and value are one product (512 → 768).
- SwiGLU (`silu(gate) × up`) and the quantization for the feed-forward's second
  layer happen in the first product's epilogue (since 2026-12-24; before, in a kernel
  of their own): the rows of gate and up alternate in the weight, so one program has
  both. Each token gets a scale per 128 hidden columns, which is also a little more
  accurate. The feed-forward takes 34% less time at 1080p, 27% at 4K. In Wan, whose
  hidden layer is 14,336 wide, the same change is slower.
- The attention output is quantized in place from the kernel's [heads, tokens,
  64] layout (no transposed copy), and both residual additions happen in the
  products' epilogues.
- The quantization kernel handles several rows per program (16 for 512-wide
  rows); the products use 128 × 128 × 64 tiles for K = 512.

The per-window condition encoding keeps BF16 projections for the condition
keys and values. The INT8 weights take about 30 MB.

Interleaved runs (80 frames, window medians over 3 rounds, libx264), before
Wan's RoPE, LayerNorms and modulation were fused. With those, the default takes
0.93 s and 3.65 s and all three `int8` options 0.59–0.62 s (−34 to −37%; 1080p
times vary by about 5% between sessions) and 2.13 s (−42%):

| Output | Default | `--flash-linear int8` | `--flash-attention int8 --wan-linear int8` | all three `int8` |
|---|---|---|---|---|
| 1920×1080 | 0.976 s | 0.874 s (−10%) | 0.696 s (−29%) | 0.641 s (−34%) |
| 3840×2160 | 3.88 s | 3.50 s (−10%) | 2.83 s (−27%) | 2.44 s (−37%) |

Against the `bf16` output (480×270 → 1080p, 241 frames), the difference is
51.6 dB PSNR on average (48.2 dB for the worst frame) and SSIM 0.9986; with
all three `int8` options, 48.2 dB (41.2 dB) and SSIM 0.9975. Against the
ground truth test, PSNR fell by 0.009 dB and the temporal error rose by 0.015
(all three: 0.011 dB and 0.022, of 7.51); the amount of detail rose by 0.3%
(all three: 0.4%).

## INT8 spatial attention in Wan

`--wan-attention int8` computes Wan's windowed self-attention (22 × 40 tokens
in 4 reference frames) like Flash's INT8 attention: INT8 queries and keys with
one scale per token, FP16 probabilities and values.

- The rotary embedding and the quantization are one kernel, which also writes
  the tokens of a head next to each other.
- The KV cache keeps the values in FP16, so they are converted once per
  reference frame. Its size is the same.
- Subtracting the mean key, as for Flash, did not reduce the error here.
- The attention kernel is 2.15× as fast as the BF16 one at 1080p and 4K.

Interleaved runs (80 frames, window medians, 3 rounds at 1080p and 2 at 4K,
libx264):

| Output | Default | `--wan-attention int8` | the other three `int8` | all four |
|---|---|---|---|---|
| 1920×1080 | 0.927 s | 0.876 s (−6%) | 0.619 s (−33%) | 0.575 s (−38%) |
| 3840×2160 | 3.65 s | 3.45–3.57 s (−2 to −5%) | 2.12 s (−42%) | 1.95 s (−47%) |

Against the `bf16` output the difference is 54.4 dB PSNR (49.6 dB for the
worst frame) and SSIM 0.9992; with all four `int8` options 48.2 dB (40.8 dB)
and SSIM 0.9974. On the ground truth test it changed nothing on its own; all
four lower PSNR by 0.011 dB and raise the temporal error by 0.017 (of 7.51).

The kernels are compiled per frame size on first use and cached. With an empty
cache, the first window took 29 s with all four options (13 s with none), and
the next two about 2 s, at 1080p.

## Flash frames as a CUDA graph

With the `int8` options the GPU finishes Flash's kernels at 1080p faster than
Python launches them: a 128×72 input, with almost no work for the GPU, still
took 0.43–0.49 s per window. After the first frame of a window every frame
launches the same kernels on the same shapes, so with `--flash-attention int8`
one frame (LR encoder, 10 blocks and pixel head) is recorded as a CUDA graph
and replayed with one call (`refvsr_inference/models/flash/_frame_graph.py`).

- The kernels are the same, so the output is bit-identical (FFV1 frame hashes
  with `--flash-attention int8` alone, with two and with all four options, and
  at 1080p and 1440p output).
- The graph works on fixed buffers. A new window's condition KV is written
  over the recorded one, and the previous frame's KV stays in place.
- It is used up to 16,384 Flash tokens per frame (about 1440p output). Above
  that the GPU is the limit and the graph would only hold memory.
- `--flash-attention-range tile` does not use it: its own kernels are few enough
  (see [Shared attention range](#shared-attention-range)).

Interleaved runs with all four `int8` options (76 frames, window medians, 3
rounds for libx264 and 2 for NVENC):

| Output | Codec | Without the graph | With it |
|---|---|---|---|
| 1280×720 | libx264 | 0.502 s | 0.308 s (−39%) |
| 1920×1080 | libx264 | 0.581 s | 0.508 s (−13%) |
| 1920×1080 | hevc_nvenc | 0.565 s | 0.537 s (−5%) |

At 1440p output the window time did not change (0.89 s, one run). The GPU peak
rises by about 0.1 GB, which `auto` takes into account.

## Smaller attention range in Flash

Flash's local attention is the largest part of the GPU time (45–49% of the
kernels with all four `int8` options). `--flash-attention-range` lowers the
number of keys per query from the trained windows:

| | Keyframes | Video frames | Attention kernel (INT8, 1080p / 4K) |
|---|---|---|---|
| `full` | 48×48 | 24×24 | 1.45 / 5.3 ms |
| `medium` | 24×24 | 16×16 | 0.62 / 2.2 ms (0.80 / 2.8 ms before 2026-12-24) |
| `narrow` | 16×16 | 16×16 | 0.49 / 1.7 ms |

The kernel reads the columns each window needs, rounded up to a power of two (INT8:
to a multiple of 8, since 2026-12-24); with the trained windows that is the same as
before (bit-identical). The times below are from before that change.

Interleaved runs (80 frames, window medians, 3 rounds for libx264 at 1080p, 2
for NVENC and 4K, 1 for `bf16`):

| Output | Options | `full` | `medium` | `narrow` |
|---|---|---|---|---|
| 1080p libx264 | all four `int8` | 0.503 s | 0.453 s (−10%) | 0.450 s (−11%) |
| 1080p hevc_nvenc | all four `int8` | 0.540 s | 0.438 s (−19%) | 0.390 s (−28%) |
| 4K libx264 | all four `int8` | 1.951 s | 1.550 s (−21%) | 1.464 s (−25%) |
| 1080p libx264 | `bf16` | 0.931 s | 0.758 s (−19%) | 0.754 s (−19%) |

With libx264 at 1080p the GPU is no longer the only limit, so the two ranges
are close.

Quality against `full` (all four `int8` options), on five 1080p clips of 61
frames downscaled to 480×270, with the original as ground truth. They include a
fast bike ride and an aerial shot at three times its speed:

| `--window-size` | Range | PSNR against `full` | Ground truth PSNR | Temporal error | Detail |
|---|---|---|---|---|---|
| 16 | `medium` | 42.6–48.5 dB | −0.06 dB | +0.7% | −0.1% (worst clip −0.9%) |
| 16 | `narrow` | 40.7–48.0 dB | +0.09 dB | −1.2% | −1.7% (−3.4%) |
| 24 | `medium` | 41.6–48.1 dB | −0.06 dB | +0.7% | −0.4% (−1.9%) |
| 32 | `narrow` | 39.7–47.6 dB | +0.08 dB | −0.8% | −2.3% (−5.5%) |

The worst clip is the aerial shot, where the motion from the keyframes exceeds
the narrow range: its most different frames look slightly softer. In the other
clips the differences are hard to see. A smaller range for the keyframes than
16×16 lowered the worst frame to 34 dB, so it is not offered.

## Shared attention range

A program of the attention kernels computes a tile of neighboring queries. With one
window per query it reads the union of their windows and masks most of it: `medium`
reads 31×40 keyframe tokens for the 24×24 a query uses. With the `tile` ranges all
queries of a tile of 8×16 tokens read the same tokens:

| | It reads | A query sees | Kernel at 1080p / 4K | With one window per query |
|---|---|---|---|---|
| Flash, each keyframe | 384–768 tokens | all of them | 0.16 / 0.64 ms in all | `medium` 0.63 / 2.2, `narrow` 0.47 / 1.6 ms |
| Flash, each video frame | 128–768 tokens | those in its trained 24 columns | | |
| Wan, 4 keyframes | 1792, 1152, 640 and 640 tokens | those in its trained 22×40 window | 0.5 / 1.8 ms | 1.41 / 5.2 ms |

- **Every layer of Flash has an area of its own** (since 2027-01-02; before, all had 24×32
  tokens of a keyframe and 16×24 of a video frame). They need very different ones: the second
  and the third hardly use the previous frame, and the third gains the most from more of the
  current one. Each area was made smaller where that changed the output the least, and larger where
  it brought it closest to that of the trained windows: 20% fewer tokens in all, and a closer
  output. In the last two layers smaller keyframe areas did not change the PSNR, but
  cost 1 to 2% of the detail; they kept theirs.
- In Flash every second layer moves the tiles by half their size, so that their edges
  do not add up in the output. In Wan that made no clear difference.
- **Wan reads all that its queries' windows have in the current keyframe**, and only the nearest
  tokens in the earlier ones, which get little weight (since 2027-01-02; before, 24×48 in all
  four). Its latents are 26 dB from those of the default now, and were 24; reading everything
  in the earlier ones too would make that 28 to 29 dB for 6 to 8% more time.
- `--flash-overlap reuse` skips the overlap frame altogether: the new window takes over
  the video keys and values of the last one. They were computed from the same frame,
  with the last window's keyframes.

Both ranges run in CUDA C kernels written for them (`refvsr_inference/kernels`, started by
`refvsr_inference/models/flash/_frame_kernels.py`, `refvsr_inference/models/wan/_tile_kernels.py`
and `refvsr_inference/models/wan/_fused_blocks.py`) instead of Triton ones:

- **Compiled for the GPU at the first run**, with the NVRTC library that PyTorch installs,
  and kept in Triton's cache. That takes one second. The kernels need an RTX 30 series GPU or
  later (compute capability 8.0).
- **The processors do not wait for each other:** a block stays on each and takes one tile
  after another, the most work first, and the next keys and values, or the next piece of the
  weights, arrive while its warps work on the present ones.
- **Flash is INT8 from end to end:** the ten layers, also for the keyframes, and the pixel head
  up to the finished 8/16-bit RGB. Normalization, rotary embedding, quantization, SwiGLU and
  residuals are part of the products' kernels, and from one kernel to the next the tokens
  stay in the order in which the registers hold them. What a layer remembers of a frame
  is INT8 too, and is not rotated again: for the next frame the queries turn back instead.
  Only the convolutions of its two encoders are PyTorch's.
- **What stands between two of Wan's layers is part of their products** (since 2027-01-02):
  LayerNorm, modulation, gate, residual and the quantization for the next layer happen in
  the registers of the product before or after them, and only the hidden state and INT8 rows
  go through the GPU's memory. What is the same for every frame is in the weights: the
  modulation, as Wan runs at a single timestep, and the prompt. The cross-attention multiplies
  its weights straight by the prompt's values times the output layer's weights, and one of the
  prompt's 512 tokens stands for the 450 that are padding. A Hadamard transform of each 8
  channels before the quantization spreads the largest values. A keyframe takes 83 ms at
  1080p and 332 ms at 4K, instead of 98 and 384 ms before, and 136 ms at 1080p with the two
  `int8` options alone.
- **Wan's KV cache is INT8,** half the size: at 4K 5.6 instead of 11.2 GiB for all blocks. So
  much less of Wan has to stay in CPU memory: with NVENC at 4K 2.5 GiB, or 3.5 GiB when other
  programs use 2 GiB of GPU memory, instead of 14 and 15 GiB without options.

GPU time of a window of 15 frames, in ms (av1_nvenc; "before" is the version of 2026-12-31, with
the same options):

| | 1080p before | after | 4K before | after |
|---|---|---|---|---|
| Wan: INT8 products (after: with the work between them) | 73 | 62 | 276 | 244 |
| Wan: attention | 20 | 16 | 72 | 55 |
| Flash: INT8 products | 40 | 42 | 149 | 149 |
| Flash: attention | 33 | 25 | 126 | 102 |
| The rest: between the products, convolutions | 23 | 16 | 90 | 58 |
| NVENC's own kernels (not in every window) | 8 | 8 | 56 | 22 |
| Copies (Wan's weights and KV caches, frames) | 12 | 11 | 220 | 179 |
| Total (copies and kernels overlap) | 208 | 180 | 989 | 808 |
| The window | 203 | 173 | 740 | 627 |

Time per frame after the first window, medians of runs in turns (960×540 input, 140 frames, 2
rounds) with the four `int8` options, both `tile` ranges and `--flash-overlap reuse`. av1_nvenc ran
with `p7`, `uhq` and CQ 20; the GPU peak is the whole GPU's, with 1.2 GiB used by other programs:

| `--window-size` | Output | 2026-12-24 | 2026-12-31 | 2027-01-02 | GPU peak |
|---|---|---|---|---|---|
| 16 | 1920×1080 | | 13.4 ms | 11.6 ms | 8.5 GiB |
| 16 | 3840×2160 | | 48.8 ms | 43.5 ms | 12.0 GiB |
| 24 | 1920×1080 | 17.2 ms | 10.8 ms | 10.1 ms | 8.5 GiB |
| 24 | 3840×2160 | 65.8 ms | 39.5 ms | 38.0 ms | 11.9 GiB |

With hevc_nvenc (`p7`, `uhq`, CQ 16) and `--window-size 16` a frame takes 11.4 ms at 1080p and 43.3 ms
at 4K. Without options it takes 61.7 ms at 1080p and 239 ms at 4K, with the four `int8` options alone
31.9 and 125 ms.

With `--window-size 24` the encoder is the limit: with these settings av1_nvenc alone takes 9.5 ms at
1080p and 36 to 38 ms at 4K. Two NVENC sessions that take turns every 60 frames brought 4% at
1080p and 7% at 4K there, and next to nothing with the default window, for up to 2.2 GiB more GPU
memory, so there is only one. libx264 is always the limit: with `slow`, CRF 16 and tune `film` a frame takes
48 ms at 1080p, as long as libx264 takes for it alone.

### Quality

Seven 1080p clips (Xiph: pedestrian_area, sunflower, tractor, old_town_cross, park_joy,
station2, and park_joy at three times its speed; 38 or 60 frames), downscaled to 480×270, with
the original as ground truth. With `--window-size 16`, the default, Wan makes its reference
frames from the same input frames as without any option, so the output keeps the details of the
default one; a larger window makes others. All against the default output:

| Options | PSNR (worst frame) | Ground truth PSNR (worst clip) | Temporal error | Detail (worst clip) |
|---|---|---|---|---|
| four `int8`, both `tile`, `reuse` | 46.0 dB (39.5) | +0.03 dB (−0.14) | +0.5% | −0.1% (−1.2%) |
| the same, 2026-12-31 | 44.6 dB (38.2) | −0.02 dB (−0.18) | +1.0% | −0.3% (−1.7%) |
| + `--window-size 24` | 35.6 dB (26.3) | +0.03 dB (−0.22) | −0.8% | −1.4% (−5.3%) |

On two of the clips (park_joy at three times its speed, old_town_cross) the PSNR against the
default output is 44.8 and 42.7 dB in the first row, 46.5 and 43.5 dB with the four `int8` options
alone, and 49.8 and 46.9 dB with `--dtype fp16` alone: changing only the 16-bit format already makes
about half of the squared difference of INT8. With the 2× model it is 44.6 and 42.3 dB, and the
ground truth PSNR 0.12 and 0.18 dB above that without options.

No tile pattern is visible in the output; in the difference from the default output, averaged over
time and raised 12 times, the edges of the tiles show faintly.

Smaller windows for Wan (18×32, 14×24) were tried and dropped: 0.5 and 0.8 dB less against the
ground truth.

## Other changes that affect speed or memory

| Change | Effect |
|---|---|
| Encoding on its own thread (color conversion, encoding, muxing) | 4K libx264 window 13–16 s → 4.9 s, 1080p 1.45 → 1.2 s (PyTorch 2.10) |
| libx264 on all CPU threads instead of one | part of the above |
| `expandable_segments` by default (PyTorch 2.16) | Reserved but unused GPU memory at 4K 1.43 → 0.66 GiB, at 1080p 0.45 → 0.19 GiB; at 4K two more KV caches stay on the GPU and the window goes 4.9 → 4.6 s |
| Streaming time embedding broadcast instead of expanded to every token | 574 MiB less at 4K; same values |

## PyTorch 2.10 → 2.16

The output differs from the original's PyTorch 2.10 environment by rounding
only: about 60 dB PSNR on average (52–55 dB at worst) on 10-bit FFV1 output.
The difference comes from PyTorch's own kernels: with diffusers 0.37.1 instead
of 0.43.0, which Wan still used then, the output was bit-identical, as are the
scheduler's values, the noise and PyAV 19's decoding. CUDA 13.2 and 13.5 builds
of PyTorch 2.16 give bit-identical output.

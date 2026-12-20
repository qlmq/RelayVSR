# Speed and memory

[← README](../README.md) · [Installation](installation.md) · [Command line](usage.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

Measured on Windows 11 with an RTX 4070 Ti Super (16 GB), 80 frames,
`--window-size 16` and bf16, unless noted. "Window" is the time for one window
of 15 frames after the first; "GPU peak" is the whole GPU's memory use as
`nvidia-smi` reports it (other programs included, about 0.8 GB here).

## Results

| Input → output | Codec | Wan in CPU memory | Window | Per frame | GPU peak |
|---|---|---|---|---|---|
| 480×270 → 1920×1080 | libx264 | none | 1.05 s | 0.070 s | 14.8 GB |
| 480×270 → 1920×1080 | hevc_nvenc | none | 1.08 s | 0.072 s | 15.5 GB |
| 480×270 → 1920×1080 | ffv1 | weights and KV of all 30 blocks (by hand) | 1.12 s | 0.075 s | 3.4 GB |
| 960×540 → 3840×2160 | libx264 | weights of 30 blocks, KV of 5 (11.0 GiB) | 4.20 s | 0.28 s | 15.4 GB |
| 960×540 → 3840×2160 | hevc_nvenc | weights of 30 blocks, KV of 11 (13.3 GiB) | 4.29 s | 0.29 s | 15.4 GB |

The plans are the ones `auto` chose, except where noted. The first window
takes longer: it has 16 frames, includes warm-up, and on the first run Triton
also compiles its kernels.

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
+ resident blocks' weights                   0.305 GiB each
+ resident blocks' KV caches                 tokens per frame × 49,152 bytes each
+ two weight slots (if any block streams)    2 × 0.305 GiB
+ two KV slots (if any KV cache streams)
+ working memory                             0.19 GiB + 2.386e-4 GiB × tokens per frame
```

with tokens per frame = ⌈height / 8⌉ × ⌈width / 8⌉ of the input (bf16; FP32
doubles the working memory). It matched measured peaks within 0.05 GiB. The
plan must fit in the free GPU memory minus

- 0.8 GiB for what the estimate does not see (cuBLAS workspaces, kernels, other
  programs growing a little; a plan that left 0.5 GB free ran 9% slower),
- the allocator's fragmentation: 0.3 × working memory with
  `expandable_segments` (the default), 0.7 × without,
- NVENC's memory with an NVENC codec: 0.25 GiB + 0.25 GiB per output megapixel.

`auto` looks for the fewest streamed KV caches first and then for the fewest
streamed blocks (a KV cache can only be streamed with its block's weights).

## Where the time goes

A window spends about 0.43 s in Wan (one reference frame) and 15 × 40 ms in
Flash at 1080p, and 1.6–1.8 s in Wan and 15 × 148 ms in Flash at 4K. In
Flash, 60% of the time is the local attention kernel and
most of the rest matrix multiplications; those are left as they are, because a
different algorithm or block shape would change the rounding of the sums.

## Speed-ups with bit-identical output

Each change below was checked to give frame-for-frame identical FFV1 output
(8-bit and 10-bit, 1080p and 4K). Interleaved runs of 80 frames, window
medians over 3 rounds:

| Version | 1080p window | 4K window |
|---|---|---|
| Before these changes | 1.227 s | 4.828 s |
| + input decoded ahead, output copied asynchronously, attention border skip | 1.090 s (−11%) | 4.470 s (−7%) |
| + condition keys rotated once, KV planes not concatenated | 1.073 s | 4.304 s |
| + fused RoPE kernel | 1.043 s (−15% in all) | 4.166 s (−14% in all) |

- **Input decoded ahead:** a thread decodes up to 8 frames ahead into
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
- **Fused RoPE kernel:** one Triton kernel instead of about 8 PyTorch kernels,
  rounding each product and sum exactly as the eager code does, and writing a
  contiguous result (4.6–6× faster than eager RoPE plus the copy).
- Changing the attention kernel's `num_warps` / `num_stages` also gives
  identical output, but the current setting (4 / 2) was already the fastest.

The GPU memory peak is unchanged; the page-locked output buffers take 6
frames of host memory (150 MB at 4K, 300 MB for 10-bit).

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
of 0.43.0 the output is bit-identical, as are the scheduler's values, the
noise and PyAV 19's decoding. CUDA 13.2 and 13.5 builds of PyTorch 2.16 give
bit-identical output.

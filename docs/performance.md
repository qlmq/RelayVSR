# Speed and memory

[← README](../README.md) · [Installation](installation.md) · [Command line](usage.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

Measured on Windows 11 with an RTX 4070 Ti Super (16 GB), 80 frames,
`--window-size 16` and bf16, unless noted. "Window" is the time for one window
of 15 frames after the first; "GPU peak" is the whole GPU's memory use as
`nvidia-smi` reports it (other programs included, about 0.8 GB here).

## Results

| Input → output | Codec | Wan in CPU memory | Window | Per frame | GPU peak |
|---|---|---|---|---|---|
| 480×270 → 1920×1080 | libx264 | none | 1.2 s | 0.08 s | 14.5 GB |
| 480×270 → 1920×1080 | hevc_nvenc | none | 1.2 s | 0.08 s | 15.2 GB |
| 480×270 → 1920×1080 | ffv1 | weights and KV of all 30 blocks (by hand) | 1.3 s | 0.09 s | 3.2 GB |
| 960×540 → 3840×2160 | libx264 | weights of 30 blocks, KV of 5 (11.0 GiB) | 4.6 s | 0.31 s | 15.2 GB |
| 960×540 → 3840×2160 | hevc_nvenc | weights of 30 blocks, KV of 11 (13.3 GiB) | 5.0 s | 0.33 s | 15.0 GB |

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

The copies mostly overlap with computation. At 1080p, streaming the weights
and KV caches of all 30 blocks makes a window about 6% slower (1.29 instead of
1.22 s on average) and lowers the GPU peak from 14.5 to 3.2 GB. At 4K, with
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

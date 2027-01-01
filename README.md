<div align="center">

<h1>RelayVSR — 4K on a 16 GB GPU</h1>

<p>An unofficial fork of
<a href="https://github.com/kopperx/RelayVSR">RelayVSR</a>
for 4× and 2× video super-resolution up to 4K output on a consumer GPU, on Windows and Linux.</p>

<p>
  <a href="docs/installation.md">Installation</a> ·
  <a href="docs/usage.md">Command line</a> ·
  <a href="docs/performance.md">Speed and memory</a> ·
  <a href="docs/README_ORIGINAL.md">Original README</a>
</p>

</div>

## Overview

[RelayVSR](https://kopperx.github.io/RelayVSR/)
([paper](https://arxiv.org/abs/2609.37850),
[models](https://huggingface.co/kopper/RelayVSR)) by Xijun Wang, Xin Li,
Zirui Lang, Suhang Yao, Haoran Li and Zhibo Chen performs collaborative
streaming 4× video super-resolution: a large Wan model generates sparse
reference frames and a compact decoder (Flash) produces every frame from them.
At 960×540 → 3840×2160 Wan alone needs more than 20 GiB of GPU memory
(9.2 GiB of weights and 11.2 GiB of KV cache), so the original runs out of
memory on 16 GB already at 624×360 input. This fork runs it on a
16 GB GPU and adds:

- **4K on 16 GB:** Wan's transformer blocks, and if needed their KV caches,
  stay in page-locked CPU memory and are copied to the GPU block by block while
  the previous block runs. How many is chosen from the free GPU memory before
  the models load; the output is bit-identical to keeping everything on the GPU.
- **Faster, same output:** input decoded ahead, output copied off the GPU
  asynchronously, and leaner attention and RoPE kernels: about 19% faster at
  1080p and 18% at 4K, with bit-identical output. The weights go straight from the
  file to the GPU: a run starts 3 to 9 seconds sooner and does not need 10 GB of RAM
  to load them.
- **Any input to 1080p or 4K:** `--height 1080` or `--height 2160` makes exactly
  that height from any input size, with the right width for non-square pixels
  (DVD), and picks the 4× or the 2× model by itself.
- **2× as well as 4×:** the 2× model that LightX2V trained from RelayVSR
  ([RelayVSR_X2](https://huggingface.co/lightx2v/RelayVSR_X2)), for example
  1920×1080 → 3840×2160. Every option works with both.
- **Optional INT8:** `--flash-attention int8`, `--wan-attention int8`,
  `--flash-linear int8` and `--wan-linear int8` run the attention and the
  linear layers of both models on INT8 tensor cores: windows about 45% faster
  at 1080p and 47% at 4K together, and Wan's weights take half the memory,
  while the output changes slightly (about 48 dB PSNR against the default).
- **Optional shared attention range:** with INT8, `--flash-attention-range tile`,
  `--wan-attention-range tile` and `--flash-overlap reuse` let neighboring tokens
  share the area they attend to, and run both transformers in CUDA C kernels written for
  it: the same detail (46 dB PSNR against the default) in a fifth of the time, with half
  the KV cache. With NVENC on an RTX 4070 Ti Super, 1080p takes 11.6 ms (86 fps) and 4K
  43.5 ms (23 fps) per frame, and 10 ms (99 fps) and 38 ms (26 fps) with
  `--window-size 24`, where the encoder is the limit.
  (`medium` and `narrow` are smaller ranges per token; they also work without INT8.)
- **Correct colors:** the input is converted with its own YUV matrix, range and
  chroma siting, and the output is written as tagged BT.709 (the original used
  BT.601 for everything and wrote no tags, which shifted hues in HD players).
- **Encoding:** libx264 with the original's settings by default; libx265, SVT-AV1,
  NVENC HEVC / H.264 / AV1 and lossless FFV1, 10-bit output, `.mp4` / `.mov` / `.mkv`,
  tunes and extra encoder parameters.
  Encoding runs on its own thread, next to the GPU work.
- **For front ends:** a progress line per window, and with `--progress-json`
  machine-readable events and cancellation through stdin.
- **Windows:** `uv.lock` covers Windows (with `triton-windows`) as well as
  Linux; PyTorch 2.16 with CUDA 13.2.

## Requirements

- Windows 11 (developed and measured there) or Linux, as in the original
- NVIDIA GPU with 16 GB of VRAM for 4K output (1080p output fits almost
  entirely on the GPU) and a driver that supports CUDA 13.2. The `tile` attention
  ranges need an RTX 30 series GPU or later
- 32 GB of RAM or more for 4K output (about 15 GiB of it page-locked), and on
  Windows about 32 GiB of free virtual memory (RAM + page file); with all the INT8 and
  `tile` options about 20 GiB (22 GiB with NVENC)
- [uv](https://docs.astral.sh/uv/) and Python 3.11–3.13

See [Installation](docs/installation.md) for details.

## Quick start

1. Create the environment (`.venv` in the repository root):

   ```bash
   uv sync --locked --extra cu132
   ```

2. Download the checkpoints into `weights/`: the original 4× model, and
   LightX2V's 2× model for enlargements below 4× (about 10 GB each):

   ```bash
   uvx hf download kopper/RelayVSR flash.safetensors wan.safetensors --local-dir weights
   uvx hf download lightx2v/RelayVSR_X2 flash_x2.safetensors wan_x2.safetensors --local-dir weights
   ```

3. Activate the environment (`.venv\Scripts\activate` on Windows,
   `source .venv/bin/activate` on Linux) and upscale a video
   to 4K:

   ```bash
   python inference.py --input input.mp4 --height 2160 --output output_4k.mp4
   ```

   Without `--height` the output is exactly 4× the input, as in the original. For HEVC
   10-bit with the GPU's encoder, add `--video-codec hevc_nvenc`.

## Documentation

- [Installation](docs/installation.md): uv on Windows and Linux, model files,
  memory requirements
- [Command line](docs/usage.md): every option, colors, encoding, memory
  planning, progress and cancellation
- [Speed and memory](docs/performance.md): how block streaming works, with
  measurements
- [Original README](docs/README_ORIGINAL.md): the original RelayVSR
  documentation (method overview, demo, citation)

## License and citation

This fork is distributed under the same Apache License 2.0 as the original
RelayVSR (see [LICENSE](LICENSE)). The original copyright notices are kept, and
every original file changed here starts with a `Modified in this fork` comment;
files added here start with `Added in this fork`. This is an unofficial fork,
not affiliated with or endorsed by the RelayVSR authors.

If you use RelayVSR in research, please cite the original paper (see
[Citation](docs/README_ORIGINAL.md#citation)). Acknowledgments of the original:
[Diffusers](https://github.com/huggingface/diffusers),
[Wan](https://github.com/Wan-Video/Wan2.2) and
[FlashVSR](https://github.com/OpenImagingLab/FlashVSR). The 2× model is by
[LightX2V](https://github.com/ModelTC/LightX2V) (Apache License 2.0).

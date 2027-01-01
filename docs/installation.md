# Installation

[← README](../README.md) · [Installation](installation.md) · [Command line](usage.md) · [Speed and memory](performance.md) · [Original README](README_ORIGINAL.md)

## Requirements

- Windows 11 (developed and measured there) or Linux. The lock file covers
  both; this fork has not been run on Linux.
- NVIDIA GPU with CUDA and a driver that supports CUDA 13.2 (`nvidia-smi`
  shows "CUDA Version" 13.2 or higher).
  - 1080p output keeps both models on a 16 GB GPU, except a few of Wan's
    blocks to leave 2 GiB for other programs.
  - 4K output fits in 16 GB by keeping parts of Wan in CPU
    memory (see [Memory planning](usage.md#memory-planning)). Smaller GPUs
    work the same way, down to about 4 GB of free memory at 1080p.
- RAM: 16 GB is enough for 1080p. For 4K, 32 GB or more: about 15 GiB of
  page-locked memory while processing (more when other programs use the GPU).
  Loading needs no more than that: the weights go from the file to the GPU in small
  pieces. On Windows, also free virtual memory (RAM + page file): about 21 GiB for
  1080p and 32 GiB for 4K, 1–2 GiB more with NVENC. With all the `int8` and `tile`
  options 4K needs less: about 20 GiB (22 GiB with NVENC), 1 to 4 GiB of it page-locked.
- Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

## Install with uv

```bash
uv sync --locked --extra cu132
```

This creates `.venv` in the repository root with exactly the versions in
`uv.lock`:

- PyTorch 2.16 `+cu132` from the PyTorch package index (the original used
  PyTorch 2.10 with `--extra cu128`, which PyTorch 2.16 no longer offers).
- Triton 3.9: `triton` on Linux, `triton-windows` on Windows. RelayVSR's
  spatial attention kernels need it on CUDA. The kernels of the `tile` attention
  ranges are CUDA C, compiled at the first run by the NVRTC library that comes with
  PyTorch: no compiler is needed, but an RTX 30 series GPU or later.
- PyAV 19 (PyAV 18 on Python 3.11), and the rest of the dependencies in
  `pyproject.toml`. The original's diffusers and accelerate are no longer needed;
  in an older environment the same command removes them.

Activate it before running `inference.py`:

```bash
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux
```

Do not use `uv run` without `--extra cu132`: it syncs the environment first and,
without the extra, would replace the CUDA build of PyTorch with the CPU one.

PyAV's wheels include FFmpeg with libx264, libx265, SVT-AV1, FFV1 and the
NVENC encoders, so no separate FFmpeg is needed. NVENC needs an NVIDIA GPU with the
encoder (AV1 from the RTX 40 series on).

## Model files

Download the two checkpoints from
[Hugging Face](https://huggingface.co/kopper/RelayVSR) into `weights/`:

```bash
uvx hf download kopper/RelayVSR flash.safetensors wan.safetensors --local-dir weights
```

`inference.py` looks for `weights/wan.safetensors` and
`weights/flash.safetensors` next to itself; `--wan-checkpoint` and
`--flash-checkpoint` override them.

For outputs below 4× the input (`--height`, or `--model-scale 2`), also download the
[2× checkpoints](https://huggingface.co/lightx2v/RelayVSR_X2) (about 10 GB;
trained by LightX2V, not by the RelayVSR authors; Apache License 2.0), which are used as
`weights/wan_x2.safetensors` and `weights/flash_x2.safetensors`:

```bash
uvx hf download lightx2v/RelayVSR_X2 flash_x2.safetensors wan_x2.safetensors --local-dir weights
```

The two checkpoints of a scale go together; mixing them is an error. Of
[ComfyUI's versions](https://huggingface.co/Comfy-Org/RelayVSR), the
`relayvsr_flash_vae_*_fp32` files are the same files as `flash.safetensors` and
`flash_x2.safetensors`, but the `relayvsr_*_int8_convrot` ones are in ComfyUI's
own INT8 format and are not supported (`--wan-linear int8` quantizes the
original checkpoints while loading).

## Check the installation

```bash
python inference.py --output demo_x4.mp4 --max-frames 32
```

This upscales the first 32 frames of the bundled `assets/demo/input.mp4`
(624×360 → 2496×1440, which does not fit on a 16 GB GPU without this fork's
block streaming; the `Memory:` line shows what was moved to CPU memory). The
first run compiles Triton kernels, which makes the first window about 10
seconds slower; the kernels are cached for later runs.

## Environment variables

`inference.py` sets two variables unless they are already set:

| Variable | Value set | Why |
|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Less memory reserved but unused by PyTorch's allocator (at 4K 0.66 instead of 1.43 GiB). The output is the same. |
| `TRITON_DEFAULT_FP_FUSION` | `1` | Triton 3.9 fuses multiply-adds by default but warns that 3.10 will not; keeping it on keeps the output the same across Triton versions. |

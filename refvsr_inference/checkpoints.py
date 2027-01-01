# Modified in this fork (2026-12-20): Wan blocks (and their KV caches) can stay in
# pinned CPU memory and be streamed to the GPU (runtime.offload.BlockStreamer), and
# wan_memory_profile() reads the sizes used to plan that from the checkpoint headers
# (2026-12-21: also the Flash variant). 2026-12-21: optional INT8 linear layers in
# Wan's blocks (wan_linear="int8"), and Flash's size. The 2x checkpoints
# (relayvsr-*-x2-v1), and wan_scale() / flash_scale(). 2026-12-31: the cached frames
# in wan_memory_profile(). 2027-01-02: the weights go straight from the file to the GPU,
# and are not made with random numbers first (without accelerate); Wan's blocks for the
# tile attention (wan_fused_for).
"""Load separate Wan and Flash safetensors checkpoints."""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import torch
from safetensors import safe_open
from torch.nn import init
from torch.overrides import TorchFunctionMode

from .models.flash.model import FlashVSRConditionNet
from .models.wan._fused_blocks import block_bytes as fused_block_bytes
from .models.wan.transformer import WanTransformer3DModel
from .runtime.offload import BlockStreamer


# "format" metadata -> scale, of the original 4x checkpoints (kopper/RelayVSR)
# and LightX2V's 2x ones (lightx2v/RelayVSR_X2).
WAN_FORMATS = {"refvsr-wan-v1": 4, "relayvsr-wan-x2-v1": 2}
FLASH_FORMATS = {"refvsr-flash-v1": 4, "relayvsr-flash-x2-v1": 2}


class Uninitialized(TorchFunctionMode):
    """Layers made with this do not start with random numbers, for those that a checkpoint
    replaces anyway: on the meta device that would import SymPy."""

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function in (init.kaiming_uniform_, init.uniform_, init.normal_):
            return kwargs["tensor"]
        if function is torch.randn:
            function = torch.empty
        return function(*args, **(kwargs or {}))


def read_header(path):
    """(metadata, {name: dtype, shape and place of a tensor}, where the data begins) of a
    safetensors file."""
    with open(path, "rb") as file:
        size = int.from_bytes(file.read(8), "little")
        text = file.read(min(size, 100_000_000))  # the format's limit
    try:
        header = json.loads(text)
        return header.pop("__metadata__", {}), header, 8 + size
    except (AttributeError, ValueError):
        raise ValueError(f"Not a safetensors file: {path}") from None


def _read_config(path, formats, name):
    """(scale, architecture config, header) of a checkpoint."""
    metadata, header, _ = read_header(path)
    scale = formats.get(metadata.get("format"))
    if scale is None:
        raise ValueError(f"Expected a RelayVSR {name} safetensors checkpoint.")
    config = json.loads(metadata["config"])
    if config.setdefault("upscale_factor", scale) != scale:
        raise ValueError(f"The {name} checkpoint's format and upscale_factor disagree.")
    return scale, config, header


def wan_scale(path):
    """The upscaling factor (4 or 2) of a Wan checkpoint."""
    return _read_config(path, WAN_FORMATS, "Wan")[0]


def flash_scale(path):
    """The upscaling factor (4 or 2) of a Flash checkpoint."""
    return _read_config(path, FLASH_FORMATS, "Flash")[0]


def check_pair(wan_path, flash_path):
    """The scale of two checkpoints, which must agree."""
    wan, flash = wan_scale(wan_path), flash_scale(flash_path)
    if wan != flash:
        raise ValueError(
            f"The checkpoints do not go together: {wan_path} is {wan}x, {flash_path} is {flash}x."
        )
    return wan


_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
_PIECE, _THREADS = 8 << 20, 8  # bytes read at a time, by so many threads


def read_tensors(path, groups, device):
    """Yield {name: tensor on the GPU} for each of ``groups``, lists of names of tensors in a
    safetensors file. Threads read it in pieces, two groups ahead, and copy them to the GPU.
    (safetensors itself maps the file into memory: that was 3 times slower, and Windows
    wants to be able to commit twice the file's size for it.)"""
    _, header, begin = read_header(path)
    own = threading.local()

    def copy(target, offset, ready):
        """Fill ``target``, bytes on the GPU, from ``offset`` in the file on."""
        if not hasattr(own, "file"):
            own.file, own.stream = open(path, "rb", buffering=0), torch.cuda.Stream(device)
            own.host = torch.empty(_PIECE, dtype=torch.uint8, pin_memory=True)
        host, done = own.host[: len(target)], 0
        view = memoryview(host.numpy())
        own.file.seek(offset)
        while done < len(view):
            count = own.file.readinto(view[done:])
            if not count:
                raise ValueError(f"{path} is shorter than its header says.")
            done += count
        with torch.inference_mode(), torch.cuda.stream(own.stream):
            own.stream.wait_event(ready)
            target.copy_(host, non_blocking=True)
        own.stream.synchronize()

    def start(names):
        tensors = {
            name: torch.empty(
                header[name]["shape"], dtype=_DTYPES[header[name]["dtype"]], device=device
            )
            for name in names
        }
        # This memory may still be in use, by kernels started before it was freed.
        ready = torch.cuda.current_stream(device).record_event()
        copies = []
        for name, tensor in tensors.items():
            data = tensor.view(-1).view(torch.uint8)
            offset = begin + header[name]["data_offsets"][0]
            for at in range(0, len(data), _PIECE):
                copies.append(pool.submit(copy, data[at : at + _PIECE], offset + at, ready))
        return tensors, copies

    with ThreadPoolExecutor(_THREADS) as pool:
        waiting, groups = deque(), iter(groups)
        try:
            while True:
                waiting.extend(start(names) for names in islice(groups, 3 - len(waiting)))
                if not waiting:
                    return
                tensors, copies = waiting.popleft()
                for done in copies:
                    done.result()
                yield tensors
                del tensors
        finally:
            pool.shutdown(cancel_futures=True)


def _read_groups(path, groups, device):
    """read_tensors(), or safetensors' own reader for another device than CUDA."""
    if device.type == "cuda":
        yield from read_tensors(path, groups, device)
        return
    with safe_open(str(path), framework="pt", device="cpu") as file:
        for names in groups:
            yield {name: file.get_tensor(name).to(device) for name in names}


@torch.no_grad()
def load_checkpoints(
    wan_path, flash_path, *, device="cuda", dtype=torch.bfloat16, wan_streamed_blocks=0,
    wan_streamed_kv=0, wan_linear="bf16", wan_fused_for=None,
):
    """Wan includes its prompt; both files include their architecture metadata.

    ``wan_streamed_blocks``: how many of Wan's transformer blocks (the last
    ones) stay in pinned CPU memory and are copied to the GPU as they run
    (see runtime.offload.BlockStreamer); the rest of Wan lives on the GPU.
    ``wan_streamed_kv``: of those, how many (the last ones) also keep their
    self-attention KV cache in pinned CPU memory.
    ``wan_linear``: "bf16", or "int8" for INT8 linear layers in Wan's blocks
    (models.wan._int8_linear; CUDA only).
    ``wan_fused_for``: instead, a timestep: INT8 linear layers and the tile attention, made
    for that timestep alone (WanTransformer3DModel.fuse_blocks; CUDA only).
    """
    device = torch.device(device)
    if wan_linear not in ("bf16", "int8"):
        raise ValueError(f"Unknown Wan linear layer type: {wan_linear}")
    if (wan_linear == "int8" or wan_fused_for is not None) and device.type != "cuda":
        raise ValueError("INT8 Wan linear layers need a CUDA device.")
    check_pair(wan_path, flash_path)
    _, wan_config, wan_header = _read_config(wan_path, WAN_FORMATS, "Wan")
    prompt_shape = wan_header["prompt_embeds"]["shape"]
    if (
        len(prompt_shape) != 3
        or prompt_shape[0] != 1
        or prompt_shape[1] < 1
        or prompt_shape[2] != wan_config["text_dim"]
    ):
        raise ValueError("Checkpoint prompt shape does not match the Wan model.")
    _, flash_config, flash_header = _read_config(flash_path, FLASH_FORMATS, "Flash")
    if (
        flash_config.get("condition_mode") != "endpoints"
        or flash_config.get("temporal_rope_policy") != "current_relative"
    ):
        raise ValueError("Flash checkpoint must use endpoints and current_relative RoPE.")
    variant = flash_config.pop("variant", "S")
    with torch.device("meta"), Uninitialized():
        wan = WanTransformer3DModel.from_config(wan_config)
        wan.lq_proj = wan.build_lq_proj()
        wan.register_buffer("prompt_embeds", torch.empty(prompt_shape))
        flash = FlashVSRConditionNet.from_variant(variant, **flash_config)
    for path, model, header in (wan_path, wan, wan_header), (flash_path, flash, flash_header):
        wrong = sorted(model.state_dict().keys() ^ header.keys())
        if wrong:
            raise ValueError(f"{path} does not fit the model: {', '.join(wrong[:5])}")
    for model in wan, flash:
        model.eval().requires_grad_(False)
    (weights,) = _read_groups(flash_path, [list(flash_header)], device)
    flash.load_state_dict(weights, assign=True)
    flash.to(device=device, dtype=dtype)

    blocks = wan.blocks
    streamed = min(max(int(wan_streamed_blocks), 0), len(blocks))
    first_streamed, streamer = len(blocks) - streamed, None
    if streamed:
        if device.type != "cuda":
            raise ValueError("Streaming Wan blocks requires a CUDA device.")
        kv = min(max(int(wan_streamed_kv), 0), streamed)
        streamer = wan.block_streamer = BlockStreamer(
            range(first_streamed, len(blocks)), device,
            kv_streamed=range(len(blocks) - kv, len(blocks)),
        )
    groups = [[] for _ in range(len(blocks) + 1)]  # everything but the blocks, and each block
    for name in wan_header:
        groups[1 + int(name.split(".")[1]) if name.startswith("blocks.") else 0].append(name)
    read = _read_groups(wan_path, groups, device)
    wan.blocks = torch.nn.ModuleList()
    wan.load_state_dict(next(read), assign=True)
    wan.to(device=device, dtype=dtype)
    wan.blocks = blocks
    fuse = None if wan_fused_for is None else wan.fuse_blocks(wan_fused_for)
    for index, weights in enumerate(read):
        block = blocks[index]
        block.load_state_dict(
            {name.split(".", 2)[2]: weight for name, weight in weights.items()}, assign=True
        )
        del weights
        if fuse is not None:
            blocks[index] = block = fuse(block)
        else:
            block.to(dtype)
            if wan_linear == "int8":
                from .models.wan._int8_linear import quantize_block

                quantize_block(block)
        if index >= first_streamed:
            streamer.add(index, block)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return wan, flash


def wan_memory_profile(
    wan_path, flash_path, dtype=torch.bfloat16, wan_linear="bf16", wan_fused=False
):
    """Sizes for planning GPU memory, from the checkpoint headers only.

    Returns blocks, block_bytes (one Wan block as it runs: in ``dtype``, its
    linear weights in INT8 with FP32 scales for wan_linear="int8"; or, if
    ``wan_fused``, for wan_fused_for),
    other_bytes (the rest of Wan and Flash), kv_bytes_per_token (one block's
    K and V cache for one token of every cached frame), context_frames (how
    many frames that is), flash_bytes (Flash in ``dtype``), flash_variant (its
    name, e.g. "S").
    """
    size = torch.empty((), dtype=dtype).element_size()
    quantized = ()
    if wan_linear == "int8":
        from .models.wan._int8_linear import QUANTIZED_WEIGHTS as quantized
    block_bytes, other_numel = {}, 0
    _, config, header = _read_config(wan_path, WAN_FORMATS, "Wan")
    for key, entry in header.items():
        shape = entry["shape"]
        numel = math.prod(shape)
        if key.startswith("blocks."):
            index, name = key.split(".", 2)[1:]
            index = int(index)
            stored = numel + 4 * shape[0] if name in quantized else numel * size
            block_bytes[index] = block_bytes.get(index, 0) + stored
        else:
            other_numel += numel
    _, flash_config, header = _read_config(flash_path, FLASH_FORMATS, "Flash")
    flash_variant = flash_config.get("variant", "S")
    flash_numel = sum(math.prod(entry["shape"]) for entry in header.values())
    other_numel += flash_numel
    window = int(config.get("temporal_context_frames") or 4)
    heads = int(config["num_attention_heads"])
    inner = heads * int(config["attention_head_dim"])
    return {
        "blocks": len(block_bytes),
        "block_bytes": (
            fused_block_bytes(inner, int(config["ffn_dim"]), heads)
            if wan_fused else max(block_bytes.values())
        ),
        "other_bytes": other_numel * size,
        "kv_bytes_per_token": 2 * window * inner * size,
        "context_frames": window,
        "flash_bytes": flash_numel * size,
        "flash_variant": flash_variant,
    }

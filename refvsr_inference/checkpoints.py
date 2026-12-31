# Modified in this fork (2026-12-20): Wan blocks (and their KV caches) can stay in
# pinned CPU memory and be streamed to the GPU (runtime.offload.BlockStreamer), and
# wan_memory_profile() reads the sizes used to plan that from the checkpoint headers
# (2026-12-21: also the Flash variant). 2026-12-21: optional INT8 linear layers in
# Wan's blocks (wan_linear="int8"), and Flash's size. The 2x checkpoints
# (relayvsr-*-x2-v1), and wan_scale() / flash_scale(). 2026-12-31: the cached frames
# in wan_memory_profile().
"""Load separate Wan and Flash safetensors checkpoints."""

import json

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file

from .models.flash.model import FlashVSRConditionNet
from .models.wan.transformer import WanTransformer3DModel
from .runtime.offload import BlockStreamer


# "format" metadata -> scale, of the original 4x checkpoints (kopper/RelayVSR)
# and LightX2V's 2x ones (lightx2v/RelayVSR_X2).
WAN_FORMATS = {"refvsr-wan-v1": 4, "relayvsr-wan-x2-v1": 2}
FLASH_FORMATS = {"refvsr-flash-v1": 4, "relayvsr-flash-x2-v1": 2}


def _read_config(handle, formats, name):
    """(scale, architecture config) from a checkpoint's metadata."""
    metadata = handle.metadata() or {}
    scale = formats.get(metadata.get("format"))
    if scale is None:
        raise ValueError(f"Expected a RelayVSR {name} safetensors checkpoint.")
    config = json.loads(metadata["config"])
    if config.setdefault("upscale_factor", scale) != scale:
        raise ValueError(f"The {name} checkpoint's format and upscale_factor disagree.")
    return scale, config


def wan_scale(path):
    """The upscaling factor (4 or 2) of a Wan checkpoint."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return _read_config(handle, WAN_FORMATS, "Wan")[0]


def flash_scale(path):
    """The upscaling factor (4 or 2) of a Flash checkpoint."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return _read_config(handle, FLASH_FORMATS, "Flash")[0]


def check_pair(wan_path, flash_path):
    """The scale of two checkpoints, which must agree."""
    wan, flash = wan_scale(wan_path), flash_scale(flash_path)
    if wan != flash:
        raise ValueError(
            f"The checkpoints do not go together: {wan_path} is {wan}x, {flash_path} is {flash}x."
        )
    return wan


@torch.no_grad()
def load_checkpoints(
    wan_path, flash_path, *, device="cuda", dtype=torch.bfloat16, wan_streamed_blocks=0,
    wan_streamed_kv=0, wan_linear="bf16",
):
    """Wan includes its prompt; both files include their architecture metadata.

    ``wan_streamed_blocks``: how many of Wan's transformer blocks (the last
    ones) stay in pinned CPU memory and are copied to the GPU as they run
    (see runtime.offload.BlockStreamer); the rest of Wan lives on the GPU.
    ``wan_streamed_kv``: of those, how many (the last ones) also keep their
    self-attention KV cache in pinned CPU memory.
    ``wan_linear``: "bf16", or "int8" for INT8 linear layers in Wan's blocks
    (models.wan._int8_linear; CUDA only).
    """
    if wan_linear not in ("bf16", "int8"):
        raise ValueError(f"Unknown Wan linear layer type: {wan_linear}")
    if wan_linear == "int8" and torch.device(device).type != "cuda":
        raise ValueError("INT8 Wan linear layers need a CUDA device.")
    check_pair(wan_path, flash_path)
    with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
        _, wan_config = _read_config(handle, WAN_FORMATS, "Wan")
        prompt_shape = handle.get_slice("prompt_embeds").get_shape()
        if (
            len(prompt_shape) != 3
            or prompt_shape[0] != 1
            or prompt_shape[1] < 1
            or prompt_shape[2] != wan_config["text_dim"]
        ):
            raise ValueError("Checkpoint prompt shape does not match the Wan model.")
    with safe_open(str(flash_path), framework="pt", device="cpu") as handle:
        _, flash_config = _read_config(handle, FLASH_FORMATS, "Flash")
    if (
        flash_config.get("condition_mode") != "endpoints"
        or flash_config.get("temporal_rope_policy") != "current_relative"
    ):
        raise ValueError("Flash checkpoint must use endpoints and current_relative RoPE.")
    variant = flash_config.pop("variant", "S")
    with init_empty_weights():
        wan = WanTransformer3DModel.from_config(wan_config)
        wan.lq_proj = wan.build_lq_proj()
        wan.register_buffer("prompt_embeds", torch.empty(prompt_shape))
        flash = FlashVSRConditionNet.from_variant(variant, **flash_config)
    wan.load_state_dict(load_file(str(wan_path), device="cpu"), strict=True, assign=True)
    flash.load_state_dict(load_file(str(flash_path), device="cpu"), strict=True, assign=True)
    wan = wan.eval().requires_grad_(False)
    streamed = min(max(int(wan_streamed_blocks), 0), len(wan.blocks))
    if streamed and torch.device(device).type != "cuda":
        raise ValueError("Streaming Wan blocks requires a CUDA device.")
    blocks = wan.blocks
    wan.blocks = torch.nn.ModuleList()  # move everything else first
    wan.to(device=device, dtype=dtype)
    wan.blocks = blocks
    first_streamed = len(blocks) - streamed
    for index, block in enumerate(blocks):
        if wan_linear == "int8":
            from .models.wan._int8_linear import quantize_block

            # Quantize on the GPU (fast); streamed blocks then go back to the CPU.
            quantize_block(block.to(device=device, dtype=dtype))
            if index >= first_streamed:
                block.to("cpu")
        else:
            block.to(device=device if index < first_streamed else "cpu", dtype=dtype)
    if wan_linear == "int8":
        torch.cuda.empty_cache()
    if streamed:
        kv = min(max(int(wan_streamed_kv), 0), streamed)
        wan.block_streamer = BlockStreamer(
            blocks, range(first_streamed, len(blocks)), device,
            kv_streamed=range(len(blocks) - kv, len(blocks)),
        )
    flash = flash.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return wan, flash


def wan_memory_profile(wan_path, flash_path, dtype=torch.bfloat16, wan_linear="bf16"):
    """Sizes for planning GPU memory, from the checkpoint headers only.

    Returns blocks, block_bytes (one Wan block as it runs: in ``dtype``, its
    linear weights in INT8 with FP32 scales for wan_linear="int8"),
    other_bytes (the rest of Wan and Flash), kv_bytes_per_token (one block's
    K and V cache for one token of every cached frame), context_frames (how
    many frames that is), checkpoint_bytes (both checkpoints in ``dtype``: what
    loading holds in RAM), flash_bytes (Flash in ``dtype``), flash_variant (its
    name, e.g. "S").
    """
    size = torch.empty((), dtype=dtype).element_size()
    quantized = ()
    if wan_linear == "int8":
        from .models.wan._int8_linear import QUANTIZED_WEIGHTS as quantized
    block_bytes, block_numel, other_numel = {}, 0, 0
    with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
        config = json.loads(handle.metadata()["config"])
        for key in handle.keys():
            shape = handle.get_slice(key).get_shape()
            numel = 1
            for extent in shape:
                numel *= extent
            if key.startswith("blocks."):
                index, name = key.split(".", 2)[1:]
                index = int(index)
                stored = numel + 4 * shape[0] if name in quantized else numel * size
                block_bytes[index] = block_bytes.get(index, 0) + stored
                block_numel += numel
            else:
                other_numel += numel
    flash_numel = 0
    with safe_open(str(flash_path), framework="pt", device="cpu") as handle:
        flash_variant = json.loads(handle.metadata()["config"]).get("variant", "S")
        for key in handle.keys():
            numel = 1
            for extent in handle.get_slice(key).get_shape():
                numel *= extent
            flash_numel += numel
    other_numel += flash_numel
    window = int(config.get("temporal_context_frames") or 4)
    inner = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    return {
        "blocks": len(block_bytes),
        "block_bytes": max(block_bytes.values()),
        "other_bytes": other_numel * size,
        "kv_bytes_per_token": 2 * window * inner * size,
        "context_frames": window,
        "checkpoint_bytes": (block_numel + other_numel) * size,
        "flash_bytes": flash_numel * size,
        "flash_variant": flash_variant,
    }

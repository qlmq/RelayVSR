# Modified in this fork (2026-12-20): Wan blocks (and their KV caches) can stay in
# pinned CPU memory and be streamed to the GPU (runtime.offload.BlockStreamer), and
# wan_memory_profile() reads the sizes used to plan that from the checkpoint headers
# (2026-12-21: also the Flash variant).
"""Load separate Wan and Flash safetensors checkpoints."""

import json

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file

from .models.flash.model import FlashVSRConditionNet
from .models.wan.transformer import WanTransformer3DModel
from .runtime.offload import BlockStreamer


@torch.no_grad()
def load_checkpoints(
    wan_path, flash_path, *, device="cuda", dtype=torch.bfloat16, wan_streamed_blocks=0,
    wan_streamed_kv=0,
):
    """Wan includes its prompt; both files include their architecture metadata.

    ``wan_streamed_blocks``: how many of Wan's transformer blocks (the last
    ones) stay in pinned CPU memory and are copied to the GPU as they run
    (see runtime.offload.BlockStreamer); the rest of Wan lives on the GPU.
    ``wan_streamed_kv``: of those, how many (the last ones) also keep their
    self-attention KV cache in pinned CPU memory.
    """
    with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != "refvsr-wan-v1":
            raise ValueError("Expected a RelayVSR Wan safetensors checkpoint.")
        wan_config = json.loads(metadata["config"])
        prompt_shape = handle.get_slice("prompt_embeds").get_shape()
        if (
            len(prompt_shape) != 3
            or prompt_shape[0] != 1
            or prompt_shape[1] < 1
            or prompt_shape[2] != wan_config["text_dim"]
        ):
            raise ValueError("Checkpoint prompt shape does not match the Wan model.")
    with safe_open(str(flash_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != "refvsr-flash-v1":
            raise ValueError("Expected a RelayVSR Flash safetensors checkpoint.")
        flash_config = json.loads(metadata["config"])
    if (
        flash_config.get("condition_mode") != "endpoints"
        or flash_config.get("temporal_rope_policy") != "current_relative"
    ):
        raise ValueError("Flash checkpoint must use endpoints and current_relative RoPE.")
    if flash_config.get("upscale_factor", 4) != 4:
        raise ValueError("The collaborative model requires 4x upscaling.")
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
        block.to(device=device if index < first_streamed else "cpu", dtype=dtype)
    if streamed:
        kv = min(max(int(wan_streamed_kv), 0), streamed)
        wan.block_streamer = BlockStreamer(
            blocks, range(first_streamed, len(blocks)), device,
            kv_streamed=range(len(blocks) - kv, len(blocks)),
        )
    flash = flash.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return wan, flash


def wan_memory_profile(wan_path, flash_path, dtype=torch.bfloat16):
    """Sizes for planning GPU memory, from the checkpoint headers only.

    Returns blocks, block_bytes (one Wan block), other_bytes (the rest of Wan
    and Flash), kv_bytes_per_token (one block's K and V cache for one token of
    every cached frame) in ``dtype``, flash_variant (its name, e.g. "S").
    """
    size = torch.empty((), dtype=dtype).element_size()
    block_numel, other_numel = {}, 0
    with safe_open(str(wan_path), framework="pt", device="cpu") as handle:
        config = json.loads(handle.metadata()["config"])
        for key in handle.keys():
            numel = 1
            for extent in handle.get_slice(key).get_shape():
                numel *= extent
            if key.startswith("blocks."):
                index = int(key.split(".")[1])
                block_numel[index] = block_numel.get(index, 0) + numel
            else:
                other_numel += numel
    with safe_open(str(flash_path), framework="pt", device="cpu") as handle:
        flash_variant = json.loads(handle.metadata()["config"]).get("variant", "S")
        for key in handle.keys():
            numel = 1
            for extent in handle.get_slice(key).get_shape():
                numel *= extent
            other_numel += numel
    window = int(config.get("temporal_context_frames") or 4)
    inner = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    return {
        "blocks": len(block_numel),
        "block_bytes": max(block_numel.values()) * size,
        "other_bytes": other_numel * size,
        "kv_bytes_per_token": 2 * window * inner * size,
        "flash_variant": flash_variant,
    }

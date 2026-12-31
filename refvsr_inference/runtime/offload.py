# Added in this fork (2026-12-20; mixed dtypes and buffers 2026-12-21; what other programs
# use 2026-12-31). Licensed under the Apache License, Version 2.0, like the rest of
# RelayVSR (see LICENSE).
"""Stream transformer blocks' weights (and KV caches) from pinned CPU memory.

Wan's 30 blocks hold 9.2 GiB of bf16 weights but run only on keyframes, so
at high resolutions it pays to keep some of them in CPU memory: their weights
are copied to the GPU right before each block runs, into one of two GPU
slots, while the previous block computes (a separate CUDA stream). At 4K a
block computes for longer than its copy takes, so streaming costs little time
and nothing in quality: the same weights run, they only live elsewhere.

The self-attention KV cache (4 frames, 11 GiB for all blocks at 4K) can go
the same way: a block's cached keys and values are copied in with its
weights, and the frame the block adds is copied back out after it runs.
"""

from __future__ import annotations

import ctypes
import math
import os
import weakref
from dataclasses import dataclass
from functools import lru_cache

import torch

_ALIGN = 256  # bytes; each tensor in a packed block starts at a multiple


def pinned_empty(shape, dtype=torch.uint8):
    """An uninitialized page-locked CPU tensor of exactly this size.

    pin_memory=True rounds every allocation up to a power of two: 0.5 GiB for
    a block of 0.305, 6 GiB too much for all of Wan's weights.
    """
    tensor = torch.empty(shape, dtype=dtype)
    size = math.prod(tensor.shape) * tensor.element_size()
    address, runtime = tensor.data_ptr(), torch.cuda.cudart()
    if int(runtime.cudaHostRegister(address, size, 0)) != 0:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    # Unlock the pages before the memory itself is freed.
    weakref.finalize(tensor.untyped_storage(), runtime.cudaHostUnregister, address)
    return tensor


def _cache_argument(args, kwargs):
    """The self_attn_cache argument of a WanTransformerBlock call."""
    if len(args) > 5:
        return args[5]
    return kwargs.get("self_attn_cache")


class BlockStreamer:
    """Keeps the weights of ``blocks[i]`` for ``i in streamed`` in pinned CPU
    memory and loads each into a GPU slot just before its forward; for ``i in
    kv_streamed`` (a subset) its WanSelfAttentionKVCache storage as well.

    The blocks' parameters and buffers must already be on the CPU in their
    final dtypes (they may differ: INT8 weights with FP32 scales). Each
    block's tensors are packed, as bytes, into one pinned buffer, so a load
    is a single copy. While not loaded, a block's tensors point at that
    pinned buffer.
    """

    def __init__(self, blocks, streamed, device, kv_streamed=()):
        self.device = torch.device(device)
        self.order = sorted(streamed)
        self.kv_streamed = set(kv_streamed)
        if not self.order:
            raise ValueError("Nothing to stream.")
        if not self.kv_streamed <= set(self.order):
            raise ValueError("KV caches are streamed only for streamed blocks.")
        self.blocks = blocks
        self.layouts, self.host = {}, {}
        for index in self.order:
            tensors = [*blocks[index].parameters(), *blocks[index].buffers()]
            if any(t.device.type != "cpu" for t in tensors):
                raise ValueError("Streamed blocks must start on the CPU.")
            layout, offset = [], 0
            for tensor in tensors:
                size = tensor.numel() * tensor.element_size()
                layout.append((tensor, offset, size, tensor.dtype, tensor.shape))
                offset += -(-size // _ALIGN) * _ALIGN
            flat = pinned_empty(offset)
            for tensor, start, size, _, _ in layout:
                flat[start : start + size].copy_(tensor.data.reshape(-1).view(torch.uint8))
            self.layouts[index], self.host[index] = layout, flat
            self._point(index, flat)
        size = max(flat.numel() for flat in self.host.values())
        self.slots = [torch.empty(size, dtype=torch.uint8, device=self.device) for _ in range(2)]
        self.copy_stream = torch.cuda.Stream(self.device)
        self.slot_free = [torch.cuda.Event(), torch.cuda.Event()]
        for event in self.slot_free:
            event.record(torch.cuda.current_stream(self.device))
        self.loaded = {}  # block index -> (slot, copy-done event)
        self.last_slot = None  # slot of the block that ran last
        # KV: the cache object each block saw last, its pinned (K, V) storage,
        # and two GPU (K, V) slots, all allocated at the first frame.
        self.kv_cache, self.kv_host = {}, {}
        self.kv_slots = None
        self.next = {index: self.order[(k + 1) % len(self.order)] for k, index in enumerate(self.order)}
        self.handles = []
        for index in self.order:
            block = blocks[index]
            self.handles.append(
                block.register_forward_pre_hook(self._before(index), with_kwargs=True)
            )
            self.handles.append(block.register_forward_hook(self._after(index), with_kwargs=True))

    def _point(self, index, storage):
        for tensor, offset, size, dtype, shape in self.layouts[index]:
            tensor.data = storage[offset : offset + size].view(dtype).view(shape)

    def _kv_ready(self, index):
        """True when the block's cache lives in pinned memory (after its first frame)."""
        return index in self.kv_host and self.kv_cache.get(index) is not None

    def _load(self, index, slot):
        for other, (other_slot, *_) in list(self.loaded.items()):
            if other_slot == slot:  # the block computed before the current one
                self._point(other, self.host[other])
                del self.loaded[other]
        host = self.host[index]
        target = self.slots[slot][: host.numel()]
        with torch.cuda.stream(self.copy_stream):
            # Do not overwrite the slot before its previous block has run
            # (and its new KV frame has been copied out, queued earlier).
            self.copy_stream.wait_event(self.slot_free[slot])
            target.copy_(host, non_blocking=True)
            if self._kv_ready(index):
                cache = self.kv_cache[index]
                valid = min(cache.next_frame, cache.window_size) * cache.tokens_per_frame
                for source, destination in zip(self.kv_host[index], self.kv_slots[slot]):
                    destination[:, :valid].copy_(source[:, :valid], non_blocking=True)
            done = torch.cuda.Event()
            done.record(self.copy_stream)
        self._point(index, target)
        self.loaded[index] = (slot, done, self.kv_cache.get(index) if self._kv_ready(index) else None)

    def _before(self, index):
        def hook(module, args, kwargs):
            cache = _cache_argument(args, kwargs) if index in self.kv_streamed else None
            if cache is not None and self.kv_cache.get(index) is not cache:
                # A new streaming state: its first frame allocates its own
                # storage. Drop a prefetch that carried the old state's KV.
                self.kv_cache[index] = None
                if index in self.loaded and self.loaded[index][2] is not None:
                    self._point(index, self.host[index])
                    del self.loaded[index]
            if index not in self.loaded:  # not prefetched: the first call, or an unusual order
                self._load(index, 0 if self.last_slot is None else 1 - self.last_slot)
            slot, done, kv = self.loaded[index]
            self.last_slot = slot
            torch.cuda.current_stream(self.device).wait_event(done)
            if cache is not None and kv is cache:
                cache._storage = self.kv_slots[slot]
                cache.key_value = None
            following = self.next[index]
            if following != index and following not in self.loaded:
                self._load(following, 1 - slot)  # prefetch while this block runs

        return hook

    def _after(self, index):
        def hook(module, args, kwargs, output):
            slot = self.loaded[index][0]
            stream = torch.cuda.current_stream(self.device)
            cache = _cache_argument(args, kwargs) if index in self.kv_streamed else None
            if cache is not None and cache._storage is not None:
                if self.kv_cache.get(index) is not cache:
                    self._adopt(index, cache, stream)
                else:
                    self._copy_out(index, cache, slot)
            self.slot_free[slot].record(stream)

        return hook

    def _adopt(self, index, cache, stream):
        """After a cache's first frame: move its GPU storage to pinned memory."""
        storage = cache._storage
        host = self.kv_host.get(index)
        if host is None or any(h.shape != s.shape or h.dtype != s.dtype for h, s in zip(host, storage)):
            host = tuple(pinned_empty(s.shape, s.dtype) for s in storage)
            self.kv_host[index] = host
        if self.kv_slots is None or self.kv_slots[0][0].shape != storage[0].shape:
            self.kv_slots = [
                tuple(torch.empty_like(s) for s in storage) for _ in range(2)
            ]
        valid = min(cache.next_frame, cache.window_size) * cache.tokens_per_frame
        for source, destination in zip(storage, host):
            # On the compute stream: the storage is freed (and its memory
            # reused, in stream order) once the copy has read it.
            destination[:, :valid].copy_(source[:, :valid], non_blocking=True)
        cache._storage = host
        cache.key_value = None
        self.kv_cache[index] = cache

    def _copy_out(self, index, cache, slot):
        """Queue the copy of the frame this block just added to pinned memory."""
        tokens = cache.tokens_per_frame
        start = ((cache.next_frame - 1) % cache.window_size) * tokens
        written = slice(start, start + tokens)
        self.slot_free[slot].record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.slot_free[slot])
            for source, destination in zip(self.kv_slots[slot], self.kv_host[index]):
                destination[:, written].copy_(source[:, written], non_blocking=True)
        cache._storage = self.kv_host[index]
        cache.key_value = None


GIB = 1024**3
# Working memory of one stream besides weights and KV caches (activations,
# Flash's buffers, the frame being encoded), measured with every block
# streamed: 0.68 GiB at 1080p (2,040 Wan tokens per frame) and 2.14 GiB at
# 4K (8,160). In bf16; FP32 doubles it.
WORKING_BASE = 0.19 * GIB
WORKING_PER_TOKEN = 2.386e-4 * GIB
# PyTorch's allocator reserves more than it hands out, and the gap grows with
# the working memory. With fixed segments (PyTorch's default) it was 1.43 GiB
# at 4K (14.54 reserved for 13.11 allocated) and about 0.45 GiB at 1080p, two
# thirds of the working memory both times; with expandable_segments (what
# inference.py sets) FRAGMENTATION_EXPANDABLE of it.
FRAGMENTATION = 0.7
FRAGMENTATION_EXPANDABLE = 0.3
# Kept free besides that: cuBLAS workspaces, loaded kernels, other programs
# growing a little. A plan that left 0.5 GB of the card free ran 9% slower.
MARGIN = 0.8 * GIB
# Kept free instead when there is enough RAM for it. Windows lets programs
# overcommit GPU memory and pages it between them: with MARGIN, a program that
# took 1 GiB during a 4K run made the windows 6 times slower (4 -> 26 s).
# Streaming more KV caches takes no measurable time, so the room is free.
ROOMY_MARGIN = 2.0 * GIB
# CPU memory besides pinned memory: Python and CUDA (1.6 GiB), frames, encoder.
PROCESS_MEMORY = 6 * GIB


def expandable_segments():
    """True when PyTorch's CUDA allocator uses expandable segments."""
    get = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    settings = get() if get is not None else os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    return "expandable_segments:true" in settings.replace(" ", "").lower()


def wan_tokens_per_frame(height, width, stride=8):
    """Wan tokens per frame for an LR frame (padded to the latent grid)."""
    return (-(-height // stride)) * (-(-width // stride))


def nvenc_bytes(out_height, out_width):
    """GPU memory of an NVENC session at this output size (with lookahead and
    two passes): measured 0.65 GiB at 1080p and 2.0 GiB at 4K, plus slack."""
    return int((0.25 + 0.25 * out_height * out_width / 1e6) * GIB)


# _nvml and free_gpu_memory: the same in the ReCaVSR (runtime/offload.py) and SeedVR
# (memory.py) forks; change them together.
@lru_cache(maxsize=None)
def _nvml(index):
    """The driver's management library and its handle of a CUDA device, or None."""
    try:
        name = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"
        library, handle = ctypes.CDLL(name), ctypes.c_void_p()
        uuid = str(torch.cuda.get_device_properties(index).uuid)
        uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        if library.nvmlInit_v2() or library.nvmlDeviceGetHandleByUUID(
            uuid.encode(), ctypes.byref(handle)
        ):
            return None
        return library, handle
    except (AttributeError, OSError):
        return None


def free_gpu_memory(device):
    """GPU memory that no program uses, in bytes. On Windows CUDA's own number leaves out
    what other programs use: it is what this one may have by paging theirs out."""
    free = torch.cuda.mem_get_info(device)[0]
    nvml = _nvml(torch.device(device).index or 0)
    if nvml is not None:
        library, handle = nvml
        memory = (ctypes.c_ulonglong * 3)()  # total, free, used
        if not library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)):
            free = min(free, memory[1])
    return free


def available_commit():
    """Bytes that can still be committed on Windows; None elsewhere.

    Windows refuses allocations beyond RAM + page file, and counts GPU memory
    in that, so a run can fail there with RAM and GPU memory to spare.
    """
    if os.name != "nt":
        return None
    names = ("total", "available", "total_commit", "commit", "virtual", "free_virtual", "extended")

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in names
        ]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.commit


@dataclass(frozen=True)
class OffloadPlan:
    streamed_blocks: int
    streamed_kv: int
    blocks: int
    peak: int  # estimated torch allocations, bytes
    budget: int  # bytes the plan may use
    pinned: int  # bytes of pinned CPU memory

    def describe(self):
        if not self.streamed_blocks:
            where = "Wan fully in GPU memory"
        else:
            kv = f" and KV caches of {self.streamed_kv}" if self.streamed_kv else ""
            where = (
                f"Wan weights of {self.streamed_blocks}/{self.blocks} blocks{kv} in CPU memory "
                f"({self.pinned / GIB:.1f} GiB pinned)"
            )
        return f"{where}; estimated GPU use {self.peak / GIB:.1f} of {self.budget / GIB:.1f} GiB"


def plan_offload(
    *, height, width, blocks, block_bytes, other_bytes, kv_block_bytes, dtype_bytes,
    free_bytes, reserve_bytes=0, streamed_blocks=None, streamed_kv=None, stride=8,
    margin=MARGIN,
):
    """The least streaming that fits: as few KV caches as possible (their
    new frames are copied back out), and for that as few blocks' weights.

    ``other_bytes``: everything resident besides the blocks (rest of Wan,
    Flash); ``reserve_bytes``: memory something else will take (NVENC).
    ``streamed_blocks`` / ``streamed_kv`` fix a count instead of choosing it.
    ``stride``: LR pixels per Wan token (32 / scale). ``margin``: GPU memory to
    leave free.
    Raises MemoryError when nothing allowed fits.
    """
    tokens = wan_tokens_per_frame(height, width, stride)
    working = int((WORKING_BASE + WORKING_PER_TOKEN * tokens) * dtype_bytes / 2)
    fragmentation = FRAGMENTATION_EXPANDABLE if expandable_segments() else FRAGMENTATION
    budget = int(free_bytes - margin - fragmentation * working - reserve_bytes)
    fixed = other_bytes + working

    def peak(streamed, kv):
        resident = (blocks - streamed) * block_bytes + (blocks - kv) * kv_block_bytes
        slots = (2 * block_bytes if streamed else 0) + (2 * kv_block_bytes if kv else 0)
        return fixed + resident + slots

    def plan(streamed, kv):
        pinned = streamed * block_bytes + kv * kv_block_bytes
        return OffloadPlan(streamed, kv, blocks, peak(streamed, kv), budget, pinned)

    weight_counts = range(blocks + 1) if streamed_blocks is None else [streamed_blocks]
    kv_counts = range(blocks + 1) if streamed_kv is None else [streamed_kv]
    for kv in kv_counts:
        for streamed in weight_counts:
            if kv <= streamed and peak(streamed, kv) <= budget:
                return plan(streamed, kv)
    if streamed_blocks is not None and streamed_kv is not None:
        return plan(streamed_blocks, min(streamed_kv, streamed_blocks))  # as asked, even if over
    raise MemoryError(
        f"A {width}x{height} input needs about {peak(blocks, blocks) / GIB:.1f} GiB of GPU memory "
        f"even with all of Wan in CPU memory; {budget / GIB:.1f} GiB is available "
        f"({free_bytes / GIB:.1f} GiB free, minus {(margin + fragmentation * working) / GIB:.1f} GiB margin"
        f"{f' and {reserve_bytes / GIB:.1f} GiB for NVENC' if reserve_bytes else ''})."
    )

from __future__ import annotations

from os import getenv as _step5_getenv
_step5_role = _step5_getenv("METAINFER_ROLE")
if _step5_role not in ("prefill", "decode"):
    raise RuntimeError("Step5 requires METAINFER_ROLE=prefill or METAINFER_ROLE=decode")

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
import torch
import triton
from sglang.srt.disaggregation.common.staging_buffer import (
    StagingBuffer,
    _fused_gather_to_staging_kernel,
)
from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

if _step5_role == "prefill":
    from sglang.srt.distributed.utils import get_pp_indices

_TARGET_COMPONENTS = (
    "swa",
    "step5_compressed_index_key",
    "block_scale",
    "step5_dsa_tail",
)
_DRAFT_LAYERS = (92, 93, 94)

if _step5_role == "prefill":
    _TARGET_LAYER_COUNT = 92

else:
    _SPLIT = 46

_PAGE_SIZE = 64
_HEADS = 4
@dataclass(frozen=True)
class BufferPair:
    source_ptr: int
    destination_ptr: int
    destination_item: int
    source_capacity: int
    destination_capacity: int
@dataclass(frozen=True)
class Plane:
    buffers: tuple[BufferPair, ...]
    source_items_per_destination_item: int
    source_component: int = -1
    destination_component: int = -1

    def check_indices(self, source, destination):
        if source is None or destination is None or len(source) != len(destination):
            raise ValueError("Step5 PD source and destination index counts differ")
        if not len(source):
            return
        for indices, attr in (
            (source, "source_capacity"),
            (destination, "destination_capacity"),
        ):
            if min(indices) < 0 or max(indices) >= min(
                getattr(buf, attr) for buf in self.buffers
            ):
                raise ValueError("Step5 PD index exceeds the registered capacity")
@dataclass(frozen=True)
class TransferLayout:
    head: int
    full: Plane
    state: tuple[Plane, ...]

    def check_state(self, source_indices, destination_indices):
        if (
            source_indices is None
            or destination_indices is None
            or len(source_indices) != len(self.state)
            or len(destination_indices) != len(_TARGET_COMPONENTS) + len(_DRAFT_LAYERS)
        ):
            raise ValueError("Step5 PD final send requires every state component")
        for plane in self.state:
            plane.check_indices(
                source_indices[plane.source_component],
                destination_indices[plane.destination_component],
            )
def _check_layers(ids, expected, copies):
    if Counter(ids) != Counter({layer: copies for layer in expected}):
        raise ValueError("Step5 PD registered buffers do not cover their model layers")
def _pair_buffers(source, destination, ratio):
    source_ptrs, source_items, source_sizes, source_ids = source
    destination_ptrs, destination_items, destination_sizes, destination_ids = (
        destination
    )
    if any(len(field) != len(source_ids) for field in source) or any(
        len(field) != len(destination_ids) for field in destination
    ):
        raise ValueError("Step5 PD buffer metadata is incomplete")
    pairs = []
    for i, j in build_transfer_entry_pairs(
        source_ids, destination_ids, len(source_ptrs), len(destination_ptrs)
    ):
        src_item, dst_item = source_items[i], destination_items[j]
        src_size, dst_size = source_sizes[i], destination_sizes[j]
        if (
            not source_ptrs[i]
            or not destination_ptrs[j]
            or dst_item <= 0
            or src_item != ratio * dst_item
            or (ratio > 1 and dst_item % _PAGE_SIZE != 0)
            or src_size < src_item
            or dst_size < dst_item
            or src_size % src_item
            or dst_size % dst_item
        ):
            raise ValueError(
                "Step5 PD incompatible buffer size for "
                f"layer {source_ids[i]}: source={src_item}/{src_size}, "
                f"destination={dst_item}/{dst_size}, expected ratio={ratio}"
            )
        pairs.append(
            BufferPair(
                source_ptrs[i],
                destination_ptrs[j],
                dst_item,
                src_size // src_item,
                dst_size // dst_item,
            )
        )
    return tuple(pairs)

if _step5_role == "prefill":
    def resolve_layout(args, peer, *, src_tp, pp_size, src_dcp):
        """Validate complete layer coverage and pair buffers before any writes."""
        if not peer.step5_layout:
            raise ValueError("Step5 heterogeneous PD requires a layout from decode")
        wire = json.loads(peer.step5_layout)
        src_types = tuple(kind.value for kind in args.state_types)
        dst_types = tuple(wire.get("types", []))
        pp_rank = args.pp_rank
        if (
            (src_tp, pp_size, src_dcp, peer.dst_attn_tp_size, peer.dst_dcp_size)
            != (1, 2, 1, 8, 1)
            or pp_rank not in (0, 1)
            or not 0 <= peer.dst_tp_rank < 8
            or wire.get("version") != 2
            or wire.get("page_size") != _PAGE_SIZE
            or args.page_size != _PAGE_SIZE
            or wire.get("kv_dtype") != args.kv_cache_dtype_str
            or args.kv_cache_dtype_str not in ("fp8_e4m3", "nvfp4")
            or wire.get("total_heads") != _HEADS
            or args.total_kv_head_num != _HEADS
            or args.kv_head_num != _HEADS
            or peer.requires_dcp_relayout
        ):
            raise ValueError(
                "Step5 PD expects TP4/CP4/PP2 -> TP8/EP8, matching FP8 or NVFP4 KV "
                "and page 64"
            )
        draft_count = len(_DRAFT_LAYERS) if pp_rank == 1 else 0
        if src_types != _TARGET_COMPONENTS + (
            "swa",
        ) * draft_count or dst_types != _TARGET_COMPONENTS + ("swa",) * len(_DRAFT_LAYERS):
            raise ValueError("Step5 PD target or three-layer SWA MTP state is missing")
        dst_components = (
            peer.dst_state_data_ptrs,
            peer.dst_state_item_lens,
            wire["data_lens"],
            peer.dst_state_layer_ids,
        )
        if any(len(field) != len(dst_types) for field in dst_components):
            raise ValueError("Step5 PD decode state buffers are incomplete")

        full_layers = set(peer.dst_kv_layer_ids)
        target_layers = set(range(_TARGET_LAYER_COUNT))
        if len(full_layers) != 23 or not full_layers <= target_layers:
            raise ValueError("Step5 PD decode did not register 23 FULL layers")
        stage_start, stage_end = get_pp_indices(_TARGET_LAYER_COUNT, pp_rank, pp_size)
        stage_layers = set(range(stage_start, stage_end))
        stage_full = full_layers & stage_layers
        _check_layers(args.kv_layer_ids, stage_full, 2)
        _check_layers(peer.dst_kv_layer_ids, full_layers, 2)
        full = Plane(
            _pair_buffers(
                (
                    args.kv_data_ptrs,
                    args.kv_item_lens,
                    args.kv_data_lens,
                    args.kv_layer_ids,
                ),
                (
                    peer.dst_kv_ptrs,
                    peer.dst_kv_item_lens,
                    wire["kv_data_lens"],
                    peer.dst_kv_layer_ids,
                ),
                _HEADS,
            ),
            _HEADS,
        )

        dst_swa = target_layers - full_layers
        component_layers = (dst_swa, full_layers, full_layers, full_layers)
        source_components = (
            args.state_data_ptrs,
            args.state_item_lens,
            args.state_data_lens,
            args.state_layer_ids,
        )
        state = []
        for i, kind in enumerate(dst_types):
            draft = i >= len(_TARGET_COMPONENTS)
            layers = (
                {_DRAFT_LAYERS[i - len(_TARGET_COMPONENTS)]}
                if draft
                else component_layers[i]
            )
            copies = (2, 1, 2, 3)[i] if not draft else 2
            _check_layers(peer.dst_state_layer_ids[i], layers, copies)
            if i >= len(src_types):
                continue
            _check_layers(
                args.state_layer_ids[i], layers if draft else layers & stage_layers, copies
            )
            ratio = _HEADS if kind in ("swa", "block_scale") else 1
            state.append(
                Plane(
                    _pair_buffers(
                        tuple(field[i] for field in source_components),
                        tuple(field[i] for field in dst_components),
                        ratio,
                    ),
                    ratio,
                    i,
                    i,
                )
            )

        # Two TP8 ranks hold replicas of each model head.
        return TransferLayout(peer.dst_tp_rank // 2, full, tuple(state))

else:
    def resolve_layout(args, peer, *, src_tp, pp_size, src_dcp):
        """Validate complete layer coverage and pair buffers before any writes."""
        if not peer.step5_layout:
            raise ValueError("Step5 heterogeneous PD requires a layout from decode")
        wire = json.loads(peer.step5_layout)
        src_types = tuple(kind.value for kind in args.state_types)
        dst_types = tuple(wire.get("types", []))
        pp_rank = args.pp_rank
        if (
            (src_tp, pp_size, src_dcp, peer.dst_attn_tp_size, peer.dst_dcp_size)
            != (1, 2, 1, 8, 1)
            or pp_rank not in (0, 1)
            or not 0 <= peer.dst_tp_rank < 8
            or wire.get("version") != 2
            or wire.get("page_size") != _PAGE_SIZE
            or args.page_size != _PAGE_SIZE
            or wire.get("kv_dtype") != args.kv_cache_dtype_str
            or args.kv_cache_dtype_str not in ("fp8_e4m3", "nvfp4")
            or wire.get("total_heads") != _HEADS
            or args.total_kv_head_num != _HEADS
            or args.kv_head_num != _HEADS
            or peer.requires_dcp_relayout
        ):
            raise ValueError(
                "Step5 PD expects TP4/CP4/PP2 -> TP8/EP8, matching FP8 or NVFP4 KV "
                "and page 64"
            )
        draft_count = len(_DRAFT_LAYERS) if pp_rank == 1 else 0
        if src_types != _TARGET_COMPONENTS + (
            "swa",
        ) * draft_count or dst_types != _TARGET_COMPONENTS + ("swa",) * len(_DRAFT_LAYERS):
            raise ValueError("Step5 PD target or three-layer SWA MTP state is missing")
        dst_components = (
            peer.dst_state_data_ptrs,
            peer.dst_state_item_lens,
            wire["data_lens"],
            peer.dst_state_layer_ids,
        )
        if any(len(field) != len(dst_types) for field in dst_components):
            raise ValueError("Step5 PD decode state buffers are incomplete")

        full_layers = set(peer.dst_kv_layer_ids)
        if len(full_layers) != 23 or not full_layers <= set(range(92)):
            raise ValueError("Step5 PD decode did not register 23 FULL layers")
        stage_layers = set(range(pp_rank * _SPLIT, (pp_rank + 1) * _SPLIT))
        stage_full = full_layers & stage_layers
        _check_layers(args.kv_layer_ids, stage_full, 2)
        _check_layers(peer.dst_kv_layer_ids, full_layers, 2)
        full = Plane(
            _pair_buffers(
                (
                    args.kv_data_ptrs,
                    args.kv_item_lens,
                    args.kv_data_lens,
                    args.kv_layer_ids,
                ),
                (
                    peer.dst_kv_ptrs,
                    peer.dst_kv_item_lens,
                    wire["kv_data_lens"],
                    peer.dst_kv_layer_ids,
                ),
                _HEADS,
            ),
            _HEADS,
        )

        dst_swa = set(range(92)) - full_layers
        component_layers = (dst_swa, full_layers, full_layers, full_layers)
        source_components = (
            args.state_data_ptrs,
            args.state_item_lens,
            args.state_data_lens,
            args.state_layer_ids,
        )
        state = []
        for i, kind in enumerate(dst_types):
            draft = i >= len(_TARGET_COMPONENTS)
            layers = (
                {_DRAFT_LAYERS[i - len(_TARGET_COMPONENTS)]}
                if draft
                else component_layers[i]
            )
            copies = (2, 1, 2, 3)[i] if not draft else 2
            _check_layers(peer.dst_state_layer_ids[i], layers, copies)
            if i >= len(src_types):
                continue
            _check_layers(
                args.state_layer_ids[i], layers if draft else layers & stage_layers, copies
            )
            ratio = _HEADS if kind in ("swa", "block_scale") else 1
            state.append(
                Plane(
                    _pair_buffers(
                        tuple(field[i] for field in source_components),
                        tuple(field[i] for field in dst_components),
                        ratio,
                    ),
                    ratio,
                    i,
                    i,
                )
            )

        # Two TP8 ranks hold replicas of each model head.
        return TransferLayout(peer.dst_tp_rank // 2, full, tuple(state))

def _runs(indices, paired_indices=None):
    """Return the offsets and lengths of consecutive page runs."""
    differences = np.diff(indices)
    boundaries = differences != 1
    if paired_indices is not None:
        boundaries |= np.diff(paired_indices) != 1
    offsets = np.r_[0, np.flatnonzero(boundaries) + 1, len(indices)]
    return list(zip(offsets[:-1].tolist(), np.diff(offsets).tolist()))
class SendBuffer:
    """One registered scratch buffer per transfer queue, reused after synchronous RDMA."""

    def __init__(self, engine, gpu_id):
        self.engine = engine
        self.gpu_id = gpu_id
        self.staging = None

    def close(self):
        if self.staging is not None:
            self.engine.deregister(self.staging.get_ptr())
            self.staging = None

    def send(self, transfer, plane, source, destination, head):
        if not len(source):
            return 0
        if plane.source_items_per_destination_item == 1:
            runs = _runs(source, destination)
            return transfer(
                [
                    (
                        buf.source_ptr + int(source[start]) * buf.destination_item,
                        buf.destination_ptr
                        + int(destination[start]) * buf.destination_item,
                        count * buf.destination_item,
                    )
                    for buf in plane.buffers
                    for start, count in runs
                ]
            )
        if self.staging is None:
            self.staging = StagingBuffer(64 << 20, f"cuda:{self.gpu_id}", self.gpu_id)
            self.engine.register(self.staging.get_ptr(), self.staging.get_size())

        groups = defaultdict(list)
        for buf in plane.buffers:
            groups[buf.destination_item].append(buf)
        with torch.cuda.device(self.gpu_id):
            stream = self.staging.get_gather_stream()
            for item, buffers in groups.items():
                max_pages = self.staging.get_size() // (item * len(buffers))
                if max_pages == 0:
                    raise ValueError(
                        "Step5 PD staging cannot fit one page for every layer"
                    )
                for low in range(0, len(source), max_pages):
                    source_part = source[low : low + max_pages]
                    destination_part = destination[low : low + max_pages]
                    rank_bytes = item * len(source_part)
                    width = item // _PAGE_SIZE
                    with torch.cuda.stream(stream):
                        ptrs = torch.tensor(
                            [buf.source_ptr for buf in buffers],
                            device=self.staging.device,
                            dtype=torch.int64,
                        )
                        page_ids = torch.tensor(
                            source_part,
                            device=self.staging.device,
                            dtype=torch.int64,
                        )
                        _fused_gather_to_staging_kernel[
                            len(buffers), triton.cdiv(rank_bytes, 1024)
                        ](
                            ptrs,
                            page_ids,
                            self.staging.buffer.view(torch.int8),
                            len(source_part) * _PAGE_SIZE,
                            width * _HEADS,
                            head * width,
                            rank_bytes,
                            width,
                            _PAGE_SIZE,
                            1024,
                        )
                    stream.synchronize()
                    runs = _runs(destination_part)
                    rc = transfer(
                        [
                            (
                                self.staging.get_ptr()
                                + layer * rank_bytes
                                + start * item,
                                buf.destination_ptr
                                + int(destination_part[start]) * item,
                                count * item,
                            )
                            for layer, buf in enumerate(buffers)
                            for start, count in runs
                        ]
                    )
                    if rc:
                        return rc
        return 0

"""Overlap a single committed NVFP4 gather with the P1 skew reduce-scatter.

A single-use job is produced on a layer's attention path. The same forward
stream starts it after packing the last RS chunk, before waiting for DMA.
No additional CUDA streams, host copies, collectives or page reservations.
"""

import os
import weakref

import torch

ENABLED = os.getenv("METAINFER_GLM54_KV_LOOKAHEAD_MODE", "off")
CHECKED = set()
DISABLED = False


def gather_into(cache, ids, rows):
    from sglang.kernels.ops.kvcache.dsa_fp4 import _nvgather

    n = ids.numel()
    if n:
        _nvgather[((n + 3) // 4,)](cache, ids, rows, n, cache.stride(0), ids.stride(0), 4, num_warps=4)


def valid(cache, ids):
    return (
        cache.is_cuda
        and cache.dtype == torch.uint8
        and cache.ndim == 3
        and cache.shape[1:] == (1, 416)
        and cache.stride(-1) == 1
        and cache.stride(0) % 2 == 0
        and cache.storage_offset() % 2 == 0
        and ids.ndim == 1
        and ids.device == cache.device
        and ids.dtype in (torch.int32, torch.int64)
    )


def identity(cache):
    return cache.data_ptr(), tuple(cache.shape), tuple(cache.stride()), cache.dtype


def idle(pool):
    # See LayerDoneCounter.wait_until. A registered counter also exists on
    # ordinary GPU-hit batches. Never prefetch during an active host restore.
    counter = pool.layer_transfer_counter
    return counter is None or getattr(counter, "consumer_index", 0) < 0


class Job:
    def __init__(self, target, cache, ids, cut, meta, pool):
        self.target, self.cache, self.ids, self.cut = target, cache, ids, cut
        self.meta, self.pool = meta, pool
        self.stream = torch.cuda.current_stream().cuda_stream
        self.signature = identity(cache)
        self.rows = None

    def ready(self):
        return (
            not DISABLED
            and idle(self.pool)
            and not torch.cuda.is_current_stream_capturing()
            and self.stream == torch.cuda.current_stream().cuda_stream
            and self.ids is self.meta.page_table_1_flattened
        )

    def start(self):
        if self.rows is not None or not self.ready():
            return
        rows = torch.empty((len(self.ids), 1, 576), device=self.cache.device, dtype=torch.bfloat16)
        gather_into(self.cache, self.ids[: self.cut], rows)
        self.rows = rows

    def take(self, lid, cache, ids, cut, meta, pool):
        if (
            self.rows is None
            or lid != self.target
            or ids is not self.ids
            or meta is not self.meta
            or pool is not self.pool
            or cut != self.cut
            or identity(cache) != self.signature
            or not self.ready()
        ):
            return None
        out, self.rows = self.rows, None
        if cut < len(ids):
            # Newly generated rows may be read only once the current layer
            # has written KV and invoked the normal gather.
            gather_into(cache, ids[cut:], out[cut:])
        return out


def gather(backend, layer, batch, cache, ids, original, parallel):
    global DISABLED
    lid = layer.layer_id
    n = ids.numel()
    meta = backend.forward_metadata
    previous = getattr(batch, "_glm54_look", None)
    batch._glm54_look = None
    paired = lid >= 54
    if (
        DISABLED
        or ENABLED not in ("first", "all")
        or not 26 <= lid <= 81
        or not 98304 <= n <= 262144
        or not valid(cache, ids)
        or not layer.loop_force_mla
        or layer.loop_prefix_layer_id != (lid - 28 if paired else None)
        or backend.attn_dcp_size != 1
        or backend.dsa_shards_index_k
        or ids is not meta.page_table_1_flattened
        or torch.cuda.is_current_stream_capturing()
    ):
        return original(cache, ids)
    pool = backend.kv_layers._pool
    if not idle(pool):
        return original(cache, ids)
    p = parallel()
    mid = getattr(p.attn_cp_group, "_glm54_mid", None)
    if (
        mid is None
        or not mid.full
        or "rs" in mid.disabled
        or p.pp_size != 3
        or p.attn_cp_size != 8
        or p.pp_rank != 1
    ):
        return original(cache, ids)
    prefix = batch.extend_prefix_lens_cpu
    seq = batch.seq_lens_cpu
    index_seq = meta.indexer_seq_lens_cpu
    if not (
        prefix is not None
        and len(prefix) == 1
        and seq is not None
        and len(seq) == 1
        and int(seq[0]) == n
        and index_seq is not None
        and len(index_seq) == 1
        and int(index_seq[0]) == n
        and 3072 <= n - int(prefix[0]) <= 8192
    ):
        return original(cache, ids)
    # The second cycle reads the already completed first-cycle bank. This
    # branch runs only after the normal BF16 reuse table has been exhausted.
    cut = n if paired else int(prefix[0])
    rows = None
    if previous is not None and lid not in (26, 54):
        rows = previous.take(lid, cache, ids, cut, meta, pool)
    if rows is None:
        rows = original(cache, ids)
    else:
        key = (lid, (n - 1).bit_length())
        if key not in CHECKED or ENABLED == "all":
            ref = original(cache, ids)
            ok = torch.equal(rows.view(torch.uint8), ref.view(torch.uint8))
            if not ok or key not in CHECKED:
                print(
                    "METAINFER_GLM54_KV_LOOKAHEAD_MODE rank",
                    p.attn_cp_rank,
                    "layer",
                    lid,
                    "rows",
                    n,
                    "early",
                    cut,
                    "exact",
                    ok,
                    flush=True,
                )
            if not ok:
                DISABLED = True
                return ref
            CHECKED.add(key)
            del ref

    if lid not in (53, 81):
        # Do not cross the cycle boundary or spend time gathering rows
        # already retained by _glm54_first. Keep the router's wait path.
        source = lid + 1 - (28 if paired else 0)
        candidate = backend.kv_layers.read(source).key()
        if valid(candidate, ids):
            job = Job(lid + 1, candidate, ids, cut, meta, pool)
            batch._glm54_look = job
            mid.lookahead = weakref.ref(job)
    return rows

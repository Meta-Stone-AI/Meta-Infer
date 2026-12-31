"""Transfer static Step5 KV pools between prefill and decode workers."""
import json
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.mooncake.step5_heterogeneous import resolve_layout
from sglang.srt.disaggregation.utils import append_state_component

TARGET = ("swa", "step5_compressed_index_key", "block_scale", "step5_dsa_tail")
DECODE = TARGET + ("swa",) * 3


def prepare(args, pool, worker, mode):
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.step5_kv_pool import Step5TokenToKVPool
    if not envs.METAINFER_STEP5_ENABLE_HETEROGENEOUS_PD.get() or not isinstance(pool, Step5TokenToKVPool):
        raise ValueError("Step5 requires its heterogeneous static KV pool")
    drafts = tuple(r.token_to_kv_pool for r in worker._draft_model_runners()) if worker else ()
    # Match release get_pd_kv_cache_dtype_str. The runner's generic dtype
    # only describes non-FULL attention. Confirm storage before advertising it.
    from sglang.srt.runtime_context import get_model
    physical = "nvfp4" if pool.full_kv_nvfp4 else "fp8_e4m3" if pool.full_kv_fp8 else None
    if not physical or physical != get_model().kv_cache_dtype:
        raise ValueError("Step5 FULL KV storage differs from configured PD dtype")
    args.kv_cache_dtype_str = physical
    setup(args, pool, drafts, mode)


def setup(args, pool, drafts, mode):
    if mode not in ("prefill", "decode") or args.page_size != 64:
        raise ValueError("Invalid Step5 role or page size")
    need_mtp = mode == "decode" or args.pp_rank == 1
    if len(drafts) != (3 if need_mtp else 0):
        raise ValueError("Step5 requires three MTP SWA pools on tail and decode only")
    if args.num_draft_entries:
        raise ValueError("Only SWA draft pools are supported")
    full = list(pool.dsa_layer_ids)
    args.kv_layer_ids = full * 2
    if len(args.kv_layer_ids) != len(args.kv_data_ptrs):
        raise ValueError("Step5 FULL transfer expects K then V")
    for field in ("types", "sub_pools", "wire_keys", "data_ptrs", "data_lens",
                  "item_lens", "dim_per_tensor", "slice_outer_counts", "layer_ids",
                  "conv_shard_groups"):
        setattr(args, "state_" + field, [])
    args.mla_compression_ratios = args.swa_kv_cache_layout = args.dsa_index_k_token_bytes = None
    args.is_hybrid_mla_backend = args.kv_packable = False
    swa = [i for i, (_, window) in sorted(pool.layers_mapping.items(), key=lambda x:x[1]) if window]
    append_state_component(args, StateType.SWA, *pool.get_state_buf_infos(), layer_ids=swa*2)
    for name, triple in pool.get_pd_state_components():
        ids = (full * 2 if name == "block_scale" else
               [i for i in full for _ in range(3)] if name == "step5_dsa_tail" else full)
        append_state_component(args, StateType(name), *triple, layer_ids=ids)
    for i, draft in enumerate(drafts):
        if (draft.swa_layer_nums != 1 or pool.full_to_swa_index_mapping is None
                or draft.full_to_swa_index_mapping is not pool.full_to_swa_index_mapping):
            raise ValueError("Step5 MTP must share the target SWA page mapping")
        append_state_component(args, StateType.SWA, *draft.get_state_buf_infos(), layer_ids=[92+i]*2)
    if tuple(t.value for t in args.state_types) != (DECODE if need_mtp else TARGET):
        raise ValueError("Incorrect Step5 state ordering")
    args.state_window_tails = [None] * len(args.state_types)
    args.step5_heterogeneous = True


def check_wires(info, decode_wire):
    expected = [[k, None] for k in DECODE]
    if info.pp_size != 2 or info.state_wires != [expected[:4], expected] or decode_wire != expected:
        raise ValueError("Step5 requires target state on both stages and MTP on the last")


def ranks(manager, info):
    if (manager.attn_tp_size, manager.attn_cp_size, manager.pp_size, info.attn_tp_size,
        info.attn_cp_size, info.pp_size) != (8,1,1,1,4,2):
        raise ValueError("Step5 heterogeneous PD peer topology mismatch")
    info.target_tp_rank = 0
    info.target_tp_ranks = [0]
    info.target_cp_ranks = [(manager.kv_args.engine_rank % 8) // 2]
    info.target_pp_ranks = [0,1]
    info.required_dst_info_num = 2
    info.required_prefill_response_num = 2


def encode(args):
    if not getattr(args, "step5_heterogeneous", False):
        raise ValueError("Missing Step5 PD pool metadata")
    return json.dumps(dict(version=2, types=[t.value for t in args.state_types],
        page_size=args.page_size, kv_dtype=args.kv_cache_dtype_str, data_lens=args.state_data_lens,
        kv_data_lens=args.kv_data_lens, total_heads=args.total_kv_head_num)).encode()


def register(manager, peer):
    peer.step5_transfer_layout = None
    try:
        if not getattr(manager.kv_args, "step5_heterogeneous", False):
            raise ValueError("Step5 PD pool metadata is missing")
        plan = resolve_layout(manager.kv_args, peer, src_tp=manager.attn_tp_size,
                              pp_size=manager.pp_size, src_dcp=manager.dcp_size)
        if plan.head != manager.attn_cp_rank:
            raise ValueError("Step5 PD decode head reached the wrong CP rank")
        peer.step5_transfer_layout = plan
        return True, None
    except (ValueError, RuntimeError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return False, f"Invalid Step5 PD layout: {exc}"


def validate(plan, chunk, req, dst):
    if plan is None or req.dst_device_kv_indices is not None:
        raise ValueError("Step5 requires registered direct device pools")
    plan.full.check_indices(chunk.prefill_kv_indices, dst)
    if chunk.is_last_chunk:
        plan.check_state(chunk.state_indices, req.dst_state_indices)
        for slots in (chunk.state_indices[3], req.dst_state_indices[3]):
            if len(slots) != 1 or slots[0] <= 0:
                raise ValueError("Step5 requires exactly one live slot for each tail")


def send_state(sender, transfer, plan, chunk, req):
    for plane in plan.state:
        rc = sender.send(transfer, plane, chunk.state_indices[plane.source_component],
                         req.dst_state_indices[plane.destination_component], plan.head)
        if rc:
            return rc
    return 0

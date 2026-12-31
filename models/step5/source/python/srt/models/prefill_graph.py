"""Replay one Step5 CP4 NVFP4 routed FFN at a time.

Only the token-local computation and the per-layer CP collectives are
captured. KV, scheduling, position handling and token counts remain eager.
All ranks select the same bucket from the same global metadata. Every graph
copies the result out of the shared pool before the next graph runs.
"""
import logging
import os
from types import SimpleNamespace
import torch
from sglang.srt.layers.attention.step5.cp_transport import (
    gather_moe_nvfp4_direct, reduce_scatter_moe_output)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput

_LOG=logging.getLogger(__name__)
_AUDIT=int(os.environ.get("METAINFER_STEP5_FFN_GRAPH_CHECK_LEVEL","1"))
_BUCKETS=(160,255,320,448,576,768,1024,1280,1536,2048,2464)
_STATE={}

def op(moe, x, group, batch, out=None):
    current=torch.cuda.current_stream()
    side=moe.cp_shared_stream
    # Only change the 2464-row graph capture. Preserve the original eager reference.
    job=None
    if out is not None and x.shape[0]==2464:
        values=[]
        job=(side,moe.share_expert,values)
    else:
        side.wait_stream(current)
        with torch.cuda.stream(side):
            shared=moe.share_expert(x)
    gathered_x,sf,topk,_,_=gather_moe_nvfp4_direct(
        group,x,batch,moe.router,moe.experts.w13_input_scale_quant,shared_job=job)
    if job is not None:
        shared,=values
    from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import full_block_layer

    dispatch = StandardDispatchOutput(
        hidden_states=gathered_x, hidden_states_scale=sf, topk_output=topk
    )
    token = full_block_layer.set(moe.layer_id if x.shape[0] == 2464 else None)
    try:
        routed = moe.experts.run_moe_core(dispatch).hidden_states
    finally:
        full_block_layer.reset(token)
    if (
        job is not None
        and routed.shape == (9856, 4096)
        and group.world_size == 4
        and routed.stride(1) == 1
        and shared.is_contiguous()
        and out.is_contiguous()
        and shared.shape == out.shape == (2464, 4096)
        and routed.dtype == shared.dtype == out.dtype == torch.bfloat16
    ):
        from sglang.srt.layers.attention.step5.quantized_rs import _overlap_q6

        _LOG.info("Step5 fused Q6 shared layer=%d", moe.layer_id)
        return _overlap_q6(group, routed, shared, out, side)
    routed=reduce_scatter_moe_output(group,routed,use_fp8=True)
    current.wait_stream(side)
    shared.record_stream(current)
    return torch.add(shared,routed,out=out) if out is not None else shared+routed

class Arena:
    def __init__(self, x, stream):
        self.stream=stream
        self.input=x.new_empty((_BUCKETS[-1],4096))
        self.output=torch.empty_like(self.input)
        self.pool=torch.cuda.graph_pool_handle()
        self.graphs={}
        self.seen=set()
        self.n=0
        self.capture_on=torch.cuda.Stream(device=x.device) if not stream.cuda_stream else stream
    def replay(self,moe,x,group,bs,n):
        k=(moe.layer_id,bs)
        m=x.shape[0]
        assert n<=m
        z=self.input[:bs]
        dst=self.output[:bs]
        z[:n].copy_(x[:n])
        if n<bs:z[n:].zero_()
        g=self.graphs.get(k)
        original=None
        if g is None:
            f=SimpleNamespace(attn_cp_metadata=SimpleNamespace(
                per_rank_logical_token=[bs]*4,per_rank_actual_token=[bs]*4))
            if bs not in self.seen:
                torch.cuda.empty_cache()
            st=self.capture_on
            if st!=self.stream:st.wait_stream(self.stream)
            with torch.cuda.stream(st):
                # Initialize handles, collective workspaces and per-shape kernels.
                # The EP dynamic policy draws replica IDs from the device generator.
                # Let the replay consume the draw of the actual request exactly once.
                initial_rng=torch.cuda.get_rng_state(x.device)
                original=op(moe,z,group,f)
                after_rng=torch.cuda.get_rng_state(x.device)
                g=torch.cuda.CUDAGraph()
                g.capture_begin(pool=self.pool,capture_error_mode="thread_local")
                op(moe,z,group,f,out=dst)
                g.capture_end()
                torch.cuda.set_rng_state(initial_rng,x.device)
                self.graphs[k]=g
            if st!=self.stream:self.stream.wait_stream(st)
        g.replay()
        if original is not None:
            if bs==2464:
                same_rng=torch.equal(after_rng,torch.cuda.get_rng_state(x.device))
                exact=torch.equal(original.view(torch.int16),dst.view(torch.int16))
                _LOG.info("Step5 shared after pack layer=%d rows=%d exact=%d rng=%d",moe.layer_id,bs,exact,same_rng)
                if not (exact and same_rng):
                    raise RuntimeError(f"shared launch order mismatch at {k}")
            if _AUDIT and (bs not in self.seen or _AUDIT>1):
                assert torch.equal(after_rng,torch.cuda.get_rng_state(x.device)), "CP FFN graph RNG delta"
                diff=(original.float()-dst.float()).norm()/original.float().norm().clamp_min(1e-12)
                rel=float(diff)
                if self.n==0:
                    torch.cuda.set_rng_state(initial_rng,x.device)
                    second=op(moe,z,group,f)
                    jitter=float((original.float()-second.float()).norm()/original.float().norm().clamp_min(1e-12))
                    _LOG.info("Step5 CP FFN replay audit layer=%d rows=%d eager_eager=%.5g eager_graph=%.5g",moe.layer_id,bs,jitter,rel)
                if not rel<1.e-4:raise RuntimeError(f"CP FFN graph mismatch {k} relative L2 {rel}")
                _LOG.info("Step5 CP FFN checked layer=%d rows=%d rel=%.4g",moe.layer_id,bs,rel)
            self.seen.add(bs)
        self.n+=1
        if self.n in (1,500,5000,50000) or self.n%100000==0:
            _LOG.info("Step5 CP FFN replays=%d graphs=%d rows=%d",self.n,len(self.graphs),bs)
        out=torch.empty_like(x)
        out[:n].copy_(dst[:n])
        if n<m:out[n:].zero_()
        return out

def try_graph(moe,x,group,batch):
    if (group.world_size!=4 or x.ndim!=2 or x.shape[1]!=4096 or x.dtype!=torch.bfloat16
        or torch.cuda.is_current_stream_capturing() or not batch.forward_mode.is_extend()):
        return None
    lengths=batch.attn_cp_metadata.per_rank_logical_token or batch.attn_cp_metadata.per_rank_actual_token
    hi=max(lengths)
    if min(lengths)<96 or hi>_BUCKETS[-1]:return None
    bucket=next(h for h in _BUCKETS if h>=hi)
    stream=torch.cuda.current_stream()
    key=(id(group.device_group),stream.cuda_stream)
    # The capture path issues extra collectives. All CP ranks must use
    # the same batch-wide bucket and request count for this decision.
    if batch.batch_size != 1 and (
        key not in _STATE or (moe.layer_id, bucket) not in _STATE[key].graphs
    ):
        return None
    if key not in _STATE:_STATE[key]=Arena(x,stream)
    return _STATE[key].replay(moe,x,group,bucket,lengths[group.rank_in_group])

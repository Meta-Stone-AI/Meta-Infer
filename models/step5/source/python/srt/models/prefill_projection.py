"""SWA projections on CP4 prefill ranks. KV, CP and attention remain eager."""
import logging
import torch
from sglang.kernels.ops.attention.step5.qknorm_rope import step5_qknorm_rope
from .prefill_graph import _BUCKETS

_ARENAS={}
_LOG=logging.getLogger(__name__)

def _pre(mod,x,pos):
    qkv,_=mod.qkv_proj(x)
    g,_=mod.g_proj(x)
    q,k,v=step5_qknorm_rope(qkv,mod.q_norm.weight,mod.k_norm.weight,
        pos,mod.rotary_emb.cos_sin_cache,eps=mod.eps,num_kv_heads=mod.num_kv_heads,kv_write=None)
    return q,k,v,g

def _post(mod,o,g):
    data=mod._apply_head_gate(o,g)
    y,_=mod.o_proj(data.flatten(1))
    return (y,)


def _pre_into(mod, x, pos, out):
    """Run the same compiled QK norm directly into the graph arena."""
    from sglang.kernels.ops.attention.step5.cute.cute_utils import device_cache_key
    from sglang.kernels.ops.attention.step5.cute.qknorm_dispatch import compile_qknorm
    qkv,_=mod.qkv_proj(x)
    g,_=mod.g_proj(x)
    q,k,v,gout=out
    table=mod.rotary_emb.cos_sin_cache
    width=table.shape[1]
    n=x.shape[0]
    assert width in (64,192) and qkv.shape==(n,13824) and qkv.is_contiguous()
    assert mod.num_heads==64 and mod.num_kv_heads==4
    assert all(t.is_contiguous() and t.dtype==qkv.dtype for t in (q,k,v))
    cos,sin=table.split(width//2,dim=-1)
    compile_qknorm(width,device_cache_key(qkv.device),
        logical_q_heads=64,logical_kv_heads=4,store_cache=False,gate=False)(
        qkv,mod.q_norm.weight,mod.k_norm.weight,cos,sin,pos,
        q.view(n,-1),k.view(n,-1),v.view(n,-1),None,None,None,None,
        192,64,4,mod.eps,1.0)
    gout.copy_(g)


import triton
import triton.language as tl
from sglang.kernels.ops.attention.step5 import options as step5_options
from sglang.srt.layers.attention.step5.fast_nvfp4_projection import (
    FastNvfp4Projection, _amax_and_gemm_scale, mm_fp4, nvfp4_quantize)

@triton.jit
def _gate_and_amax(Attn, Gate, Y, Maxima, Rows, BLOCK:tl.constexpr):
    # The gating sigmoid is rounded to BF16 before multiplication, exactly as
    # in the existing step5 HEAD_GATE path. Each tile stays inside one row.
    p=tl.program_id(0)
    row=p//(12288//BLOCK)
    i=(p%(12288//BLOCK))*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(Attn+row*12288+i,row<Rows,other=0.).to(tl.float32)
    g=tl.load(Gate+row*64+i//192).to(tl.float32)
    gate=tl.sigmoid(g).to(Gate.dtype.element_ty).to(tl.float32)
    result=(x*gate).to(Y.dtype.element_ty)
    tl.store(Y+row*12288+i,result)
    tl.store(Maxima+p,tl.max(tl.abs(result.to(tl.float32)),0))

def _post_uses_fusion(mod, size):
    m=mod.o_proj.quant_method
    return (step5_options.HEAD_GATE and isinstance(m,FastNvfp4Projection)
            and m.mode=="amax" and m.recipe is None and size%16==0
            and (m.n,m.k)==(4096,12288) and mod.o_proj.bias is None
            and getattr(mod.o_proj,"tp_size",1)==1)

def _post_into(mod, data, partial, out):
    m=mod.o_proj.quant_method
    ag=torch.empty(1,device=data.device,dtype=torch.float32)
    alpha=torch.empty_like(ag)
    n=partial.numel()
    _amax_and_gemm_scale[(1,)](partial,m.w_global,ag,alpha,n,triton.next_power_of_2(n),num_warps=8)
    qa,s=nvfp4_quantize(data,ag,nvfp4_4over6=m.recipe)
    y=mm_fp4(qa,m.wt,s,m.st,alpha,backend="cutlass",out=out)
    assert y.data_ptr()==out.data_ptr()

class Projection:
    def __init__(self,x,stream):
        self.stream=stream
        self.pool=torch.cuda.graph_pool_handle()
        cap=_BUCKETS[-1]
        self.x=x.new_empty((cap,4096))
        self.pos=x.new_empty((cap,),dtype=torch.long)
        self.q=x.new_empty((cap,64,192))
        self.k=x.new_empty((cap,4,192))
        self.v=torch.empty_like(self.k)
        self.gate=x.new_empty((cap,64))
        self.o=x.new_empty((cap,64*192))
        self.maxima=torch.empty(cap*3,dtype=torch.float32,device=x.device)
        self.y=x.new_empty((cap,4096))
        self.graphs={}
        self.checked=set()
        self.n=0

    def replay(self,mod,forward_batch,positions,x):
        rows=x.size(0)
        size=next(n for n in _BUCKETS if rows<=n)
        # Never start a projection capture on a mixed request batch. Both
        # halves must be available before the attention call mutates KV.
        fused = _post_uses_fusion(mod, size)
        if forward_batch.batch_size != 1 and any(
            (mod.attn.layer_id, fn.__name__, size, enabled) not in self.graphs
            for fn, enabled in ((_pre, False), (_post, fused))
        ):
            return None
        def run(fn,inputs,target,*,fused_post=False):
            key=(mod.attn.layer_id,fn.__name__,size,fused_post)
            g=self.graphs.get(key)
            out=[t[:size] for t in target]
            if g is None:
                reference=fn(mod,*inputs)
                if fused_post:
                    original=mod._apply_head_gate(*inputs).view(size,-1)
                    if not torch.equal(original,self.o[:size]):
                        raise RuntimeError(f"Step5 fused gate mismatch {key}")
                    if not torch.equal(original.abs().amax().float(),self.maxima[:size*3].amax()):
                        raise RuntimeError(f"Step5 fused gate amax mismatch {key}")
                    _LOG.info("Step5 fused gate checked %s",key)
                g=torch.cuda.CUDAGraph()
                g.capture_begin(pool=self.pool,capture_error_mode='thread_local')
                if fn is _pre:
                    _pre_into(mod,*inputs,out)
                elif fused_post:
                    _post_into(mod,self.o[:size],self.maxima[:size*3],out[0])
                else:
                    for d,s in zip(out,fn(mod,*inputs)):
                        d.copy_(s)
                g.capture_end()
                self.graphs[key]=g
                g.replay()
                if key[1:] not in self.checked:
                    for a,b in zip(reference,out):
                        rel=float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1.e-12))
                        if not rel<1.e-4:raise RuntimeError(f"Step5 projection replay mismatch {key} {rel}")
                    self.checked.add(key[1:])
                    _LOG.info("Step5 CP projection checked %s",key)
            else:
                g.replay()
        self.x[:rows].copy_(x)
        self.pos[:rows].copy_(positions)
        if size>rows:
            self.x[rows:size].zero_()
            self.pos[rows:size].zero_()
        run(_pre,(self.x[:size],self.pos[:size]),(self.q,self.k,self.v,self.gate))
        attention=mod.attn(self.q[:rows],self.k[:rows],self.v[:rows],forward_batch,save_kv_cache=True)
        if fused and attention.is_contiguous() and attention.dtype==self.o.dtype:
            assert attention.numel()==rows*12288
            _gate_and_amax[(size*3,)](attention,self.gate,self.o,self.maxima,rows,4096,num_warps=8)
            # Only the initial graph check needs a padded, ungated reference.
            reference=None
            if (mod.attn.layer_id,_post.__name__,size,True) not in self.graphs:
                reference=attention.view(rows,-1)
                if size>rows:reference=torch.nn.functional.pad(reference,(0,0,0,size-rows))
            run(_post,(reference,self.gate[:size]),(self.y,),fused_post=True)
        else:
            self.o[:rows].copy_(attention.reshape(rows,-1))
            if size>rows:self.o[rows:size].zero_()
            # If layout changed after KV was written, finish eagerly rather
            # than capturing on a mixed batch or executing attention twice.
            if forward_batch.batch_size != 1 and (mod.attn.layer_id,_post.__name__,size,False) not in self.graphs:
                return _post(mod,self.o[:size],self.gate[:size])[0][:rows].clone()
            run(_post,(self.o[:size],self.gate[:size]),(self.y,))
        self.n+=1
        if self.n in (1,500,5000,50000) or self.n%100000==0:
            _LOG.info("Step5 CP projection replays=%d graphs=%d",self.n,len(self.graphs))
        return self.y[:rows].clone()

def try_swa(mod,batch,pos,x):
    if (mod.is_dsa or mod.qkv_gate_weight is not None or mod.num_heads!=64 or mod.num_kv_heads!=4
        or mod.head_dim!=192 or x.ndim!=2 or x.shape[1]!=4096 or x.dtype!=torch.bfloat16
        or not 96<=x.size(0)<=_BUCKETS[-1] or pos.shape!=(x.size(0),)
        or not batch.forward_mode.is_extend() or torch.cuda.is_current_stream_capturing()):
        return None
    stream=torch.cuda.current_stream()
    if stream.cuda_stream==0:return None
    key=(stream.cuda_stream,x.device)
    if key not in _ARENAS:_ARENAS[key]=Projection(x,stream)
    return _ARENAS[key].replay(mod,batch,pos,x)

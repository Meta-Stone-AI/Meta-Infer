"""Batch-local reuse of dequantized FP4 regions among Step5 target-verify rows."""
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.step5.fp4_kv import load_nvfp4_kv
from sglang.kernels.ops.attention.step5.sparse_sm120 import _sparse_attention_bf16,_merge_sparse_attention

@triton.jit
def _owners(P,C,Map,STRIDE:tl.constexpr,CAP:tl.constexpr,NSLOTS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);idx=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    live=(idx<CAP)&(idx<tl.load(C+row))
    value=tl.load(P+row*STRIDE+idx,mask=live,other=-1)
    phys=(value>>32).to(tl.int32)
    valid=live&(phys>=0)&(phys*8<NSLOTS)
    # Each live region publishes a valid current-forward source before any reader runs.
    tl.atomic_xchg(Map+phys,row*CAP+idx,mask=valid,sem='relaxed')

@triton.jit
def _remap_pack(P,C,Map,New,CAP:tl.constexpr,STRIDE:tl.constexpr,NSLOTS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);idx=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    live=(idx<CAP)&(idx<tl.load(C+row))
    value=tl.load(P+row*STRIDE+idx,mask=live,other=-1)
    phys=(value>>32).to(tl.int32)
    valid=live&(phys>=0)&(phys*8<NSLOTS)
    owner=tl.load(Map+phys,mask=valid,other=-1).to(tl.int64)
    tl.store(New+row*CAP+idx,tl.where(valid,(owner<<32)|(value&0xffffffff),-1),mask=idx<CAP)

@triton.jit
def _unpack(K,V,KS,VS,New,Orig,KO,VO,CAP:tl.constexpr,STRIDE:tl.constexpr,NSLOTS:tl.constexpr):
    idx=tl.program_id(0)
    row=idx//CAP;col=idx%CAP
    owner=(tl.load(New+idx)>>32).to(tl.int32)
    if owner==idx:
        phys=(tl.load(Orig+row*STRIDE+col)>>32).to(tl.int64)
        slots=phys*8+tl.arange(0,8)
        valid=(slots>=0)&(slots<NSLOTS)
        ch=tl.arange(0,256);safech=tl.where(ch<192,ch,0)
        k=load_nvfp4_kv(K,KS,slots,safech,valid,192)
        v=load_nvfp4_kv(V,VS,slots,safech,valid,192)
        dst=(idx*8+tl.arange(0,8))[:,None]*192+ch[None,:]
        tl.store(KO+dst,k,mask=ch[None,:]<192)
        tl.store(VO+dst,v,mask=ch[None,:]<192)

def run_batch(q,k,v,ks,vs,packed,counts,lengths,out,lse,scale,parts=16,buf=None):
    rows,heads,dim=q.shape;capacity=packed.shape[-1];slots=k.shape[0]
    assert heads==8 and dim==192 and k.shape[1:]==(1,96) and packed.ndim==2 and packed.stride(-1)==1 and counts.is_contiguous()
    if buf is None:buf={}
    key=(rows,capacity,slots)
    if key not in buf:
        dev=q.device
        buf[key]=(torch.empty((triton.cdiv(slots,8),),device=dev,dtype=torch.int32),
                  torch.empty((rows,capacity),device=dev,dtype=torch.int64),
                  torch.empty((2,rows*capacity*8,1,192),device=dev,dtype=torch.bfloat16))
    mapping,new,kv=buf[key]
    _owners[(rows,triton.cdiv(capacity,64))](packed,counts,mapping,packed.stride(0),capacity,slots,64,num_warps=2)
    _remap_pack[(rows,triton.cdiv(capacity,64))](packed,counts,mapping,new,capacity,packed.stride(0),slots,64,num_warps=2)
    _unpack[(rows*capacity,)](k,v,ks,vs,new,packed,kv[0],kv[1],capacity,packed.stride(0),slots,num_warps=4)
    temp=torch.empty((rows,heads,parts,dim),device=q.device,dtype=torch.float32)
    slse=torch.empty((rows,heads,parts),device=q.device,dtype=torch.float32)
    _sparse_attention_bf16[(rows,1,parts)](q,kv[0],kv[1],kv[0],kv[1],new,counts,lengths,temp,slse,
        0,0,0,capacity,capacity,rows*capacity*8,1,heads,dim,scale*1.4426950408889634,
        16,32,False,parts,num_warps=2,num_stages=1)
    _merge_sparse_attention[(rows*heads,)](temp,slse,out,lse,parts,dim,256,num_warps=4)


@triton.jit
def _copy_regions(K,V,KS,VS,P,C,L,New,KO,VO,CAP:tl.constexpr,STRIDE:tl.constexpr,NSLOTS:tl.constexpr,BREG:tl.constexpr):
    row=tl.program_id(0);reg=tl.program_id(1)*BREG+tl.arange(0,BREG)
    val=tl.load(P+row*STRIDE+reg,mask=(reg<CAP)&(reg<tl.load(C+row)),other=-1)
    phys=val>>32
    live=(reg<CAP)&(reg<tl.load(C+row))&(phys>=0)&(phys*8<NSLOTS)
    local=row*CAP+reg
    tl.store(New+row*CAP+reg,tl.where(live,(local.to(tl.int64)<<32)|(val&0xffffffff),-1),mask=reg<CAP)
    tok=tl.program_id(1)*(8*BREG)+tl.arange(0,8*BREG)
    idx=tok//8
    p=tl.load(P+row*STRIDE+idx,mask=(idx<CAP)&(idx<tl.load(C+row)),other=-1)
    slot=(p>>32)*8+(tok&7)
    valid=(idx<CAP)&(idx<tl.load(C+row))&(slot>=0)&(slot<NSLOTS)&(((p&0xffffffff)+(tok&7))<tl.load(L+row))
    if tl.sum(valid.to(tl.int32),0)>0:
        ch=tl.arange(0,256);safe=tl.where(ch<192,ch,0)
        kk=load_nvfp4_kv(K,KS,slot,safe,valid,192)
        vv=load_nvfp4_kv(V,VS,slot,safe,valid,192)
        dest=((row*CAP*8+tok)*192)[:,None]+ch[None,:]
        mask=(idx[:,None]<CAP)&(ch[None,:]<192)
        tl.store(KO+dest,kk,mask=mask);tl.store(VO+dest,vv,mask=mask)

def staged_attention(q,k,v,ks,vs,packed,counts,lengths,out,lse,scale,mode,buf=None):
    rows,heads,dim=q.shape;cap=packed.shape[1];slots=k.shape[0];parts=16 if rows<=32 else 8
    if mode<0:
        return run_batch(q,k,v,ks,vs,packed,counts,lengths,out,lse,scale,parts,buf)
    if buf is None:buf={}
    key=(rows,cap,slots,mode)
    if key not in buf:
        buf[key]=(torch.empty((rows,cap),device=q.device,dtype=torch.int64),
                  torch.empty((2,rows*cap*8,1,192),device=q.device,dtype=torch.bfloat16))
    new,kv=buf[key]
    _copy_regions[(rows,triton.cdiv(cap,mode))](k,v,ks,vs,packed,counts,lengths,new,kv[0],kv[1],cap,packed.stride(0),slots,mode,num_warps=4)
    partial=torch.empty((rows,heads,parts,dim),device=q.device,dtype=torch.float32)
    ps=torch.empty((rows,heads,parts),device=q.device,dtype=torch.float32)
    _sparse_attention_bf16[(rows,1,parts)](q,kv[0],kv[1],kv[0],kv[1],new,counts,lengths,partial,ps,0,0,0,cap,cap,rows*cap*8,1,heads,dim,scale*1.4426950408889634,16,32,False,parts,num_warps=2,num_stages=1)
    _merge_sparse_attention[(rows*heads,)](partial,ps,out,lse,parts,dim,256,num_warps=4)


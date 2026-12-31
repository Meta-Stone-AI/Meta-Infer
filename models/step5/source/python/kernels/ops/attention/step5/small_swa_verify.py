"""Small-grouped-query causal SWA for Step5 target verify, page size 64, one KV head per TP rank."""
import torch
import triton
import triton.language as tl

@triton.jit
def _partial(Q,K,V,Table,Lengths,Cu,Part,Lse,table_stride,scale,
             BATCH:tl.constexpr,ROWS:tl.constexpr,HEADS:tl.constexpr,D:tl.constexpr,
             LEFT:tl.constexpr,PAGE:tl.constexpr,SPLITS:tl.constexpr,M:tl.constexpr,N:tl.constexpr,DD:tl.constexpr,
             PACKED_BYTES:tl.constexpr,KEY_PAGES:tl.constexpr,TABLE_WIDTH:tl.constexpr):
    b=tl.program_id(0); part=tl.program_id(1); grouping=tl.program_id(2)
    start=tl.load(Cu+b); qr=tl.load(Cu+b+1)-start
    length=tl.load(Lengths+b)
    rm=grouping*M+tl.arange(0,M); qidx=rm//HEADS; head=rm%HEADS
    d=tl.arange(0,DD); nk=tl.arange(0,N)
    # All queries share most of their 512-token tail.
    pos=tl.maximum(length-qr-LEFT,0)+part*N+nk
    kv_valid=pos<length
    page=tl.load(Table+b*table_stride+pos//PAGE,
                 mask=kv_valid & (pos//PAGE<TABLE_WIDTH),other=0).to(tl.int64)
    slot=page*PAGE+pos%PAGE
    q=tl.load(Q+((start+qidx)*HEADS+head)[:,None]*D+d[None,:],mask=(qidx[:,None]<qr)&(d[None,:]<D),other=0.0)
    if PACKED_BYTES:
        # Reproduce the FP8 restoration path's BF16 rounding in registers.
        # Slot zero and invalid pages have zero data and zero scale.
        cache_valid = kv_valid & (page > 0) & (page < KEY_PAGES)
        offset = slot * PACKED_BYTES
        key_scale = tl.load(
            (K + offset + D).to(tl.pointer_type(tl.float32)),
            mask=cache_valid, other=0.0,
        )
        value_scale = tl.load(
            (V + offset + D).to(tl.pointer_type(tl.float32)),
            mask=cache_valid, other=0.0,
        )
        in_bounds = cache_valid[:, None] & (d[None, :] < D)
        key_bytes = tl.load(K + offset[:, None] + d[None, :], mask=in_bounds, other=0)
        value_bytes = tl.load(V + offset[:, None] + d[None, :], mask=in_bounds, other=0)
        k = (key_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
             * key_scale[:, None]).to(tl.bfloat16)
        v = (value_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
             * value_scale[:, None]).to(tl.bfloat16)
    else:
        k=tl.load(K+slot[:,None]*D+d[None,:],mask=kv_valid[:,None]&(d[None,:]<D),other=0.0)
        v=tl.load(V+slot[:,None]*D+d[None,:],mask=kv_valid[:,None]&(d[None,:]<D),other=0.0)
    scores=tl.dot(q,tl.trans(k))*scale
    qpos=length-qr+qidx
    valid=kv_valid[None,:] & (pos[None,:]<=qpos[:,None]) & (pos[None,:]>=qpos[:,None]-LEFT) & (qidx[:,None]<qr)
    scores=tl.where(valid,scores,-float('inf'))
    mx=tl.max(scores,1)
    prob=tl.exp(scores-tl.where(mx==-float('inf'),0.0,mx)[:,None])
    den=tl.sum(prob,1)
    acc=tl.dot(prob.to(tl.bfloat16),v)
    flat=((b*SPLITS+part)*(ROWS*HEADS)+rm)
    tl.store(Part+flat[:,None]*D+d[None,:],acc/tl.maximum(den,1e-20)[:,None],mask=(rm[:,None]<ROWS*HEADS)&(d[None,:]<D))
    tl.store(Lse+flat,mx+tl.log(tl.maximum(den,1e-20)),mask=rm<ROWS*HEADS)

@triton.jit
def _combine(Part,Lse,Out,Cu,Gate,ROWS:tl.constexpr,HEADS:tl.constexpr,D:tl.constexpr,S:tl.constexpr,SS:tl.constexpr,DD:tl.constexpr,GATED:tl.constexpr):
    b=tl.program_id(0); r=tl.program_id(1)
    s=tl.arange(0,SS); d=tl.arange(0,DD)
    flat=(b*S+s)*(ROWS*HEADS)+r
    lse=tl.load(Lse+flat,mask=s<S,other=-float('inf'))
    m=tl.max(lse,0)
    a=tl.exp(lse-tl.where(m==-float('inf'),0.,m))
    a=a/tl.maximum(tl.sum(a,0),1e-20)
    y=tl.load(Part+flat[:,None]*D+d[None,:],mask=(s[:,None]<S)&(d[None,:]<D),other=0.)
    o=tl.sum(y*a[:,None],0)
    base=tl.load(Cu+b); qr=tl.load(Cu+b+1)-base
    dest=base*HEADS+r
    if GATED:
        gate=tl.load(Gate+dest,mask=r<qr*HEADS,other=0)
        # Match sigmoid->BF16, attention->BF16, then multiply.
        o=o.to(tl.bfloat16).to(tl.float32)*tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out+dest*D+d,o,mask=(r<qr*HEADS)&(d<D))

def small_swa(q,k,v,table,lengths,cu,left,scale,*,head_gate=None,out=None,rows=4,block_m=16,block_n=64,warps=4):
    h,d=q.shape[-2:];bs=lengths.numel()
    assert (h,d)==(8,192) and k.is_contiguous() and v.is_contiguous() and q.is_contiguous()
    packed_bytes = k.shape[-1] if k.dtype == torch.uint8 else 0
    assert k.shape[-3:] == (64, 1, packed_bytes or d) and left in (511, 512)
    assert v.shape == k.shape and v.dtype == k.dtype
    assert packed_bytes == 0 or packed_bytes == 208
    assert q.shape[0]==bs*rows and table.stride(1)==1 and cu.numel()==bs+1
    if rows==4 and head_gate is not None and packed_bytes==208 and block_m==16 and warps==4 and block_n==(32 if bs<=4 else 64):
        block_m,warps={12: (32, 4)}.get(bs,(16,4))
    parts=triton.cdiv(left+rows,block_n)
    part=torch.empty((bs,parts,rows*h,d),device=q.device,dtype=torch.float32)
    lse=torch.empty((bs,parts,rows*h),device=q.device,dtype=torch.float32)
    if out is None:out=torch.empty_like(q)
    _partial[(bs,parts,triton.cdiv(rows*h,block_m))](q,k,v,table,lengths,cu,part,lse,table.stride(0),scale,bs,rows,h,d,left,64,parts,block_m,block_n,256,
        packed_bytes,k.shape[0],table.shape[1],num_warps=warps)
    _combine[(bs,rows*h)](part,lse,out,cu,head_gate,rows,h,d,parts,triton.next_power_of_2(parts),256,head_gate is not None,num_warps=2)
    return out


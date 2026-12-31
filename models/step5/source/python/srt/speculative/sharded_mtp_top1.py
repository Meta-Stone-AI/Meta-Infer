"""Stable local vocabulary maximum with global token-index tie breaking."""
import torch,triton,triton.language as tl
import torch.distributed as dist

@triton.jit
def _partial(X,Out,STRIDE,N:tl.constexpr,OFFSET:tl.constexpr,LIMIT:tl.constexpr,P:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);p=tl.program_id(1);j=p*B+tl.arange(0,B);m=(j<N)&(OFFSET+j<LIMIT)
    x=tl.load(X+row*STRIDE+j,m,-float('inf')).to(tl.float32)
    x=tl.where(x==x,x,-1e30);x=tl.where(x==0.,0.,x)
    best=tl.max(x,axis=0);bestj=tl.min(tl.where(m&(x==best),OFFSET+j,2147483647),axis=0)
    bits=best.to(tl.uint32,bitcast=True)
    ascending=tl.where(bits>>31!=0,~bits,bits^0x80000000).to(tl.uint32)
    signed=(ascending^0x80000000).to(tl.int32,bitcast=True).to(tl.int64)
    key=(signed<<32) | (0xffffffff-bestj.to(tl.int64))
    tl.store(Out+row*P+p,key)
@triton.jit
def _collapse(X,Y,P:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,B);keys=tl.load(X+row*P+j,j<P,other=-9223372036854775807)
    tl.store(Y+row,tl.max(keys,axis=0))
@triton.jit
def _decode(Key,IDs,P,ROWS,B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B);v=tl.load(Key+j,j<ROWS,0)
    tl.store(IDs+j,0xffffffff-(v&0xffffffff),j<ROWS);tl.store(P+j,1.,j<ROWS)
def sharded_top1(x,offset,limit,group):
    m,n=x.shape;tiles=triton.cdiv(n,2048)
    part=torch.empty((m,tiles),device=x.device,dtype=torch.int64);key=torch.empty(m,device=x.device,dtype=torch.int64)
    _partial[(m,tiles)](x,part,x.stride(0),n,offset,limit,tiles,2048,num_warps=4)
    _collapse[(m,)](part,key,tiles,triton.next_power_of_2(tiles),num_warps=1)
    dist.all_reduce(key,op=dist.ReduceOp.MAX,group=group)
    ids=torch.empty((m,1),device=x.device,dtype=torch.int64);p=torch.empty((m,1),device=x.device,dtype=torch.float32)
    _decode[(triton.cdiv(m,32),)](key,ids,p,m,32,num_warps=1)
    return p,ids


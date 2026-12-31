import torch,triton
import triton.language as tl

@triton.jit
def _fast_quant(X,Y,S,K:tl.constexpr,BK:tl.constexpr):
    row=tl.program_id(0);c=tl.arange(0,BK)
    v=tl.load(X+row*K+c,mask=c<K,other=0).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(v),0),1e-12)/448.
    tl.store(S+row,scale);tl.store(Y+row*K+c,tl.minimum(tl.maximum(v*(1.0/scale),-448.),448.).to(tl.float8e4nv),mask=c<K)

@triton.jit
def _split(A,W,AS,WS,Partial,O,
          ROWS:tl.constexpr,N:tl.constexpr,K:tl.constexpr,M:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,PARTS:tl.constexpr):
    nb=tl.program_id(0); mb=tl.program_id(1);split=tl.program_id(2)
    m=mb*M+tl.arange(0,M);n=nb*BN+tl.arange(0,BN)
    ks=split*BK+tl.arange(0,BK)
    acc=tl.full((M,BN),0,tl.float32)
    for j in range(tl.cdiv(K,PARTS*BK)):
        k=ks+j*PARTS*BK
        a=tl.load(A+m[:,None]*K+k[None,:],mask=(m[:,None]<ROWS)&(k[None,:]<K),other=0.)
        b=tl.load(W+n[:,None]*K+k[None,:],mask=(n[:,None]<N)&(k[None,:]<K),other=0.)
        acc=tl.dot(a,tl.trans(b),acc)
    if PARTS==1:
        sa=tl.load(AS+m,mask=m<ROWS,other=0)
        sb=tl.load(WS+n,mask=n<N,other=0)
        tl.store(O+m[:,None]*N+n[None,:],acc*sa[:,None]*sb[None,:],mask=(m[:,None]<ROWS)&(n[None,:]<N))
    else:
        tl.store(Partial+(split*ROWS+m[:,None])*N+n[None,:],acc,mask=(m[:,None]<ROWS)&(n[None,:]<N))

@triton.jit
def _reduce(Partial,O,AS,WS,N:tl.constexpr,ROWS:tl.constexpr,PARTS:tl.constexpr,T:tl.constexpr):
    row=tl.program_id(0); n=tl.program_id(1)*T+tl.arange(0,T);s=tl.arange(0,PARTS)
    p=tl.load(Partial+(s[:,None]*ROWS+row)*N+n[None,:],mask=n[None,:]<N,other=0.)
    v=tl.sum(p,0)*tl.load(AS+row)*tl.load(WS+n,mask=n<N,other=0.)
    tl.store(O+row*N+n,v,mask=n<N)
def quant(x):
    r,k=x.shape;f=torch.empty_like(x,dtype=torch.float8_e4m3fn);s=torch.empty((r,1),device=x.device,dtype=torch.float32)
    _fast_quant[(r,)](x,f,s,k,triton.next_power_of_2(k),num_warps=8 if k>=4096 else 4)
    return f,s
def gemm(a,w,s,sw,*,parts,n,k,warps=4,block_m=16,stages=2):
    m,depth=a.shape; num=w.shape[0]
    out=torch.empty((m,num),device=a.device,dtype=torch.bfloat16)
    temp=torch.empty((parts,m,num),device=a.device,dtype=torch.float32) if parts>1 else out
    _split[(triton.cdiv(num,n),triton.cdiv(m,block_m),parts)](a,w,s,sw,temp,out,m,num,depth,block_m,n,k,parts,num_warps=warps,num_stages=stages)
    if parts>1:_reduce[(m,triton.cdiv(num,128))](temp,out,s,sw,num,m,parts,128,num_warps=4)
    return out


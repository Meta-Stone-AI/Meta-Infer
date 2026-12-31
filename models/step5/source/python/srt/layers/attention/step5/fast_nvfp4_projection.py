"""SM120 W4A4 with a fused activation amax and precomputed weight dequantization."""
import torch
import triton
import triton.language as tl
import logging

_seen_dispatch=set()

from flashinfer import mm_fp4,nvfp4_quantize
from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config

@triton.jit
def _amax_blocks(X, S, N, BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    v=tl.load(X+i,i<N,other=0.).to(tl.float32)
    tl.store(S+tl.program_id(0),tl.max(tl.abs(v),0))

@triton.jit
def _amax_and_gemm_scale(S, WG, AG, ALPHA, N, BLOCK:tl.constexpr):
    i=tl.arange(0,BLOCK)
    amax=tl.maximum(tl.max(tl.load(S+i,i<N,other=0.),0),1e-12)
    a=tl.div_rn(2688.,amax)
    tl.store(AG,a)
    tl.store(ALPHA,tl.div_rn(1.,a*tl.load(WG)))

@triton.jit
def _row_rescale(X,S,Y,N:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);j=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK);mask=j<N
    y=tl.load(X+row*N+j,mask,other=0.).to(tl.float32)*tl.load(S+row)
    tl.store(Y+row*N+j,y,mask)

def dense_scale(x,weight_scale):
    n=x.numel();tiles=triton.cdiv(n,4096)
    partial=torch.empty(tiles,device=x.device,dtype=torch.float32)
    ag=torch.empty(1,device=x.device,dtype=torch.float32);alpha=torch.empty_like(ag)
    _amax_blocks[(tiles,)](x,partial,n,4096,num_warps=8)
    _amax_and_gemm_scale[(1,)](partial,weight_scale,ag,alpha,tiles,triton.next_power_of_2(tiles),num_warps=8)
    return ag,alpha

class FastNvfp4Projection:
    def __init__(self,w,mode='amax',optimize_scale=False):
        self.n,self.k=w.shape
        self.mode=mode
        self.recipe=NVFP44Over6Config(err_mode='MSE') if optimize_scale else None
        self.w_global=(2688./w.abs().amax().float().clamp_min(1e-12)).view(1)
        self.w_dequant=self.w_global.reciprocal()
        self.row_base=torch.full_like(self.w_global,1./2688.)
        q,s=nvfp4_quantize(w.contiguous(),self.w_global,nvfp4_4over6=self.recipe)
        self.wt,self.st=q.T,s.T
    def process_weights_after_loading(self,layer):
        return None
    def apply(self,layer,x,bias=None):
        shape=x.shape[:-1];a=x.reshape(-1,self.k).contiguous();rows=len(a)
        if not rows:return x.new_empty((*shape,self.n))
        if rows%16:a=torch.nn.functional.pad(a,(0,0,0,16-rows%16))
        if self.mode=='row':
            qa,scales,row_scale=nvfp4_quantize(a,self.row_base,per_token_activation=True,nvfp4_4over6=self.recipe)
            raw=mm_fp4(qa,self.wt,scales,self.st,self.w_dequant,backend='cutlass')
            out=torch.empty_like(raw)
            _row_rescale[(len(a),triton.cdiv(self.n,256))](raw,row_scale,out,self.n,256)
        else:
            global_scale,alpha=dense_scale(a,self.w_global)
            qa,scales=nvfp4_quantize(a,global_scale,nvfp4_4over6=self.recipe)
            out=mm_fp4(qa,self.wt,scales,self.st,alpha,backend='cutlass')
        key=(self.mode,self.recipe is not None,self.n,self.k)
        if key not in _seen_dispatch:
            _seen_dispatch.add(key)
            logging.getLogger(__name__).info("Step5 dense NVFP4 prefill active mode=%s mse=%s N=%d K=%d rows=%d",*key,rows)
        out=out[:rows]
        if bias is not None:out=out+bias
        return out.reshape(*shape,self.n)


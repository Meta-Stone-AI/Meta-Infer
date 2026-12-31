"""Native W4A4 dense prefill with per-tensor global and block-local NVFP4 scales."""
import torch
from flashinfer import mm_fp4,nvfp4_quantize
class Step5PrefillNvfp4Linear:
    def __init__(self,w):
        self.n,self.k=w.shape
        self.w_global=(2688.0/w.abs().amax().float().clamp_min(1e-12)).view(1)
        pack,sf=nvfp4_quantize(w.contiguous(),self.w_global)
        self.wt,self.sf_t=pack.T,sf.T
    def process_weights_after_loading(self,layer):
        return None
    def apply(self,layer,x,bias=None):
        shape=x.shape[:-1];a=x.reshape(-1,self.k).contiguous();rows=a.shape[0]
        if not rows:return x.new_empty((*shape,self.n),dtype=torch.bfloat16)
        if rows%16:a=torch.nn.functional.pad(a,(0,0,0,16-rows%16))
        # Quantize relative to the actual activation range of each forward.
        global_scale=(2688.0/a.abs().amax().float().clamp_min(1e-12)).view(1)
        qa,sa=nvfp4_quantize(a,global_scale)
        result=mm_fp4(qa,self.wt,sa,self.sf_t,(global_scale*self.w_global).reciprocal(),backend='cutlass')[:rows]
        if bias is not None:result=result+bias
        return result.reshape(*shape,self.n)
def convert(module):
    w=getattr(module,'weight',None)
    if w is None or w.dtype!=torch.bfloat16 or w.ndim!=2 or not w.is_cuda:return False
    n,k=w.shape
    if n%128 or k%128:return False
    from .fast_nvfp4_projection import FastNvfp4Projection
    module.quant_method=FastNvfp4Projection(w.data,'amax',False)
    module.weight=torch.nn.Parameter(torch.empty(0,dtype=w.dtype,device=w.device),requires_grad=False)
    return True


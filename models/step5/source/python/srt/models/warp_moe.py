"""SM120 eight-column NVFP4 MoE experiment. Materialize MMA fragments once."""
import ctypes
import functools
import logging
import os
from pathlib import Path

import torch


_MODE=int(os.environ.get("METAINFER_STEP5_WARP_MOE_CONFIG_ID","-1"))
_seen_shapes=set()


def prepare(layer):
    if _MODE<0:
        return
    if (os.environ.get("METAINFER_STEP5_ENABLE_EXPERT_BALANCING")!="1" or layer.w2_weight.shape!=(52,4096,768)
            or layer.w13_weight.dtype!=torch.uint8 or torch.cuda.get_device_capability(layer.w13_weight.device)!=(12,0)
            or not (0<=_MODE%16<=7 and 0<=_MODE//16<=7)):
        raise ValueError("Unsupported warp kernel deployment")
    if getattr(layer.w13_weight,"_step5_warp_ready",False):
        raise ValueError("Attempt to pack a live Step5 weight twice")
    for a,b in ((layer.w13_weight,layer.w13_blockscale_swizzled),(layer.w2_weight,layer.w2_blockscale_swizzled)):
        w,s=pack(a,b)
        ow,osf=unpack(w,s)
        if not (torch.equal(ow.view(torch.uint8),a.view(torch.uint8)) and
                torch.equal(osf.view(torch.uint8),b.view(torch.uint8))):
            raise ValueError("Weight or scale permutation is not reversible")
        a.data.copy_(w)
        b.data.copy_(s)
        del w,s,ow,osf
    layer.w13_weight._step5_warp_ready=True


@functools.lru_cache(maxsize=None)
def _scratch(device,stream):
    # Scratch is not read outside the five kernels in this single-stream call.
    return workspace(device)


def serving(params,ids,x,weights,y,rank):
    if _MODE<0:
        raise ValueError("The warp layout requires an active kernel")
    if x.shape[0] not in _seen_shapes:
        _seen_shapes.add(x.shape[0])
        logging.getLogger(__name__).info("Step5 warp projection active with mode %d, M=%d",_MODE,x.shape[0])
    scratch=_scratch(x.device,torch.cuda.current_stream(x.device).cuda_stream)
    return run(params,ids,x,weights,y,rank,scratch,_MODE)


@functools.lru_cache(maxsize=1)
def entry():
    lib=ctypes.CDLL(str(Path(__file__).with_name("warp_moe.so.cuda")))
    fn=lib.swarp
    fn.argtypes=[ctypes.c_void_p]*14+[ctypes.c_int]*4+[ctypes.c_void_p]
    fn.restype=ctypes.c_int
    lib.scratch_bytes.restype=ctypes.c_int
    return fn,lib.scratch_bytes()


def pack(w,sf):
    """pack A fragments and associated SFA. Input SF uses 128x4 swizzling."""
    e,n,k8=w.view(torch.long).shape
    assert 0<e<=52 and n%128==0 and (n,k8) in ((3072,256),(4096,96))
    kb=k8//4
    assert w.is_contiguous() and sf.is_contiguous() and sf.numel()*sf.element_size()==e*n*kb*4
    weights=w.view(torch.int32).view(e,n//16,8,2,kb,2,4)
    # lane = 4*(row//2)+subgroup. A fragment order is lo-even,
    # lo-odd, hi-even, hi-odd. Output registers hold pairs of columns.
    weights=weights.permute(0,1,4,2,6,5,3).contiguous().view(w.dtype).reshape_as(w)
    scales=sf.view(torch.int32).view(e,n//128,kb,32,4)
    scales=scales.permute(0,1,4,3,2).reshape(e,n//16,16,kb)
    scales=scales.transpose(-1,-2).contiguous().view(sf.dtype).reshape_as(sf)
    return weights,scales


def unpack(w,sf):
    """Invert the one-time permutation for a reference or fallback path."""
    e,n,k8=w.view(torch.long).shape
    kb=k8//4
    orig=w.view(torch.int32).view(e,n//16,kb,8,4,2,2).permute(0,1,3,6,2,5,4)
    s=sf.view(torch.int32).view(e,n//16,kb,16).transpose(-1,-2)
    s=s.reshape(e,n//128,4,32,kb).permute(0,1,4,3,2)
    return orig.contiguous().view(w.dtype).reshape_as(w),s.contiguous().view(sf.dtype).reshape_as(sf)


def raw(params):
    return (params['fc1_expert_weights'],params['fc2_expert_weights'],
            *params['quant_scales'],params['swiglu_limit'])


def make_packed(params):
    w1,w2,i1,s1,a1,i2,s2,a2,lim=raw(params)
    w1,s1=pack(w1,s1)
    w2,s2=pack(w2,s2)
    return w1,w2,i1,s1,a1,i2,s2,a2,lim


def workspace(device):
    return torch.empty((entry()[1],),dtype=torch.uint8,device=device)


def run(params,ids,x,weights,y,rank,scratch,mode):
    m=x.shape[0]
    width=params[0].shape[0]
    assert m<=96 and x.shape==(m,4096) and ids.shape==weights.shape==(m,8)
    assert y.shape==x.shape and y.dtype==x.dtype==torch.bfloat16
    assert ids.dtype==torch.int32 and weights.dtype==torch.float32
    assert 0<=rank<8 and params[2].numel()==params[5].numel()==1
    assert all(t.dtype==torch.float32 and t.numel()==width for t in (params[4],params[7],params[8]))
    fn,size=entry()
    assert scratch.numel()>=size
    ts=(x,ids,weights,y,*params,scratch)
    assert len(ts)==14 and all(t.is_contiguous() and t.device==x.device and t.is_cuda for t in ts)
    err=fn(*(t.data_ptr() for t in ts),m,rank*width,width,mode,torch.cuda.current_stream(x.device).cuda_stream)
    if err:
        raise RuntimeError(f"Step5 warp MoE CUDA error {err}")
    return y

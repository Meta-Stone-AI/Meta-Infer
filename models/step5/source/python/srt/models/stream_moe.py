"""Panel-interleaved NVFP4 weights for the Step5 verification kernel."""
import ctypes
import functools
import logging
import os
from pathlib import Path

import torch
if __package__:
    from . import warp_moe as wm
else:
    import warp_moe as wm

_MODE=int(os.environ.get("METAINFER_STEP5_STREAM_MOE_CONFIG_ID","-1"))
_seen=set()


def pack(a,b):
    w,s=wm.pack(a,b)
    e,n,k8=w.view(torch.long).shape
    kb=k8//4
    paired=2 if n==3072 else 1
    def aligned(x,stride):
        return x.view(torch.int32).view(e,paired,-1,kb,stride).permute(0,2,3,1,4).flatten(3)
    z=torch.cat([aligned(w,128),aligned(s,16)],-1).flatten()
    prefix=w.numel()*w.element_size()//4
    return z[:prefix].view(a.dtype).view_as(a),z[prefix:].view(b.dtype).view_as(b)


def unpack(w,sf):
    e,n,k8=w.view(torch.long).shape
    kb=k8//4
    paired=2 if n==3072 else 1
    assert w.data_ptr()+w.numel()*w.element_size()==sf.data_ptr()
    z=torch.cat([w.view(torch.int32).flatten(),sf.view(torch.int32).flatten()])
    z=z.view(e,n//(16*paired),kb,144*paired)
    def unpanel(x,t):
        return x.unflatten(-1,(paired,-1)).permute(0,3,1,2,4).contiguous().view(t.dtype).view_as(t)
    a,b=z.split((128*paired,16*paired),dim=-1)
    return wm.unpack(unpanel(a,w),unpanel(b,sf))


def prepare(layer):
    if _MODE<0:return
    if (os.environ.get("METAINFER_STEP5_ENABLE_EXPERT_BALANCING")!="1" or layer.w2_weight.shape!=(52,4096,768)
            or layer.w13_weight.dtype!=torch.uint8 or torch.cuda.get_device_capability(layer.w13_weight.device)!=(12,0)
            or not (_MODE==405)
            or getattr(layer.w13_weight,"_step5_warp_ready",False)):
        raise ValueError("Bad stream kernel setup for Step5")
    for a,b in ((layer.w13_weight,layer.w13_blockscale_swizzled),(layer.w2_weight,layer.w2_blockscale_swizzled)):
        w,s=pack(a,b)
        ow,oss=unpack(w,s)
        if not (torch.equal(ow.view(torch.uint8),a.view(torch.uint8)) and
                torch.equal(oss.view(torch.uint8),b.view(torch.uint8))):
            raise ValueError("Irreversible NVFP4 panel packing")
        a.data=w
        b.data=s
        del w,s,ow,oss
    layer.w13_weight._step5_warp_ready=True


@functools.lru_cache(None)
def entry():
    lib = ctypes.CDLL(str(Path(__file__).with_name("stream_moe_c26.so.cuda")))
    fn=lib.swarp
    fn.argtypes=[ctypes.c_void_p]*14+[ctypes.c_int]*4+[ctypes.c_void_p]
    fn.restype=ctypes.c_int
    lib.scratch_bytes.restype=ctypes.c_int
    return fn,lib.scratch_bytes()


def make_packed(params):
    w1,w2,i1,s1,a1,i2,s2,a2,lim=wm.raw(params)
    w1,s1=pack(w1,s1)
    w2,s2=pack(w2,s2)
    return w1,w2,i1,s1,a1,i2,s2,a2,lim


def workspace(device):
    return torch.empty((entry()[1],),dtype=torch.uint8,device=device)


@functools.lru_cache(None)
def _scratch(device,stream):
    return workspace(device)


def serving(params,ids,x,weights,y,rank):
    if _MODE<0:raise ValueError("Missing SM120 NVFP4 stream mode")
    if x.shape[0] not in _seen:
        _seen.add(x.shape[0])
        logging.getLogger(__name__).info("Step5 panel projection active with mode %d, M=%d",_MODE,x.shape[0])
    scratch=_scratch(x.device,torch.cuda.current_stream(x.device).cuda_stream)
    return run(params,ids,x,weights,y,rank,scratch,_MODE)


def run(params,ids,x,weights,y,rank,scratch,mode):
    m=x.shape[0]
    width=params[0].shape[0]
    assert m <= 104 and x.shape == (m, 4096) and ids.shape == weights.shape == (m, 8)
    assert y.shape==x.shape and y.dtype==x.dtype==torch.bfloat16
    assert ids.dtype==torch.int32 and weights.dtype==torch.float32
    assert 0<=rank<8 and params[2].numel()==params[5].numel()==1
    assert all(t.dtype==torch.float32 and t.numel()==width for t in (params[4],params[7],params[8]))
    fn,size=entry()
    assert scratch.numel()>=size
    ts=(x,ids,weights,y,*params,scratch)
    assert len(ts)==14 and all(t.is_contiguous() and t.device==x.device and t.is_cuda for t in ts)
    err=fn(*(t.data_ptr() for t in ts),m,rank*width,width,mode,torch.cuda.current_stream(x.device).cuda_stream)
    if err:raise RuntimeError(f"Step5 panel MoE CUDA error {err}")
    return y

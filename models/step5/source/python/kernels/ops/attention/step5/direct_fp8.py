"""Optional one-CTA split-K GEMM for Step-5 SM120 Decode."""
import ctypes
import functools
from pathlib import Path
import torch


@functools.lru_cache(maxsize=1)
def entry():
    lib=ctypes.CDLL(str(Path(__file__).with_name("direct_fp8.so.cuda")))
    fn=lib.projection
    fn.restype=ctypes.c_int
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*4+[ctypes.c_void_p]
    return fn


def pack(w):
    n,k=w.shape
    assert w.dtype==torch.float8_e4m3fn and n%16==0 and k%32==0 and w.is_contiguous()
    return w.view(torch.int32).view(n//16,8,2,k//32,2,4).permute(0,3,1,5,4,2).contiguous().view(w.dtype).view_as(w)


def unpack(w):
    n,k=w.shape
    return w.view(torch.int32).view(n//16,k//32,8,4,2,2).permute(0,2,5,1,4,3).contiguous().view(w.dtype).view_as(w)


def projection(x,w,scale,sw,warps):
    m,k=x.shape
    n=w.size(0)
    assert m%4==0 and m<=64 and n%16==0 and k in (1536,4096)
    assert x.dtype==w.dtype==torch.float8_e4m3fn and w.size(1)==k
    assert all(t.is_contiguous() and t.device==x.device and t.is_cuda for t in (x,w,scale,sw))
    assert scale.dtype==sw.dtype==torch.float32 and scale.numel()==m and sw.numel()==n
    y=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
    status=entry()(x.data_ptr(),w.data_ptr(),scale.data_ptr(),sw.data_ptr(),y.data_ptr(),
                   m,n,k,warps,torch.cuda.current_stream(x.device).cuda_stream)
    if status:
        raise RuntimeError(f'FP8 direct projection CUDA error {status}')
    return y

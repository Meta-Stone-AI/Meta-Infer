"""SM120 page-aligned Step5 score dispatch for the existing ragged top-512 API."""
import ctypes
import functools
import logging
from pathlib import Path
import torch


@functools.lru_cache(None)
def entry():
    lib=ctypes.CDLL(str(Path(__file__).with_name("index_fp8.so.cuda")))
    fn=lib.index4
    fn.argtypes=([ctypes.c_void_p]*7+[ctypes.c_int]*4+
                 [ctypes.c_float,ctypes.c_int,ctypes.c_void_p])
    fn.restype=ctypes.c_int
    logging.getLogger(__name__).info("Step5 SM120 FP8 index scorer active")
    return fn


def run(q,w,keys,token,requests,pos,out,weight_scale,mode):
    rows=q.shape[0]
    assert q.shape==(rows,4,256) and q.dtype==torch.float8_e4m3fn
    assert w.dtype in (torch.bfloat16,torch.float32) and w.shape==(rows,4)
    assert keys.shape[1:]==(8,1,256) and keys.dtype==torch.uint8 and out.dtype==torch.float32
    assert token.ndim==2 and pos.shape==requests.shape==(rows,)
    values=q,w,keys,token,requests,pos,out
    assert all(x.is_cuda and x.is_contiguous() and x.device==q.device for x in values)
    flags=sum((1<<i) for i,x in enumerate((requests,pos,token)) if x.dtype==torch.int64)
    assert all(x.dtype in (torch.int64,torch.int32) for x in (requests,pos,token))
    if w.dtype==torch.bfloat16:flags+=8
    fn=entry()
    err=fn(*(x.data_ptr() for x in values),token.shape[1],out.shape[1],rows,flags,
           weight_scale,mode,torch.cuda.current_stream(q.device).cuda_stream)
    if err:raise RuntimeError(f"index4 failed with CUDA error {err}")
    return out

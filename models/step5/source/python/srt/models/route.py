import torch
import ctypes
import functools
from pathlib import Path
@functools.lru_cache(None)
def fn():
    f=ctypes.CDLL(str(Path(__file__).with_name('route.so.cuda'))).router
    f.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*2+[ctypes.c_void_p]
    f.restype=ctypes.c_int
    return f
def pack(w):
    assert w.dtype==torch.bfloat16 and w.shape==(352,4096)
    return w.view(torch.int32).reshape(22,2,8,256,2,4).permute(0,3,2,5,4,1).contiguous()
def run(w,x,mode):
    m=x.size(0)
    assert x.shape==(m,4096) and x.dtype==torch.bfloat16 and x.is_contiguous()
    tmp=torch.empty((16,m,352),dtype=torch.float32,device=x.device)
    out=torch.empty((m,352),dtype=torch.float32,device=x.device)
    e=fn()(w.data_ptr(),x.data_ptr(),tmp.data_ptr(),out.data_ptr(),m,mode,torch.cuda.current_stream().cuda_stream)
    if e:raise RuntimeError(e)
    return out

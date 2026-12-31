"""Lossless packing of quantized activation, scaling bytes, expert IDs and weights."""
import torch
import triton
import triton.language as tl


@triton.jit
def _route_copy(Wire, X, S, I, W, XW:tl.constexpr, SW:tl.constexpr, KW:tl.constexpr, PACK:tl.constexpr):
    row=tl.program_id(0)
    line=Wire+row*(XW+SW+KW*2)
    a=tl.arange(0,XW)
    b=tl.arange(0,SW)
    c=tl.arange(0,KW)
    if PACK:
        tl.store(line+a,tl.load(X+row*XW+a))
        tl.store(line+XW+b,tl.load(S+row*SW+b))
        tl.store(line+XW+SW+c,tl.load(I+row*KW+c))
        tl.store(line+XW+SW+KW+c,tl.load(W+row*KW+c))
    else:
        tl.store(X+row*XW+a,tl.load(line+a))
        tl.store(S+row*SW+b,tl.load(line+XW+b))
        tl.store(I+row*KW+c,tl.load(line+XW+SW+c))
        tl.store(W+row*KW+c,tl.load(line+XW+SW+KW+c))


def pack_routes(x,scales,ids,weights):
    num_rows=x.shape[0]
    x=x.view(torch.int32);scales=scales.view(torch.int32)
    width=x.shape[1]+scales.shape[1]+2*ids.shape[1]
    wire=torch.empty((num_rows,width),device=x.device,dtype=torch.int32)
    _route_copy[(num_rows,)](wire,x,scales,ids,weights.view(torch.int32),
        x.shape[1],scales.shape[1],ids.shape[1],True,num_warps=4)
    return wire.view(torch.uint8)


def unpack_routes(wire,hidden,top_k):
    width=hidden//2
    rows=wire.shape[0]
    x=wire.new_empty((rows,width))
    scales=wire.new_empty((rows,hidden//16))
    ids=torch.empty((rows,top_k),device=wire.device,dtype=torch.int32)
    weights=torch.empty_like(ids,dtype=torch.float32)
    _route_copy[(rows,)](wire.view(torch.int32),x.view(torch.int32),scales.view(torch.int32),
        ids,weights.view(torch.int32),width//4,hidden//64,top_k,False,num_warps=4)
    return x,scales,ids,weights


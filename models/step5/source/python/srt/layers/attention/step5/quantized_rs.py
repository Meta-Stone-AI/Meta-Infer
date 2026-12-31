"""Block-scaled integer CP MoE reduce-scatter on four PCIe ranks."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack(X, W, STRIDE, K:tl.constexpr, G:tl.constexpr, BITS:tl.constexpr, BLOCK_G:tl.constexpr):
    row=tl.program_id(0)
    gi=tl.program_id(1)*BLOCK_G+tl.arange(0,BLOCK_G)
    qidx=gi[:,None]*(G//4)+tl.arange(0,G//4)[None,:]
    base=row*STRIDE+qidx*4
    x0=tl.load(X+base).to(tl.float32)
    x1=tl.load(X+base+1).to(tl.float32)
    x2=tl.load(X+base+2).to(tl.float32)
    x3=tl.load(X+base+3).to(tl.float32)
    v=tl.maximum(tl.maximum(tl.abs(x0),tl.abs(x1)),tl.maximum(tl.abs(x2),tl.abs(x3)))
    scale=tl.maximum(tl.div_rn(tl.max(v,1),float((1<<(BITS-1))-1)),6e-8).to(tl.float16)
    inv=tl.div_rn(1.,scale.to(tl.float32))[:,None]
    limit:tl.constexpr=(1<<(BITS-1))-1
    mask:tl.constexpr=(1<<BITS)-1
    a=libdevice.rint(tl.maximum(-limit,tl.minimum(limit,x0*inv))).to(tl.int32)&mask
    b=libdevice.rint(tl.maximum(-limit,tl.minimum(limit,x1*inv))).to(tl.int32)&mask
    c=libdevice.rint(tl.maximum(-limit,tl.minimum(limit,x2*inv))).to(tl.int32)&mask
    d=libdevice.rint(tl.maximum(-limit,tl.minimum(limit,x3*inv))).to(tl.int32)&mask
    word=a|(b<<BITS)|(c<<(2*BITS))|(d<<(3*BITS))
    payload:tl.constexpr=K*BITS//8
    rowbytes:tl.constexpr=payload+K//G*2
    ptr=W+row*rowbytes+qidx
    tl.store(ptr,word.to(tl.uint8))
    tl.store(ptr+K//4,(word>>8).to(tl.uint8))
    if BITS==6:
        tl.store(ptr+K//2,(word>>16).to(tl.uint8))
    s=(W+row*rowbytes+payload).to(tl.pointer_type(tl.float16))
    tl.store(s+gi,scale)


@triton.jit
def _sum(W, Out, LOCAL, K:tl.constexpr, G:tl.constexpr, BITS:tl.constexpr, WORLD:tl.constexpr, BLOCK_G:tl.constexpr):
    row=tl.program_id(0)
    gi=tl.program_id(1)*BLOCK_G+tl.arange(0,BLOCK_G)
    qidx=gi[:,None]*(G//4)+tl.arange(0,G//4)[None,:]
    acc0=tl.full((BLOCK_G,G//4),0.,tl.float32)
    acc1=tl.full((BLOCK_G,G//4),0.,tl.float32)
    acc2=tl.full((BLOCK_G,G//4),0.,tl.float32)
    acc3=tl.full((BLOCK_G,G//4),0.,tl.float32)
    payload:tl.constexpr=K*BITS//8
    rowbytes:tl.constexpr=payload+K//G*2
    sign:tl.constexpr=1<<(BITS-1)
    mask:tl.constexpr=(1<<BITS)-1
    for rank in tl.static_range(WORLD):
        p=W+(rank*LOCAL+row)*rowbytes
        b0=tl.load(p+qidx).to(tl.int32)
        b1=tl.load(p+qidx+K//4).to(tl.int32)
        word=b0|(b1<<8)
        if BITS==6:
            word=word|(tl.load(p+qidx+K//2).to(tl.int32)<<16)
        scale=tl.load((p+payload).to(tl.pointer_type(tl.float16))+gi).to(tl.float32)[:,None]
        acc0+=(((word&mask)^sign)-sign).to(tl.float32)*scale
        acc1+=((((word>>BITS)&mask)^sign)-sign).to(tl.float32)*scale
        acc2+=((((word>>(2*BITS))&mask)^sign)-sign).to(tl.float32)*scale
        acc3+=((((word>>(3*BITS))&mask)^sign)-sign).to(tl.float32)*scale
    o=Out+row*K+qidx*4
    tl.store(o,acc0)
    tl.store(o+1,acc1)
    tl.store(o+2,acc2)
    tl.store(o+3,acc3)


import torch.distributed._symmetric_memory as sm

_overlap_q6_state = {}


@triton.jit
def _sum_shared(
    W,
    Out,
    Residual,
    LOCAL,
    K: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0)
    gi = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)
    qidx = gi[:, None] * (G // 4) + tl.arange(0, G // 4)[None, :]
    acc0 = tl.full((BLOCK_G, G // 4), 0.0, tl.float32)
    acc1 = tl.full((BLOCK_G, G // 4), 0.0, tl.float32)
    acc2 = tl.full((BLOCK_G, G // 4), 0.0, tl.float32)
    acc3 = tl.full((BLOCK_G, G // 4), 0.0, tl.float32)
    payload: tl.constexpr = K * BITS // 8
    rowbytes: tl.constexpr = payload + K // G * 2
    sign: tl.constexpr = 1 << (BITS - 1)
    mask: tl.constexpr = (1 << BITS) - 1
    for rank in tl.static_range(WORLD):
        p = W + (rank * LOCAL + row) * rowbytes
        b0 = tl.load(p + qidx).to(tl.int32)
        b1 = tl.load(p + qidx + K // 4).to(tl.int32)
        word = b0 | (b1 << 8)
        if BITS == 6:
            word = word | (tl.load(p + qidx + K // 2).to(tl.int32) << 16)
        scale = tl.load((p + payload).to(tl.pointer_type(tl.float16)) + gi).to(tl.float32)[:, None]
        acc0 += (((word & mask) ^ sign) - sign).to(tl.float32) * scale
        acc1 += ((((word >> BITS) & mask) ^ sign) - sign).to(tl.float32) * scale
        acc2 += ((((word >> (2 * BITS)) & mask) ^ sign) - sign).to(tl.float32) * scale
        acc3 += ((((word >> (3 * BITS)) & mask) ^ sign) - sign).to(tl.float32) * scale
    o = Out + row * K + qidx * 4
    r = Residual + row * K + qidx * 4
    tl.store(o + 0, tl.load(r + 0).to(tl.float32) + acc0.to(tl.bfloat16).to(tl.float32))
    tl.store(o + 1, tl.load(r + 1).to(tl.float32) + acc1.to(tl.bfloat16).to(tl.float32))
    tl.store(o + 2, tl.load(r + 2).to(tl.float32) + acc2.to(tl.bfloat16).to(tl.float32))
    tl.store(o + 3, tl.load(r + 3).to(tl.float32) + acc3.to(tl.bfloat16).to(tl.float32))


def _overlap_q6(group, x, residual=None, graph_out=None, side=None):
    pg = group.device_group
    s = torch.cuda.current_stream(x.device)
    capturing = torch.cuda.is_current_stream_capturing()
    if pg not in _overlap_q6_state:
        if capturing:
            raise RuntimeError("Step5 requires full-shape warmup before graph capture")
        shared = sm.empty(9856, 3328, device=x.device, dtype=torch.uint8)
        h = sm.rendezvous(shared, pg)
        peers = [h.get_buffer(i, (9856, 3328), torch.uint8) for i in range(4)]
        _overlap_q6_state[pg] = (
            shared,
            h,
            peers,
            dist.get_rank(pg),
            torch.cuda.Stream(device=x.device),
            torch.cuda.Stream(device=x.device),
        )
        print("Step5 asym RS initialized", dist.get_rank(pg), flush=True)
    shared, h, peers, rank, comm, reduce = _overlap_q6_state[pg]
    m = 2464
    lengths = (2464,)
    # Avoid overwriting another rank's receive area until its prior sum is done.
    # Send-stream barrier races only with private packing and our own local slice.
    comm.wait_stream(s)
    with torch.cuda.stream(comm):
        h.barrier(channel=0)

    out = x.new_empty((m, 4096)) if graph_out is None else graph_out
    tx = x.new_empty((9856, 3328), dtype=torch.uint8)
    j = 0
    for count in lengths:
        region = slice(4 * j, 4 * (j + count))
        t = tx[region].view(4, count, 3328)
        for step in (1, 2, 3, 0):
            peer = (rank + step) % 4
            dst = peers[peer][region].view(4, count, 3328)[rank]
            _pack[(count, 8)](
                x[peer * m + j :],
                t[peer] if step else dst,
                x.stride(0),
                4096,
                32,
                6,
                16,
                num_warps=4,
            )
            if step:
                comm.wait_stream(s)
                with torch.cuda.stream(comm):
                    dst.copy_(t[peer], non_blocking=True)
        comm.wait_stream(s)
        with torch.cuda.stream(comm):
            h.barrier(channel=0)
        if graph_out is not None:
            # The main stream owns the output and joins both producers here.
            s.wait_stream(comm)
            s.wait_stream(side)
            residual.record_stream(s)
            _sum_shared[(count, 8)](
                shared[region], out, residual, count, 4096, 32, 6, 4, 16, num_warps=4
            )
            return out
        reduce.wait_stream(comm)
        with torch.cuda.stream(reduce):
            _sum[(count, 8)](shared[region], out[j:], count, 4096, 32, 6, 4, 16, num_warps=4)
        j += count
    s.wait_stream(reduce)
    return out


def quantized_reduce_scatter(group, x, bits=6, group_size=32):
    if (
        group.world_size == 4
        and x.shape == (9856, 4096)
        and x.stride(1) == 1
        and x.dtype == torch.bfloat16
        and bits == 6
        and group_size == 32
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    ):
        result = _overlap_q6(group, x)
        if torch.cuda.is_current_stream_capturing():
            return result
    else:
        result = None
    rows, width=x.shape
    world=group.world_size
    assert width==4096 and rows%world==0 and world==4 and bits in (4,6) and group_size in (16,32,64) and x.stride(1)==1
    local_rows=rows//world
    row_bytes=width*bits//8+2*width//group_size
    tx=torch.empty((rows,row_bytes),device=x.device,dtype=torch.uint8)
    rx=torch.empty_like(tx)
    tiles=16
    _pack[(rows,width//group_size//tiles)](x,tx,x.stride(0),width,group_size,bits,tiles,num_warps=4)
    dist.all_to_all_single(rx,tx,group=group.device_group)
    out=x.new_empty((local_rows,width))
    _sum[(local_rows,width//group_size//tiles)](rx,out,local_rows,width,group_size,bits,world,tiles,num_warps=4)
    if result is not None:
        if not torch.equal(result.view(torch.uint8), out.view(torch.uint8)):
            raise RuntimeError("Q6 mismatch")
        if not getattr(quantized_reduce_scatter, "checked", False):
            scratch = torch.empty_like(out)
            _sum_shared[(local_rows, 8)](
                rx, scratch, out, local_rows, 4096, 32, 6, 4, 16, num_warps=4
            )
            if not torch.equal(scratch.view(torch.int16), (out + out).view(torch.int16)):
                raise RuntimeError("Q6 residual mismatch")
            print("Q6 warmup bitwise OK", dist.get_rank(), flush=True)
            quantized_reduce_scatter.checked = True
    return out


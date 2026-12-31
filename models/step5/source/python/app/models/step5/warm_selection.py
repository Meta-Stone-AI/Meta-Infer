"""Compile Step5 SM120 prefill selection variants before scheduler startup."""
import os
import time
import torch

def variants():
    for width in (8192, 8201):
        # Aligned tile, unaligned total, and two possible tail pointer alignments.
        for rows,total,offset in ((144,144,0),(144,151,0),(137,137,0),(137,137,1)):
            yield rows,total,offset,width,True
    for width in (4096,4097):
        for rows,total in ((144,144),(137,137),(144,151)):
            yield rows,total,0,width,False

def run(*,execute=False,focus=False):
    from sglang.kernels.ops.attention.step5.scoring_sm120 import (
        _candidate_scores_kernel as candidate, _topk512_radix_kernel as radix)
    start=time.monotonic()
    alloc=lambda n,dtype: torch.empty(n,device='cuda',dtype=dtype)
    ints=lambda n: alloc(n,torch.int32)
    scores=alloc(4*144*8201 if execute else 1,torch.float32)
    positions,req=ints(145),ints(145)
    out=ints(4*151*512 if execute else 1)
    keys=alloc(4*144*2048 if execute else 1,torch.uint32)
    counts=ints(4*144)
    if execute:
        import hashlib
        torch.manual_seed(42)
        scores.normal_()
        req.fill_(1)
    seen=set()
    for rows,total,offset,width,use_keys in variants():
        if focus and not (width==8192 and rows==137):continue
        a=(scores,positions[offset:],req[offset:])
        grid=(4*rows,)
        calls=[]
        if use_keys:
            calls.append((candidate,(*a,keys,counts,rows,width,512,1024,2048,2048)))
        calls.append((radix,(*a,out,rows,total,0,width,
                        keys if use_keys else None,counts if use_keys else None,
                        2048 if use_keys else 0,2048)))
        if execute:
            positions.fill_(width*8)
            out.fill_(-1)
        for kernel,args in calls:
            t=time.monotonic()
            if execute:
                compiled=kernel[grid](*args,num_warps=4)
                torch.cuda.synchronize()
            else:
                compiled=kernel.warmup(*args,grid=grid,num_warps=4)
            seen.add(compiled.hash)
            print(kernel.__name__,rows,total,offset,width,compiled.hash,round(time.monotonic()-t,5),flush=True)
        if execute:
            result=out[:4*total*512].view(4,total,512)[:,:rows]
            assert result.min()>=0 and result.max()<width
            print('result',hashlib.sha256(result.cpu().numpy().tobytes()).hexdigest())
    print('step5 selection',len(seen),'variants',round(time.monotonic()-start,3),'seconds',flush=True)

if __name__=='__main__':
    import sys
    if torch.cuda.get_device_capability()==(12,0):
        run(execute='--execute' in sys.argv,focus='--focus' in sys.argv)

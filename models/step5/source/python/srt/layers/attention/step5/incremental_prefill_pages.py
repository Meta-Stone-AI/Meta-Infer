"""Retain the FP8 transcode of immutable NVFP4 prefix pages within a single P request."""
import logging
import os
import torch
from sglang.kernels.ops.attention.step5.fp4_kv import (
    step5_nvfp4_prefill_fp8_pages,
    step5_nvfp4_prefill_fp8_values,
)

class Step5ConsecutivePrefillPages:
    # Above 144 Ki tokens, use the normal page-list FP8 path without retaining per-layer buffers.
    capacity=147456
    def __init__(self, *, values_only=False):
        self.values_only = values_only
        self.stream=None
        self.owner=None
        self.pages=None
        self.total=0
        self.layers={}
        self.layer_limit = int(os.environ.get("METAINFER_STEP5_PREFILL_FP8_LAYER_CACHE_LIMIT", "0"))
        if self.layer_limit < 0:
            raise ValueError("METAINFER_STEP5_PREFILL_FP8_LAYER_CACHE_LIMIT must be non-negative")
        self.shared_buffers = None
        self.reports=0

    def prepare(self,fb,req_to_token,prefix,total,num_full_pages,heads,dim):
        ids=fb.rids
        cpu_slots=fb.req_pool_indices_cpu
        if len(ids or ())!=1 or not ids[0] or cpu_slots is None or len(cpu_slots)!=1 or not (32768<=total<=self.capacity):
            return False
        slot=int(cpu_slots[0])
        if slot<=0:return False
        owner=(ids[0],slot)
        stream=torch.cuda.current_stream(req_to_token.device)
        if self.stream is not None and self.stream!=stream:
            # References held by preceding CUDA work keep the old allocations alive.
            for buf,scales,_,_ in self.layers.values():
                buf.record_stream(self.stream);scales.record_stream(self.stream)
            self.layers={}
            if self.shared_buffers is not None:
                for buffer in self.shared_buffers:
                    buffer.record_stream(self.stream)
                self.shared_buffers = None
            self.pages=None
        self.stream=stream
        page_count=(total+63)//64
        indices=torch.arange(page_count,device=req_to_token.device,dtype=torch.int64)
        pages=req_to_token[slot,indices*64].to(torch.int64)//64
        stable_pages=prefix//64 if self.owner==owner and self.total==prefix and self.pages is not None else 0
        if stable_pages and not torch.equal(self.pages[:stable_pages],pages[:stable_pages]):
            stable_pages=0
        # Rebuild the inverse once for every forward. A page's slot within this request
        # is stable when unrelated requests free or allocate physical pool pages.
        page_map=torch.zeros(num_full_pages,device=req_to_token.device,dtype=torch.int64)
        page_map.scatter_(0,pages,indices)
        self.owner,self.pages,self.total=owner,pages,total
        self.geometry=(heads,dim)
        self.prefix=prefix
        self.stable_pages=stable_pages
        self.page_map=page_map
        return True

    def transcode(self,layer,k,v,ks,vs):
        heads,dim=self.geometry
        payload=self.layers.get(layer)
        retain_layer = payload is not None or not self.layer_limit or len(self.layers) < self.layer_limit
        start=0
        if not retain_layer and self.shared_buffers is not None:
            data, scales = self.shared_buffers
        elif payload is None:
            buffers = 1 if self.values_only else 2
            data = torch.empty(
                (buffers, self.capacity, heads, dim), device=k.device, dtype=torch.float8_e4m3fn
            )
            scales = torch.empty(
                (buffers, self.capacity, heads), device=k.device, dtype=torch.float32
            )
            if not retain_layer:
                self.shared_buffers = (data, scales)
        else:
            data,scales,old_owner,old_total=payload
            if old_owner==self.owner and old_total==self.prefix:start=self.stable_pages
        slots=len(self.pages)*64
        first=start*64
        b, sb = data[-1, :slots], scales[-1, :slots]
        if self.values_only:
            a, sa = k, ks
            step5_nvfp4_prefill_fp8_values(self.pages[start:], v, vs, b[first:], sb[first:])
        else:
            a, sa = data[0, :slots], scales[0, :slots]
            step5_nvfp4_prefill_fp8_pages(
                self.pages[start:], k, v, ks, vs, a[first:], b[first:], sa[first:], sb[first:],
            )
        if retain_layer:
            self.layers[layer]=(data,scales,self.owner,self.total)
        if start and self.reports<2:
            self.reports+=1
            logging.getLogger(__name__).info("Step5 contiguous prefill FP8 pages reused=%d refreshed=%d layer=%s",start,len(self.pages)-start,layer)
        return a,b,sa,sb


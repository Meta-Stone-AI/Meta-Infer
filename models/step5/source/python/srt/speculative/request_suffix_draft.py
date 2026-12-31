"""Request-local exact suffix proposals for a three-token greedy MTP verification chain."""
import logging
import numpy as np
import torch
import triton
import triton.language as tl

log=logging.getLogger(__name__)

@triton.jit
def _hash(history,end,mask):
    # FNV-1a hash of the last 12 IDs. Every candidate is then compared by token value.
    result=tl.full(end.shape,2166136261,tl.uint32)
    for j in tl.static_range(12):
        v=tl.load(history+end-12+j,mask=mask,other=0).to(tl.uint32)
        result=(result^v)*16777619
    result=result^(result>>16)
    result=result*2246822519
    return result^(result>>13)

@triton.jit
def _seed(H,T,L,MASK,BLOCK:tl.constexpr):
    end=12+tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    ok=end+3<=L
    key=_hash(H,end,ok)
    tl.atomic_max(T+(key&MASK),end,mask=ok,sem='relaxed')

@triton.jit
def _propose(DESC,POOL,POS,BONUS,NATIVE,RESULT,COUNTS,NEXT):
    row=tl.program_id(0)
    slot=tl.load(POOL+row).to(tl.int64)
    h=tl.load(DESC+slot*7).to(tl.pointer_type(tl.int32))
    t=tl.load(DESC+slot*7+1).to(tl.pointer_type(tl.int32))
    cap=tl.load(DESC+slot*7+2).to(tl.int32)
    mask=tl.load(DESC+slot*7+3).to(tl.uint32)
    known=tl.load(DESC+slot*7+4).to(tl.int32)
    pos=tl.load(POS+row).to(tl.int32);bonus=tl.load(BONUS+row).to(tl.int32)
    lanes=tl.arange(0,4);std=tl.load(NATIVE+row*3+lanes,lanes<3,other=0)
    used=0
    tl.store(NEXT+row*12+tl.arange(0,16), -1,tl.arange(0,16)<12)
    compatible=(pos==known)|((pos==known-1)&(tl.load(h+pos,mask=(pos>=0)&(pos<known),other=-1)==bonus))
    if (pos>=0)&(pos+4<cap)&compatible:
        tl.store(h+pos,bonus)
        tl.store(DESC+slot*7+4,pos+1)
        tl.store(DESC+slot*7+5,pos+1)
        if pos>=11:
            end=pos+1
            key=_hash(h,end,True)&mask
            prior=tl.load(t+key)
            ids=tl.arange(0,16)
            valid=(prior>=12)&(prior+3<=end)
            same=tl.load(h+prior-12+ids,mask=valid&(ids<12),other=-1)==tl.load(h+end-12+ids,mask=ids<12,other=-2)
            if valid&(tl.sum(same.to(tl.int32),0)==12):
                copy=tl.load(h+prior+lanes,lanes<3,0).to(std.dtype)
                used=1
                tl.atomic_add(COUNTS+1,1,sem='relaxed')
                if tl.sum(((copy!=std)&(lanes<3)).to(tl.int32),0)>0:tl.atomic_add(COUNTS+2,1,sem='relaxed')
                std=copy
                if (pos+16 < cap) & (pos+16 <= 1048576):
                    # Periodic continuation is allowed, no reads beyond committed history.
                    o=tl.arange(0,16)
                    more=tl.load(h+prior+(3+o)%(end-prior))
                    tl.store(NEXT+row*12+o,more,o<12)
    else:
        tl.store(DESC+slot*7+5,-1)
    tl.store(DESC+slot*7+6,used)
    tl.atomic_add(COUNTS,1,sem='relaxed')
    tl.store(RESULT+row*3+lanes,std,lanes<3)

@triton.jit
def _commit(DESC,POOL,IDS,LENS,COUNTS,STRIDE:tl.constexpr):
    row=tl.program_id(0);slot=tl.load(POOL+row).to(tl.int64)
    h=tl.load(DESC+slot*7).to(tl.pointer_type(tl.int32))
    t=tl.load(DESC+slot*7+1).to(tl.pointer_type(tl.int32))
    cap=tl.load(DESC+slot*7+2).to(tl.int32)
    mask=tl.load(DESC+slot*7+3).to(tl.uint32)
    start=tl.load(DESC+slot*7+5).to(tl.int32);count=tl.load(LENS+row).to(tl.int32)
    if (start>=0)&(count>0)&(count<=STRIDE)&(start+count<=cap):
        j=tl.arange(0,STRIDE)
        tl.store(h+start+j,tl.load(IDS+row*STRIDE+j,mask=j<count,other=-1),mask=j<count)
        tl.debug_barrier()
        # Insert only anchors with three fully committed continuation tokens.
        j8=tl.arange(0,32);end=start-3+j8
        ok=(end>=12)&(j8<=count)
        key=_hash(h,end,ok)&mask
        tl.atomic_max(t+key,end,mask=ok,sem='relaxed')
        tl.store(DESC+slot*7+4,start+count)
        used=tl.load(DESC+slot*7+6).to(tl.int32)
        if used:tl.atomic_add(COUNTS+3,count-1,sem='relaxed')


@triton.jit
def _next_match(DESC,POOL,HITS):
    row=tl.program_id(0)
    slot=tl.load(POOL+row).to(tl.int64)
    hp=tl.load(DESC+slot*7).to(tl.pointer_type(tl.int32))
    table=tl.load(DESC+slot*7+1).to(tl.pointer_type(tl.int32))
    cap=tl.load(DESC+slot*7+2).to(tl.int32)
    mask=tl.load(DESC+slot*7+3).to(tl.uint32)
    end=tl.load(DESC+slot*7+4).to(tl.int32)
    start=tl.load(DESC+slot*7+5).to(tl.int32)
    yes=0
    if (start>=0)&(end>start)&(end>=12)&(end+15<cap)&(end+15<=1048576):
        key=_hash(hp,end,True)&mask
        prior=tl.load(table+key)
        idx=tl.arange(0,16)
        valid=(prior>=12)&(prior+3<=end)
        same=tl.load(hp+prior-12+idx,mask=valid&(idx<12),other=-1)==tl.load(hp+end-12+idx,mask=idx<12,other=-2)
        if valid&(tl.sum(same.to(tl.int32),0)==12):
            yes=1
    tl.store(HITS+row,yes)

class RequestSuffixDraft:
    def __init__(self,pool):
        self.desc=torch.zeros((len(pool.req_to_token),7),dtype=torch.int64,device=pool.req_to_token.device)
        # DecodeReqToTokenPool increments this CPU counter on each fresh allocation.
        self._generation = pool.req_generation
        self.state={}
        self.counts=torch.zeros(4,dtype=torch.int64,device=self.desc.device)
        self.calls=0

    def _booking_key(self, req):
        slot = getattr(getattr(req, "kv", req), "req_pool_idx", None)
        if not isinstance(slot, int) or not 0 <= slot < len(self.desc):
            return None
        # Keep an integer snapshot, never a view into a mutable tensor.
        return req.rid, slot, int(self._generation[slot])

    def prepare(self, reqs):
        keys = tuple(map(self._booking_key, reqs))
        if None in keys:
            if not getattr(self, "_step5_slot_reported", False):
                self._step5_slot_reported = True
                log.info("Step5 suffix preparation skipped invalid request slot")
            return False
        for req, key in zip(reqs, keys):
            slot = key[1]
            old = self.state.get(slot)
            if old is not None and old[0] == key:
                continue
            original=np.asarray(req.origin_input_ids,dtype=np.int32)
            generated=np.asarray(req.output_ids,dtype=np.int32)
            values=np.concatenate((original,generated)) if len(generated) else original
            size=len(values)
            extra=min(1048576,int(req.sampling_params.max_new_tokens or 1))
            cap=min(1048576+16,max(size+16,len(original)+extra+16))
            if size>cap:return False
            device=self.desc.device
            h=torch.full((cap,),-1,dtype=torch.int32,device=device)
            if size:h[:size].copy_(torch.from_numpy(values))
            table_size=min(1<<20,max(1024,triton.next_power_of_2(max(1,size*2))))
            t=torch.full((table_size,),-1,dtype=torch.int32,device=device)
            if size>=15:
                _seed[(triton.cdiv(size-14,256),)](h,t,size,table_size-1,256,num_warps=4)
            self.desc[slot]=torch.tensor([h.data_ptr(),t.data_ptr(),cap,table_size-1,size,-1,0],dtype=torch.int64,device=device)
            self.state[slot] = (key, h, t)
        # commit receives the original (not widened) batch in this same order.
        self._prepared_keys = keys
        return True
    def propose(self,batch,bonus,drafts):
        out=torch.empty_like(drafts)
        self.more = torch.empty((len(batch.reqs),12),dtype=torch.int64,device=drafts.device)
        _propose[(len(batch.reqs),)](self.desc,batch.req_pool_indices,batch.seq_lens,bonus,drafts,out,self.counts,self.more,num_warps=1)
        self.calls+=1
        if (self.calls in (1,64,256) or self.calls%1024==0) and self.desc.device.index==0:
            log.info('Step5 request-local MTP suffix counts [rows, proposed, changed, accepted drafts on proposals] %s',self.counts.tolist())
        return out
    def commit(self,batch,predicted,counts):
        stride=predicted.numel()//len(batch.reqs)
        if predicted.is_contiguous() and stride in (4,16):
            _commit[(len(batch.reqs),)](self.desc,batch.req_pool_indices,predicted,counts,self.counts,stride,num_warps=1)
            # The preceding kernels have published all accepted tokens and no
            # index entry refers to unverified data. The next query ends at that
            # prefix, before MTP produces the new native drafts.
            count=len(batch.reqs)
            hits=torch.empty((count,),dtype=torch.uint8,device=predicted.device)
            _next_match[(count,)](self.desc,batch.req_pool_indices,hits,num_warps=1)
            host=torch.empty((count,),dtype=torch.uint8,device="cpu",pin_memory=True)
            host.copy_(hits,non_blocking=True)
            ready=torch.cuda.Event()
            ready.record()
            self.booked = ready, host, self._prepared_keys
        else:
            self.booked=None

    def booking(self,reqs):
        item=getattr(self,'booked',None)
        if item is None:return []
        ready,host,keys=item
        ready.synchronize()
        previous={k for k,flag in zip(keys,host.tolist()) if flag}
        if not previous:return []
        return [i for i,r in enumerate(reqs) if self._booking_key(r) in previous]

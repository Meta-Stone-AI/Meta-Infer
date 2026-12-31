"""Issue both Zigzag halves against the same SWA KV pool in a single varlen call."""
import torch,logging
_LOG=logging.getLogger(__name__)
_seen=set()
_total=0

def try_pair(self,fb,q,table,call,baseline):
    global _total
    m=fb.attn_cp_metadata
    cu=getattr(m,'cu_seqlens_q_combined_tensor',None)
    if cu is None or q.ndim!=3 or q.shape[1:]!=(64,192) or q.dtype!=torch.bfloat16 or table.ndim!=2:
        return None
    bs=table.shape[0]
    valid=m.total_q_prev_tokens+m.total_q_next_tokens
    if not valid or valid>q.shape[0] or len(cu)!=2*bs+1 or bs<1 or m.max_seqlen_q_combined<=0:
        return None
    # The combined Q sequence order is [all first segments, all last segments].
    # Both segments address the request's original cache, with different causal ends.
    double_table=table.expand(2,-1) if bs==1 else torch.cat([table,table],dim=0)
    out=call(q[:valid],cu,m.kv_len_combined_tensor,m.max_seqlen_q_combined,
             double_table,m.cu_seqlens_kv_combined_tensor)
    if valid<q.shape[0]:
        out=torch.cat([out,out.new_zeros((q.shape[0]-valid,)+out.shape[1:])],0)
    key=(bs,min(6,valid//384),valid<q.shape[0])
    if key not in _seen:
        ref=baseline()
        assert ref.shape==out.shape
        rel=float((ref.float()-out.float()).norm()/ref.float().norm().clamp_min(1e-12))
        if not rel<1e-4:raise RuntimeError(f"CP paired SWA mismatch {key} {rel}")
        _seen.add(key)
        _LOG.info("Step5 combined Zigzag SWA check bs=%d q=%d rel=%.6g",bs,valid,rel)
    _total+=1
    if _total in (5000,50000) or _total%100000==0:
        _LOG.info('Step5 combined Zigzag SWA calls=%d',_total)
    return out

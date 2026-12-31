"""Defer short cached suffixes before admission without dropping tokens."""
import os,json,time,functools
def install(ns):
 cls=ns["PrefillAdder"];original=cls._select_prefill_admission
 Admission=ns["_PrefillAdmission"];Other=ns["AddReqResult"].OTHER
 @functools.wraps(original)
 def select(self,req,*args,**kwargs):
  admission=original(self,req,*args,**kwargs)
  if os.environ.get("METAINFER_GLM_FLASH_ENABLE_HOT_WHOLE_SUFFIX")!="1" or not isinstance(admission,Admission):return admission
  remaining=len(req.full_untruncated_fill_ids)-admission.prefix_len
  if (admission.is_chunked and len(self.can_run_list)>0 and admission.prefix_len>=65536
      and 0<remaining<=8192 and 0<admission.extend_len<remaining
      and self.dllm_config is None):
   from sglang.srt.runtime_context import get_parallel
   row=dict(rank=get_parallel().tp_rank,time=time.time(),request_id=str(req.rid),cached_prefix=admission.prefix_len,
            whole_suffix=remaining,original_fragment=admission.extend_len,already_selected=len(self.can_run_list),
            remaining_chunk_budget=self.rem_chunk_tokens,defer_before_commit=True)
   print("[HOT-WHOLE-SUFFIX] "+json.dumps(row),flush=True)
   return Other
  return admission
 cls._select_prefill_admission=select

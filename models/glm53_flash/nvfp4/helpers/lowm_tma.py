"""Exact M6720 low-M TMA experiment; preserve configs/math and all original fallbacks."""
import functools,os,json,time,hashlib
from pathlib import Path
def install(ns):
 import torch
 from sglang.srt.runtime_context import get_parallel
 original=ns['invoke_fused_moe_kernel'];checks=0;engaged=0
 arm=Path(os.environ['METAINFER_GLM_FLASH_LOW_M_TMA_CHECK_TRIGGER_FILE']);folder=Path(os.environ['METAINFER_GLM_FLASH_LOW_M_TMA_LOG_DIR']);limit=int(os.environ.get('METAINFER_GLM_FLASH_LOW_M_TMA_CHECK_LIMIT','84'))
 @functools.wraps(original)
 def invoke(*args,**kwargs):
  nonlocal checks,engaged
  if len(args)<15:return original(*args,**kwargs)
  A,B,_,C=args[:4];ids=args[8];cfg=args[14];down=kwargs.get('C_scale') is not None
  engage=(os.environ.get('METAINFER_GLM_FLASH_ENABLE_LOW_M_TMA')=='1' and ids.shape[0]==6720 and ids.shape[1]==9
    and tuple(B.shape)==((289,4096,256) if down else (289,512,4096))
    and kwargs.get('use_fp8_w8a8') is True and not kwargs.get('a_use_tma',False) and not kwargs.get('b_use_tma',False)
    and all(cfg.get(k)==v for k,v in {'BLOCK_SIZE_M':64,'BLOCK_SIZE_N':128,'BLOCK_SIZE_K':128,'GROUP_SIZE_M':32,'num_warps':4,'num_stages':3}.items()))
  if not engage:return original(*args,**kwargs)
  engaged+=1;candidate=dict(kwargs,b_use_tma=True)
  if checks<limit and arm.exists() and not torch.cuda.is_current_stream_capturing():
   reference_args=list(args);reference_args[3]=torch.empty_like(C)
   reference_kwargs=dict(kwargs)
   if down:reference_kwargs['C_scale']=torch.empty_like(kwargs['C_scale'])
   original(*reference_args,**reference_kwargs);result=original(*args,**candidate)
   c_equal=torch.equal(reference_args[3].view(torch.uint8),C.view(torch.uint8))
   scale_equal=(torch.equal(reference_kwargs['C_scale'].view(torch.uint8),kwargs['C_scale'].view(torch.uint8)) if down else True)
   checks+=1
   assert c_equal and scale_equal,('lowM TMA real byte mismatch',checks,down)
   if checks==limit:
    folder.mkdir(parents=True,exist_ok=True);p=folder/('rank'+str(get_parallel().tp_rank)+'.json');tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(status='PASS',checks=checks,engaged=engaged,physical_M=6720,up_and_down=True,C_equal=True,scales_equal=True,hook_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),time=time.time()),indent=2));tmp.replace(p)
    print('[MetaInfer-LOWM-TMA] rank='+str(get_parallel().tp_rank)+' checks='+str(checks)+' PASS; shadows disabled',flush=True)
   return result
  if engaged==1:print('[MetaInfer-LOWM-TMA] engaged M=6720 up/down cached weight descriptors',flush=True)
  return original(*args,**candidate)
 ns['invoke_fused_moe_kernel']=invoke
 print('[MetaInfer-LOWM-TMA] installed exact M6720 FP8 up/down; unchanged tile/arithmetic',flush=True)

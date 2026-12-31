"""B-only TMA on the measured large FP8 down path; preserve fallback and math."""
import functools
import hashlib
import json
import os
import pathlib

def install(namespace):
    import torch
    from sglang.srt.runtime_context import get_parallel
    original=namespace['invoke_fused_moe_kernel']
    armed=pathlib.Path(os.environ['METAINFER_GLM_FLASH_WEIGHT_TMA_CHECK_TRIGGER_FILE'])
    evidence=pathlib.Path(os.environ['METAINFER_GLM_FLASH_WEIGHT_TMA_LOG_DIR'])
    limit=int(os.environ.get('METAINFER_GLM_FLASH_WEIGHT_TMA_CHECK_LIMIT','150'))
    checks=0;engaged=0;is_armed=False
    def write(value):
        evidence.mkdir(parents=True,exist_ok=True)
        p=evidence/f'rank{get_parallel().tp_rank}.json'
        t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
    @functools.wraps(original)
    def invoke(*args,**kwargs):
        nonlocal checks,engaged,is_armed
        if len(args)<15:return original(*args,**kwargs)
        A,B,_,C=args[:4];cfg=args[14];ids=args[8]
        engage=(kwargs.get('C_scale') is not None and kwargs.get('use_fp8_w8a8') is True
             and not kwargs.get('a_use_tma',False) and not kwargs.get('b_use_tma',False)
             and tuple(B.shape)==(289,4096,256) and tuple(ids.shape[1:])==(9,)
             and 8192<=ids.shape[0]<=16384
             and all(cfg.get(k)==v for k,v in {'BLOCK_SIZE_M':64,'BLOCK_SIZE_N':128,'BLOCK_SIZE_K':128,
                                              'GROUP_SIZE_M':32,'num_warps':4,'num_stages':3}.items()))
        if not engage:return original(*args,**kwargs)
        engaged+=1
        candidate_kwargs=dict(kwargs,b_use_tma=True)
        if not is_armed and checks<limit:is_armed=armed.exists()
        if is_armed and checks<limit and not torch.cuda.is_current_stream_capturing():
            reference_args=list(args);reference_args[3]=torch.empty_like(C)
            reference_kwargs=dict(kwargs,C_scale=torch.empty_like(kwargs['C_scale']))
            original(*reference_args,**reference_kwargs)
            result=original(*args,**candidate_kwargs)
            equal_c=torch.equal(reference_args[3].view(torch.uint8),C.view(torch.uint8))
            equal_s=torch.equal(reference_kwargs['C_scale'].view(torch.uint8),kwargs['C_scale'].view(torch.uint8))
            checks+=1
            if not (equal_c and equal_s):
                write({'status':'FAIL','checks':checks,'engaged':engaged,'C_equal':equal_c,'scale_equal':equal_s})
                raise RuntimeError('Weight-TMA real activation byte check failed')
            if checks==limit:
                write({'status':'PASS','checks':checks,'engaged':engaged,'C_equal':True,'scale_equal':True,
                       'B_shape':list(B.shape),'M_last':ids.shape[0],'config':dict(cfg),
                       'hook_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()})
                print(f'[MetaInfer-WEIGHT-TMA] rank={get_parallel().tp_rank} real-checks={checks} PASS; shadow path disabled',flush=True)
            return result
        if engaged==1:print(f'[MetaInfer-WEIGHT-TMA] engaged M={ids.shape[0]} b_use_tma=True',flush=True)
        return original(*args,**candidate_kwargs)
    namespace['invoke_fused_moe_kernel']=invoke
    print('[MetaInfer-WEIGHT-TMA] installed: large FP8 down only; unchanged M/N/K and arithmetic',flush=True)

"""Installed b12x fused W4A4 MoE adapter; GLM clamp10 and gate/up preserved."""
import torch
import json
import os
from pathlib import Path
from flashinfer import B12xMoEWrapper
from flashinfer.quantization.fp4_quantization import mxfp4_quantize, SfLayout
from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout


def compress(weight,scale,swap_gate_up=False):
    E,N,K=weight.shape
    packed=torch.empty((E,N,K//2),device=weight.device,dtype=torch.uint8)
    sf=torch.empty((E,N//128,K//128,32,4,4),device=weight.device,dtype=torch.uint8)
    for expert in range(E):
        dequant=(weight[expert].float().view(N//128,128,K//128,128)
            *scale[expert][:,None,:,None]).reshape(N,K).to(torch.bfloat16)
        if swap_gate_up:
            dequant=torch.cat([dequant[N//2:],dequant[:N//2]],dim=0)
        q,scales=mxfp4_quantize(dequant,sfLayout=SfLayout.layout_128x4)
        packed[expert].copy_(q)
        sf[expert].copy_(scales.reshape(N//128,K//128,32,4,4))
    return packed,convert_sf_to_mma_layout(sf,m=N,k=K,num_groups=E,sf_vec_size=32)


SHARED_WORKSPACES={}


class ExpertOp:
    def __init__(self,w13,w2,scale13,scale2,limit=10.0):
        self.E,self.N,self.H=w13.shape
        self.I=self.N//2
        assert self.H==4096 and self.I==256 and self.E==289
        # b12x stages up from the first half, gate from the second.
        self.w13,self.s13=compress(w13,scale13,True)
        self.w2,self.s2=compress(w2,scale2)
        self.alpha=torch.ones(self.E,device=w13.device,dtype=torch.float32)
        self.limit=limit
        self.wrappers={}

    def __call__(self,x,ids,weights):
        # Private per layer and CUDA stream; output aliases never escape.
        key=(ids.shape[1],torch.cuda.current_stream().cuda_stream)
        if key not in self.wrappers:
            shared_key=(x.device.index,self.E,self.H,self.I,ids.shape[1],64,self.limit,key[1])
            resources=SHARED_WORKSPACES.get(shared_key)
            kwargs={} if resources is None else dict(shared_static_workspace=resources[0],shared_dynamic_workspace=resources[1])
            wrapper=B12xMoEWrapper(num_experts=self.E,top_k=ids.shape[1],
                hidden_size=self.H,intermediate_size=self.I,use_cuda_graph=True,max_num_tokens=64,
                device=x.device,activation='swigluoai_uninterleave',swiglu_alpha=1.0,
                swiglu_beta=0.0,swiglu_limit=self.limit,quant_mode='mxfp4',**kwargs)
            if resources is None:
                SHARED_WORKSPACES[shared_key]=(wrapper._static_workspace,wrapper._dynamic_workspace)
                evidence=os.environ.get('METAINFER_GLM_FLASH_SM12X_LOG_DIR')
                if evidence:
                    folder=Path(evidence);folder.mkdir(parents=True,exist_ok=True)
                    row=dict(pid=os.getpid(),device=x.device.index,experts=self.E,stream=key[1],topk=ids.shape[1],max_tokens=64,shared_across_layers=True,workspace_object=id(wrapper._static_workspace))
                    with (folder/f'shared-workspace-{os.getpid()}.jsonl').open('a') as handle:
                        handle.write(json.dumps(row)+'\n')
            self.wrappers[key]=wrapper
        out=self.wrappers[key].run(x=x,w1_weight=self.w13,w1_weight_sf=self.s13,
            w2_weight=self.w2,w2_weight_sf=self.s2,w1_alpha=self.alpha,w2_alpha=self.alpha,
            token_selected_experts=ids.to(torch.int32).contiguous(),
            token_final_scales=weights.to(torch.float32).contiguous())
        # The wrapper owns reusable output; keep callers' draft/layer lifetimes distinct.
        return out.clone()

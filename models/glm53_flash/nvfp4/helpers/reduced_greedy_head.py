import torch,triton,triton.language as tl
@triton.jit
def local_candidates(X,P,N:tl.constexpr,OFF:tl.constexpr,B:tl.constexpr):
 r=tl.program_id(0);c=tl.arange(0,B);g=c+OFF
 v=tl.load(X+r*N+c,c<N,other=-float('inf')).to(tl.float32)
 a=tl.max(v,0);i=tl.min(tl.where((v==a)&(c<N),g,2147483647),0)
 m=(g!=154820)&(g!=154827)&(g!=154829)
 v2=tl.where(m,v,-float('inf'));b=tl.max(v2,0);j=tl.min(tl.where((v2==b)&(c<N)&m,g,2147483647),0)
 i=tl.where(i==2147483647,OFF,i);j=tl.where(j==2147483647,OFF,j)
 tl.store(P+r*4,a);tl.store(P+r*4+1,i.to(tl.float32));tl.store(P+r*4+2,b);tl.store(P+r*4+3,j.to(tl.float32))
@triton.jit
def scatter_candidates(P,Y,M:tl.constexpr,V:tl.constexpr):
 r=tl.program_id(0);k=tl.arange(0,16);rank=k//2;kind=k%2
 v=tl.load(P+(rank*M+r)*4+kind*2);i=tl.load(P+(rank*M+r)*4+kind*2+1).to(tl.int32)
 # duplicate IDs carry identical source logits, hence identical stores.
 tl.store(Y+r*V+i,v)
@triton.jit
def assemble(X,Y,M:tl.constexpr,N:tl.constexpr,V:tl.constexpr,B:tl.constexpr):
 o=tl.program_id(0)*B+tl.arange(0,B);r=o//V;c=o%V;src=(c//N*M+r)*N+c%N
 v=tl.load(X+src,o<M*V,other=0).to(tl.float32);tl.store(Y+o,v,o<M*V)
def raw_ag(pc,out,inp):
 from sglang.srt.distributed.device_communicators.pynccl import buffer_type,ncclDataTypeEnum,cudaStream_t
 pc.nccl.ncclAllGather(buffer_type(inp.data_ptr()),buffer_type(out.data_ptr()),inp.numel(),ncclDataTypeEnum.from_torch(inp.dtype),pc.comm,cudaStream_t(torch.cuda.current_stream().cuda_stream))
def reduced(x,ag,rank):
 m,n=x.shape;v=n*8;p=torch.empty((m,4),device=x.device);g=torch.empty((m*8,4),device=x.device)
 local_candidates[(m,)](x,p,n,n*rank,triton.next_power_of_2(n),num_warps=8)
 ag(g,p)
 y=torch.full((m,v),-float('inf'),device=x.device,dtype=torch.float32)
 scatter_candidates[(m,)](g,y,m,v)
 return y

def install_logits(cls):
 import os,json,pathlib
 if os.environ.get('METAINFER_GLM_FLASH_ENABLE_REDUCED_GREEDY_HEAD')!='1':return
 from sglang.srt.distributed.parallel_state import get_tp_group
 orig=cls.__init__;ordinal=[0]
 def init(self,*args,**kw):
  orig(self,*args,**kw)
  assert self.vocab_size==154880 and self.do_tensor_parallel_all_gather
  assert not self.use_attn_tp_group and not self.do_tensor_parallel_all_gather_dp_attn
  original=self._logits_gatherer;component=ordinal[0];ordinal[0]+=1;count=[0]
  def gather(x):
   group=get_tp_group();assert group.world_size==8
   assert x.dim()==2 and x.shape[1]==19360 and x.dtype==torch.bfloat16 and x.is_contiguous()
   if x.shape[0]==0:return original(x)
   y=reduced(x,lambda o,i:group.all_gather_into_tensor(o,i),group.rank_in_group)
   if not torch.cuda.is_current_stream_capturing() and count[0]<2 and pathlib.Path('/var/log/meta-infer/reduced-check-arm').exists():
    ref=original(x).float().clone()
    assert torch.isfinite(ref).all(), 'nonfinite full logits'
    assert torch.equal(y.argmax(-1),ref.argmax(-1)), 'greedy mismatch'
    yy=y.clone()
    for e in [154820,154827,154829]:yy[:,e]=-float('inf');ref[:,e]=-float('inf')
    assert torch.equal(yy.argmax(-1),ref.argmax(-1)), 'EOS-masked greedy mismatch'
    count[0]+=1
    dest=pathlib.Path('/var/log/meta-infer/reduced-head');dest.mkdir(exist_ok=True)
    (dest/('rank%d-component%d.json'%(group.rank_in_group,component))).write_text(json.dumps(dict(checks=count[0],shape=list(x.shape),argmax_equal=True,eos_masked_argmax_equal=True)))
   return y
  self._logits_gatherer=gather
 cls.__init__=init

def install_request_guard(cls):
 import os
 if os.environ.get('METAINFER_GLM_FLASH_ENABLE_REDUCED_GREEDY_HEAD')!='1':return
 original=cls._validate_one_request
 def validate(self,obj,input_ids):
  eos=set(self.model_config.hf_eos_token_id or set()) | set(self.tokenizer.additional_stop_token_ids or set())
  if self.tokenizer.eos_token_id is not None:eos.add(self.tokenizer.eos_token_id)
  if eos!={154820,154827,154829}:raise ValueError("Reduced prototype EOS set mismatch")
  p=obj.sampling_params
  if not isinstance(p,dict):raise ValueError('Reduced greedy prototype requires explicit native sampling parameters')
  good=(p.get('temperature',1.)==0 or p.get('top_k')==1)
  # Native all-greedy branches skip top-p/min-p filtering. Model defaults may set top_p=.95.
  good=good and p.get('frequency_penalty',0.)==0. and p.get('presence_penalty',0.)==0. and p.get('repetition_penalty',1.)==1.
  good=good and not any(p.get(k) for k in ['logit_bias','json_schema','regex','ebnf','structural_tag','watermark','custom_params','stop_token_ids','beam_width'])
  good=good and not any(getattr(obj,k,None) for k in ['return_logprob','token_ids_logprob','custom_logit_processor','lora_path'])
  if not good:raise ValueError('Reduced greedy prototype supports only greedy generation without penalties, bias, grammar, logprobs, custom stop-token IDs or LoRA')
  return original(self,obj,input_ids)
 cls._validate_one_request=validate

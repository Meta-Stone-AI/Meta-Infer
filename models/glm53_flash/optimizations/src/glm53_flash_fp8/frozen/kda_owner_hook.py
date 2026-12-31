"""Assign KDA output projections to CP8 owners and preserve the small-input path."""
import importlib.util,json,os,pathlib,re,weakref

def install(namespace):
 if os.environ.get('METAINFER_GLM_FLASH_ENABLE_KDA_OWNER','0')!='1':return
 import torch,torch.distributed as dist
 from sglang.srt.layers.linear import RowParallelLinear
 from sglang.srt.layers.quantization.fp8_utils import cutlass_w8a8_block_fp8_linear_with_fallback as linear
 from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8 as quant
 from sglang.srt.runtime_context import get_parallel
 path='/opt/meta-infer/glm_flash/kda_owner_kernels.py';spec=importlib.util.spec_from_file_location('kda_owner_kernels',path)
 kernels=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernels)
 original_init=RowParallelLinear.__init__
 original_rs=namespace['attn_cp_interleave_reduce_scatter']
 bump=namespace['_METAINFER_KDA_FP8_BUMP']
 limit=int(os.environ.get('METAINFER_GLM_FLASH_KDA_OWNER_CHECK_LIMIT','0'));assert limit in (0,150)
 arm_file=os.environ.get('METAINFER_GLM_FLASH_KDA_OWNER_CHECK_TRIGGER_FILE')
 armed=arm_file is not None and pathlib.Path(arm_file).is_file()
 if not armed:limit=0
 evidence=pathlib.Path(os.environ.get('METAINFER_GLM_FLASH_KDA_OWNER_LOG_DIR','/root/.cache/kda_owner'))
 layers={0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38,40,41,42,44}
 state=dict(check_limit=limit,startup_recorded=False,checks=0,owned_calls=0,bypasses=0,pending=None,registered=[],cache_bytes=0,checked_layers={})

 def consume(hidden):
  token=getattr(hidden,'_metainfer_kda_completed_cp_shard',None)
  if token is None:return original_rs(hidden)
  p=get_parallel();assert token['rank']==p.attn_cp_rank and p.attn_cp_size==p.tp_size==8
  assert hidden.shape==(2048,4096) and hidden.dtype==torch.bfloat16
  assert state['pending'] is not None and state['pending']() is hidden
  assert token['global_rows']==16384 and token['source_rank_order']==tuple(range(8))
  del hidden._metainfer_kda_completed_cp_shard;state['pending']=None;state['bypasses']+=1
  if token['last_check']:
   assert state['checks']==150 and state['bypasses']==state['owned_calls']
   evidence.mkdir(parents=True,exist_ok=True)
   value=dict(status='PASS_REAL_ACTIVATION_AND_CONSUMED_LOCAL_SUM',rank=p.tp_rank,checks=state['checks'],
    owned_calls=state['owned_calls'],consumed_local_sums=state['bypasses'],checked_layers=state['checked_layers'],
    registered_layers=sorted(set(state['registered'])),cache_bytes_at_receipt=state['cache_bytes'],
    final_output_bits_equal=True,partial_gemm_bits_equal=True,output_fp8_bytes_and_scales_equal=True,
    scope='150 actual16K KDA o-projection inputs per rank; original local CP sum reference; original mHC/SSM not changed; not a full-model accuracy claim.')
   target=evidence/('rank'+str(p.tp_rank)+'.json');tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(target)
  return hidden

 def init(self,input_size,output_size,*args,**kwargs):
  original_init(self,input_size,output_size,*args,**kwargs)
  prefix=kwargs.get('prefix') or '';match=re.search(r'layers\.(\d+)\.',prefix)
  if not match or int(match[1]) not in layers or not prefix.endswith('.o_proj') or (input_size,output_size)!=(8192,4096):return
  idx=int(match[1]);assert self.weight.shape==(4096,1024) and self.weight.dtype==torch.bfloat16
  assert not self.reduce_results and self.bias is None and self.weight.is_contiguous()
  state['registered'].append(idx);original_forward=self.forward
  if not state['startup_recorded']:
   p=get_parallel();evidence.mkdir(parents=True,exist_ok=True)
   (evidence/('mode-rank'+str(p.tp_rank)+'-pid'+str(os.getpid())+'.json')).write_text(json.dumps(dict(rank=p.tp_rank,pid=os.getpid(),check_limit=limit,armed_at_install=armed,arm_file=arm_file),indent=2)+'\n')
   state['startup_recorded']=True
  cache={}
  def forward(input_):
   # No activation or geometry change on Decode/Verify, small/ragged prefills,
   # captures, or where the original folded permutation cannot describe the rows.
   if input_.shape!=(16384,1024) or input_.dtype!=torch.bfloat16 or torch.cuda.is_current_stream_capturing():return original_forward(input_)
   p=get_parallel()
   assert (p.tp_size,p.attn_cp_size,p.attn_dp_size,p.pp_size)==(8,8,1,1)
   assert p.tp_rank==p.attn_cp_rank and p.tp_group.ranks==p.attn_cp_group.ranks==list(range(8))
   perm=namespace['_CP_PERM']['quant'];got=perm(input_,'o') if perm is not None else None
   if got is None:return original_forward(input_)
   assert state['pending'] is None,'Previous owned shard was not consumed by its CP boundary'
   checking=state['checks']<limit
   expected=expected_parts=None
   if checking:
    ref=original_forward(input_)[0]
    expected_parts=torch.empty_like(ref);dist.all_to_all_single(expected_parts,ref,group=p.attn_cp_group.device_group)
    expected=original_rs(ref)
   # Match the original o-projection's pass/cache lifecycle even though its
   # GEMM is replaced. Otherwise skipped o calls retain all previous QKV scratch.
   bump(idx)
   if not cache:
    wq,ws=kernels._quant_block(self.weight.detach())
    qw=torch.empty((8*4096,1024),device=input_.device,dtype=torch.uint8)
    sw=torch.empty((8*32,8),device=input_.device,dtype=torch.float32)
    dist.all_gather_into_tensor(qw,wq.view(torch.uint8),group=p.attn_cp_group.device_group)
    dist.all_gather_into_tensor(sw,ws,group=p.attn_cp_group.device_group)
    cache.update(q=qw,s=sw);state['cache_bytes']+=qw.numel()+sw.numel()*4
   qa,sa=got
   qr=torch.empty_like(qa,dtype=torch.uint8);sr=torch.empty((16384,8),device=input_.device,dtype=torch.float32)
   dist.all_to_all_single(qr,qa.view(torch.uint8),group=p.attn_cp_group.device_group)
   dist.all_to_all_single(sr,sa.contiguous(),group=p.attn_cp_group.device_group)
   parts=[]
   for src in range(8):
    q=qr[src*2048:(src+1)*2048].view(torch.float8_e4m3fn)
    s=sr[src*2048:(src+1)*2048].T.contiguous().T
    parts.append(linear(q,cache['q'][src*4096:(src+1)*4096].view(torch.float8_e4m3fn),[128,128],
      cache['s'][src*32:(src+1)*32],input_scale=s))
   partials=torch.cat(parts,dim=0);qy,sy=quant(partials,128)
   output=torch.empty((2048,4096),device=input_.device,dtype=torch.bfloat16)
   kernels._cp_rs_sum_kernel[(2048,4)](qy,sy,output,2048,4096,128,8,1024)
   if checking:
    eq,es=quant(expected_parts,128)
    bits=(torch.equal(expected_parts.view(torch.int16),partials.view(torch.int16)) and
      torch.equal(eq.view(torch.uint8),qy.view(torch.uint8)) and torch.equal(es,sy) and
      torch.equal(expected.view(torch.int16),output.view(torch.int16)))
    valid=torch.tensor([int(bits)],device=input_.device);dist.all_reduce(valid,op=dist.ReduceOp.MIN,group=p.attn_cp_group.device_group)
    assert valid.item()==1,('Real KDA projection owner byte mismatch',idx,p.tp_rank)
    state['checks']+=1;state['checked_layers'][idx]=state['checked_layers'].get(idx,0)+1
   state['owned_calls']+=1;state['pending']=weakref.ref(output)
   output._metainfer_kda_completed_cp_shard=dict(rank=p.attn_cp_rank,global_rows=16384,layer=idx,
    source_rank_order=tuple(range(8)),last_check=checking and state['checks']==limit)
   return output,None
  self.forward=forward
 RowParallelLinear.__init__=init
 namespace['attn_cp_interleave_reduce_scatter']=consume
 namespace['_METAINFER_KDA_OWNER_STATE']=state
 print('[MetaInfer-KDA-owner] isolated16K owner path installed; all other shapes original',flush=True)

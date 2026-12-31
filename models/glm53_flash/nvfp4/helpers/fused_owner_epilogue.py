"""Keep FP8 group-128 rounding in registers when only the CP sum consumes it."""
import torch
import triton
import triton.language as tl
@triton.jit
def fused_contiguous(P,Y,R:tl.constexpr,H:tl.constexpr,B:tl.constexpr):
 row=tl.program_id(0);cols=tl.program_id(1)*B+tl.arange(0,B)
 acc=tl.zeros((B,),tl.float32)
 for src in tl.static_range(8):
  x=tl.load(P+(src*R+row)*H+cols).to(tl.float32).reshape(B//128,128)
  amax=tl.maximum(tl.max(tl.abs(x),1),1.e-10)
  q=(x*(448.0/amax[:,None])).to(tl.float8e4nv)
  scale=amax/448.0
  acc+= (q.to(tl.float32)*scale[:,None]).reshape(B)
 tl.store(Y+row*H+cols,acc.to(tl.bfloat16))
@triton.jit
def fused_list(P0,P1,P2,P3,P4,P5,P6,P7,Y,R:tl.constexpr,H:tl.constexpr,B:tl.constexpr):
 row=tl.program_id(0);cols=tl.program_id(1)*B+tl.arange(0,B)
 acc=tl.zeros((B,),tl.float32)
 for src in tl.static_range(8):
  if src==0:p=P0
  elif src==1:p=P1
  elif src==2:p=P2
  elif src==3:p=P3
  elif src==4:p=P4
  elif src==5:p=P5
  elif src==6:p=P6
  else:p=P7
  x=tl.load(p+row*H+cols).to(tl.float32).reshape(B//128,128)
  amax=tl.maximum(tl.max(tl.abs(x),1),1.e-10)
  q=(x*(448.0/amax[:,None])).to(tl.float8e4nv)
  scale=amax/448.0
  acc+= (q.to(tl.float32)*scale[:,None]).reshape(B)
 tl.store(Y+row*H+cols,acc.to(tl.bfloat16))
def contiguous(y,block=1024,warps=4):
 r=y.shape[0]//8;h=y.shape[1];out=torch.empty((r,h),device=y.device,dtype=torch.bfloat16)
 fused_contiguous[(r,h//block)](y,out,r,h,block,num_warps=warps);return out
def separate(parts,block=1024,warps=4):
 r,h=parts[0].shape;out=torch.empty((r,h),device=parts[0].device,dtype=torch.bfloat16)
 fused_list[(r,h//block)](*parts,out,r,h,block,num_warps=warps);return out

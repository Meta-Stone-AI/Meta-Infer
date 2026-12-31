/***************************************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

// Native SM120 NVFP4 MMA operand layout follows NVIDIA CUTLASS mma_sm120.hpp
// and mma_traits_sm120.hpp, distributed under BSD-3-Clause. Public reference
// copies at CUTLASS v4.8.0:
// https://github.com/NVIDIA/cutlass/blob/098de2a652cf8f00fd70b2df54051c7eccbb855a/include/cute/arch/mma_sm120.hpp
// https://github.com/NVIDIA/cutlass/blob/098de2a652cf8f00fd70b2df54051c7eccbb855a/include/cute/atom/mma_traits_sm120.hpp
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
using bf=__nv_bfloat16;
using u=uint32_t;
using b=uint8_t;
__device__ __forceinline__ float rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t fp4x2(float hi, float lo) {
  uint32_t d;
  asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ void quantize16(const float* v, uint32_t& q0, uint32_t& q1, uint8_t& sf, float global) {
  float amax = 0.f;
#pragma unroll
  for (uint32_t i = 0; i < 16; ++i)
    amax = fmaxf(amax, fabsf(v[i]));
  __nv_fp8_e4m3 f(global * (amax * rcp(6.f)));
  sf = f.__x;
  float scale = amax != 0.f ? rcp(static_cast<float>(f) * rcp(global)) : 0.f;
  q0 = 0;
  q1 = 0;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    q0 |= fp4x2(v[2 * i + 1] * scale, v[2 * i] * scale) << (8 * i);
    q1 |= fp4x2(v[8 + 2 * i + 1] * scale, v[8 + 2 * i] * scale) << (8 * i);
  }
}
template <uint32_t G>
__device__ __forceinline__ uint32_t sf_index(uint32_t row, uint32_t group) {
  return (row / 128) * (128 * G) + (row % 32) * 16 + ((row % 128) / 32) * 4 + (group / 4) * 512 + group % 4;
}
__device__ __forceinline__ void
mma(float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfa,
    uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// GLM TP8 EP1 only. 384 x (16 BF16) -> 96 x 64 FP4 + UE4M3.
struct Work { u q[768]; u s[96]; };
struct Mid { u q[32]; u s[4]; };
__global__ void input_q(const bf* x, const float* scale, Work* out) {
  int r=blockIdx.y, g=blockIdx.x*32+threadIdx.x;
  const uint4* src=reinterpret_cast<const uint4*>(x+r*6144+16*g);
  uint4 tmp[2]={src[0],src[1]};
  float val[16];
#pragma unroll
  for(int i=0;i<16;i++) val[i]=float(reinterpret_cast<bf*>(tmp)[i]);
  quantize16(val,out[r].q[g*2],out[r].q[g*2+1],reinterpret_cast<b*>(out[r].s)[g],*scale);
}

template<int K,int SPLIT,class X>
__device__ __forceinline__ float2 mul(const uint4* __restrict__ w,const u* __restrict__ sf,
                                     const X* __restrict__ x,int tile,int part){
  const int lane=threadIdx.x%32;
#ifndef NATIVE
  const int first=tile*K;
#endif
  float a=0,b0=0,c=0,d=0;
#ifdef TILE
  constexpr int Warps=K==96?2*SPLIT:8;
  __shared__ uint4 stage[Warps][16][9];
  int warp=threadIdx.x/32;
#pragma unroll 1
  for(int j=0;j<K/SPLIT;j+=4){
    const int firstk=part*(K/SPLIT)+j;
#pragma unroll
    for(int l=0;l<4;l++){
      int row=lane/8+l*4, col=lane%8;
      stage[warp][row][col]=w[((tile*16+row)*K+firstk)*2+col];
    }
    __syncwarp();
#pragma unroll
    for(int l=0;l<4;l++){
      const int k=firstk+l;
      const u addr=u(__cvta_generic_to_shared(&stage[warp][lane%16][l*2+lane/16]));
      uint4 v;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr) : "memory");
      u s=sf[sf_index<K*4>(tile*16+lane/4+(lane%2)*8,k*4)/4];
      const u* q=x->q+k*8+(lane%4);
      mma(a,b0,c,d,v.x,v.y,v.z,v.w,q[0],q[4],s,x->s[k]);
    }
    __syncwarp();
  }
#else
#pragma unroll 4
  for(int j=0;j<K/SPLIT;j++){
    int k=part*(K/SPLIT)+j;
#ifdef NATIVE
    // Native SGLang storage, no second copy. Each lane consumes a 4B quarter of a 16B segment.
    const int r=tile*16+lane/4;
    const u* ptr=reinterpret_cast<const u*>(w)+(r*K+k)*8+(lane%4);
    uint4 v=make_uint4(ptr[0],ptr[K*64],ptr[4],ptr[K*64+4]);
    u s=sf[sf_index<K*4>(r+(lane%2)*8,k*4)/4];
#else
    uint4 v=w[(first+k)*32+lane];
    u s=sf[(first+k)*16+(lane/4)*2+(lane%2)];
#endif
    const u* q=x->q+k*8+(lane%4);
    mma(a,b0,c,d,v.x,v.y,v.z,v.w,q[0],q[4],s,x->s[k]);
  }
#endif
  return make_float2(a,c);
}

// One CTA per (route, 16 hidden coordinates), half of the warps per gate/up projection.
// SPLIT=1 preserves the native MMA K order. Larger SPLIT reorders accumulations.
template<int SPLIT,int MODE>
__global__ void fc1(const Work* __restrict__ x,const uint4* __restrict__ w,
    const u* __restrict__ sf,const int* __restrict__ ids,const float* __restrict__ alpha,
    const float* __restrict__ qscale,Mid* out) {
  __shared__ float partial[2*SPLIT][16];
  __shared__ float act[16];
  int route=blockIdx.y, e=u(ids[route])<256?ids[route]:0, group=blockIdx.x;
  int warp=threadIdx.x/32,lane=threadIdx.x%32;
  int tile=e*32+group+(warp/SPLIT)*16;
  float2 y=mul<96,SPLIT>(w,sf,x+route/8,tile,warp%SPLIT);
  if(lane%4==0){
    partial[warp][lane/4]=y.x;
    partial[warp][lane/4+8]=y.y;
  }
  __syncthreads();
  int i=threadIdx.x;
  if(i<16){
    float a=partial[0][i], b0=partial[SPLIT][i];
#pragma unroll
    for(int j=1;j<SPLIT;j++){ a+=partial[j][i]; b0+=partial[j+SPLIT][i]; }
    a*=alpha[e]; b0*=alpha[e];
    if(MODE&1){a=float(bf(a));b0=float(bf(b0));}
    if(MODE&4){float t=a;a=b0;b0=t;}
    float v=(a/(1.f+__expf(-a)))*b0;
    act[i]=(MODE&2)?float(bf(v)):v;
  }
  __syncwarp();
  if(i==0) quantize16(act,out[route].q[group*2],out[route].q[group*2+1],
        reinterpret_cast<uint8_t*>(out[route].s)[group],*qscale);
}

// Eight warps process one output slice. No [M, 8, 6144] materialization.
template<bool ROUND,bool FMA=false>
__global__ void fc2(const Mid* __restrict__ x,const uint4* __restrict__ w,
    const u* __restrict__ sf,const int* __restrict__ ids,const float* __restrict__ alpha,
    const float* __restrict__ rw,bf* out) {
  __shared__ float partial[8][16];
  int r=blockIdx.y, slot=threadIdx.x/32, lane=threadIdx.x%32;
  int route=r*8+slot,e=u(ids[route])<256?ids[route]:0,block=blockIdx.x;
  float2 y=mul<4,1>(w,sf,x+route,e*384+block,0);
  if(lane%4==0){
    float a=u(ids[route])<256?y.x*alpha[e]:0.f, b0=u(ids[route])<256?y.y*alpha[e]:0.f;
    partial[slot][lane/4]=(ROUND?float(bf(a)):a)*(FMA?1.f:rw[route]);
    partial[slot][lane/4+8]=(ROUND?float(bf(b0)):b0)*(FMA?1.f:rw[route]);
  }
  __syncthreads();
  if(threadIdx.x<16){
    float v=0;
#pragma unroll
    for(int j=0;j<8;j++)v=FMA?fmaf(partial[j][threadIdx.x],rw[r*8+j],v):v+partial[j][threadIdx.x];
    out[r*6144+block*16+threadIdx.x]=bf(v);
  }
}

#ifdef GROUPED
#include "grouped_moe.cuh"
#endif
extern "C" int launch(cudaStream_t stream,int m,int split,int mode,int mask,
 const bf* x,const int* ids,const float* rw,const uint4* w1,const u* s1,
 const uint4* w2,const u* s2,const float* a1,const float* a2,const float* q1,
 const float* q2,Work* xq,Mid* tmp,bf* out){
  if(mask&1) input_q<<<dim3(12,m),32,0,stream>>>(x,q1,xq);
#define FC1(S,M) fc1<S,M><<<dim3(16,m*8),64*S,0,stream>>>(xq,w1,s1,ids,a1,q2,tmp)
#define PICK(S) switch(mode&7){ case 0: FC1(S,0);break;case 1: FC1(S,1);break;case 2: FC1(S,2);break;case 3: FC1(S,3);break;case 4: FC1(S,4);break;case 5: FC1(S,5);break;case 6: FC1(S,6);break;case 7: FC1(S,7);break; default:return -1; }
#ifdef GROUPED
  Groups* groups=reinterpret_cast<Groups*>(tmp+8*m);
#ifdef TRIM
  // At most 256 nonempty bins. Every additional 8-route chunk costs 8 more inputs.
  int cap=m<=32?8*m:256+(m-32);
#else
  int cap=m*8;
#endif
#ifdef LOOP
  int g1=cap<64?cap:64, g2=cap<32?cap:32;
#else
  int g1=cap,g2=cap;
#endif
  if(mask&2){
    group_routes<<<1,512,0,stream>>>(ids,m*8,groups);
    if(split==8) grouped_fc1<8><<<dim3(16,g1),512,0,stream>>>(xq,w1,s1,groups,a1,q2,tmp);
    else grouped_fc1<4><<<dim3(16,g1),256,0,stream>>>(xq,w1,s1,groups,a1,q2,tmp);
  }
#elif defined(SERVICE)
  if(mask&2){FC1(8,7);}
#else
  if(mask&2){
    if(split==1){PICK(1)}else if(split==4){PICK(4)}else if(split==8){PICK(8)}else return -2;
  }
#endif
  if(mask&4){
#ifdef GROUP2
    bf* partial=reinterpret_cast<bf*>(groups+1);
    grouped_fc2<<<dim3(384/FC2WARPS,g2),32*FC2WARPS,0,stream>>>(tmp,w2,s2,groups,a2,ids,partial);
    finalize<<<dim3(24/FINALV,m),256,0,stream>>>(partial,rw,out);
#else
    if(mode&16) fc2<true,true><<<dim3(384,m),256,0,stream>>>(tmp,w2,s2,ids,a2,rw,out);
    else if(mode&8) fc2<true><<<dim3(384,m),256,0,stream>>>(tmp,w2,s2,ids,a2,rw,out);
    else fc2<false><<<dim3(384,m),256,0,stream>>>(tmp,w2,s2,ids,a2,rw,out);
#endif
  }
  return int(cudaPeekAtLastError());
}

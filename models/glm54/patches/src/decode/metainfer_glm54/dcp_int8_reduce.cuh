#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <math_constants.h>

namespace sglang {
namespace dcp_reduce {
// 4 peers. 1 warp computes one of 8 output heads per query row. A persistent
// two-slot mailbox per (row,source) works for arbitrary CUDA-graph batch changes.
// Before sending epoch n+2 the peer must have read n+1 from the consumer, so
// every consumer has finished n on its ordered stream. No inter-GPU RMW.
constexpr int R=1024;
struct Box {
  uint2 values[8][R][32];
  float2 wide[8][R];
  unsigned int ready[8][R];
  unsigned int epoch[R];
};
static_assert(sizeof(Box)<5*1024*1024);
__device__ __forceinline__ unsigned acquire(unsigned* p) {
  unsigned v; asm volatile ("ld.acquire.sys.global.u32 %0, [%1];":"=r"(v):"l"(p):"memory");return v;
}
__device__ __forceinline__ void release(unsigned* p,unsigned v) {
  asm volatile ("st.release.sys.global.u32 [%0],%1;"::"l"(p),"r"(v):"memory");
}
struct Args {
  const int64_t* ptr;
  const __nv_bfloat16* v;
  const float* z;
  __nv_bfloat16* out;
  int r,rows,vb,vh,zb,zh;
  bool base_e;
};
template<int POLICY>
__global__ void push(Args a) {
  const int lane=threadIdx.x&31;
  const int j=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
  if(j>=a.rows)return;
  const int b=j>>3, h=j&7, rank=a.r;
  auto box=reinterpret_cast<Box*>(a.ptr[rank]);
  unsigned tick=0;
  if(!lane){tick=box->epoch[j]+1; box->epoch[j]=tick;}
  tick=__shfl_sync(0xffffffff,tick,0);
  const int slot=(tick&1)*4;
  const int srcslot=slot+rank;
  // nvfp4 DSA gives strided heads after Q replication and V preprojection.
  const auto v=a.v+b*a.vb+h*a.vh;
  const auto z=a.z+b*a.zb+h*a.zh;
  uint4 x[4]; float logz[4];
  #pragma unroll
  for(int p=0;p<4;p++){
     x[p]=reinterpret_cast<const uint4*>(v+(8*p)*a.vh)[lane];
     logz[p]=z[(8*p)*a.zh];
     if(p!=rank) {
        auto dst=reinterpret_cast<Box*>(a.ptr[p]);
        float f[8],maxa=1e-18f;
        #pragma unroll
        for(int k=0;k<8;k++){
          f[k]=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&x[p])[k]);
          maxa=fmaxf(maxa,fabsf(f[k]));
        }
        #pragma unroll
        for(int d=16;d;d/=2) maxa=fmaxf(maxa,__shfl_xor_sync(0xffffffff,maxa,d));
        const float inv=127.f/maxa;
        uint2 val;
        #pragma unroll
        for(int k=0;k<8;k++) reinterpret_cast<signed char*>(&val)[k]=static_cast<signed char>(__float2int_rn(f[k]*inv));
        dst->values[srcslot][j][lane]=val;
        if(!lane)dst->wide[srcslot][j]=make_float2(logz[p],maxa*(1.f/127.f));
     }
  }
  // A single publisher per warp. All peer writes happen before the release.
  if constexpr(POLICY==0)__threadfence_system();
  __syncwarp();
  if(!lane){
     #pragma unroll
     for(int p=0;p<4;p++)if(p!=rank){
       auto dst=reinterpret_cast<Box*>(a.ptr[p]);
       release(&dst->ready[srcslot][j],tick);
     }
     unsigned long long start=clock64();
     #pragma unroll
     for(int p=0;p<4;p++)if(p!=rank){
        while(acquire(&box->ready[slot+p][j])!=tick) {
            // Fail this context on loss of a peer rather than spinning forever.
            if(clock64()-start>12000000000ull) asm volatile("trap;");
        }
     }
  }
  __syncwarp();
  uint2 packed[4]; float scale[4];
  float mx=-CUDART_INF_F;
  #pragma unroll
  for(int p=0;p<4;p++){
     if(p!=rank){
        packed[p]=box->values[slot+p][j][lane];
        float2 info=box->wide[slot+p][j];
        logz[p]=info.x;scale[p]=info.y;
     }
     if(!isfinite(logz[p]))logz[p]=-CUDART_INF_F;
     mx=fmaxf(mx,logz[p]);
  }
  if(mx==-CUDART_INF_F)mx=0.f;
  float sums[8]={};float weight=0;
  #pragma unroll
  for(int p=0;p<4;p++){
     float w=exp2f((logz[p]-mx)*(a.base_e?1.4426950408889634f:1.f));
     weight+=w;
     const float sw=p==rank ? w : w*scale[p];
     #pragma unroll
     for(int k=0;k<8;k++){
        const float v=p==rank ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&x[p])[k])
             : float(reinterpret_cast<const signed char*>(&packed[p])[k]);
        sums[k]=fmaf(v,sw,sums[k]);
     }
  }
  uint4 o;
  #pragma unroll
  for(int k=0;k<8;k++)reinterpret_cast<__nv_bfloat16*>(&o)[k]=__float2bfloat16_rn(sums[k]/fmaxf(weight,1.f));
  reinterpret_cast<uint4*>(a.out)[j*32+lane]=o;
}
}  // namespace dcp_reduce
template<int POLICY>
void dcp_peer_reduce(tvm::ffi::TensorView v, tvm::ffi::TensorView lse,tvm::ffi::TensorView peers,
                tvm::ffi::TensorView out, int64_t rank, bool base_e, int64_t warps) {
   using namespace host;
   using namespace dcp_reduce;
   SymbolicSize B={"B"};
   auto device=SymbolicDevice{};
   device.set_options<kDLCUDA>();
   TensorMatcher({B,32,256}).with_strides({-1,-1,1}).with_dtype<bf16_t>().with_device(device).verify(v);
   TensorMatcher({B,32}).with_strides({-1,-1}).with_dtype<float>().with_device(device).verify(lse);
   TensorMatcher({4}).with_dtype<int64_t>().with_device(device).verify(peers);
   TensorMatcher({B,8,256}).with_dtype<bf16_t>().with_device(device).verify(out);
   int r=int(B.unwrap())*8;
   CHECK_HOST(rank>=0 && rank<4 && r>0 && r<=R && warps>=1 && warps<=8);
   CHECK_HOST((v.stride(0)%8)==0 && (v.stride(1)%8)==0);
   Args a{static_cast<const int64_t*>(peers.data_ptr()),
          static_cast<const __nv_bfloat16*>(v.data_ptr()),static_cast<const float*>(lse.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),int(rank),r,
          int(v.stride(0)),int(v.stride(1)),int(lse.stride(0)),int(lse.stride(1)),base_e};
   CHECK_HOST((r+warps-1)/warps <= 156);
   host::LaunchKernel(uint32_t((r+warps-1)/warps),uint32_t(warps*32),device.unwrap())(push<POLICY>,a);
}
} // namespace sglang

// Step5 gate, 352*4096 BF16 weights, FP32 output. Each expert keeps its own logit.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace {
using BF=__nv_bfloat16;
using U=unsigned;
__device__ __forceinline__ void product(float4& acc,uint4 a,U b0,U b1){
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x),"+f"(acc.y),"+f"(acc.z),"+f"(acc.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
template<int GROUPS,int SLICES,int WARPS>
__global__ void partial(const uint4* __restrict__ weights,const U* __restrict__ x,
                        float* __restrict__ tmp,int rows){
    const int t=threadIdx.x, w=t/32,l=t%32,z=l/4,h=l%4;
    const int expert=blockIdx.x%22;
    const int slice=blockIdx.x/22;
    const int y=blockIdx.y*GROUPS*8;
    float4 acc[GROUPS]={};
    constexpr int ITER=256/SLICES/WARPS;
    static_assert(ITER>0 && ITER*WARPS*SLICES==256);
    #pragma unroll 8
    for(int k=0;k<ITER;k++){
        int j=(w+slice*WARPS)*ITER+k;
        uint4 a=weights[(expert*256+j)*32+l];
        #pragma unroll
        for(int i=0;i<GROUPS;i++){
            int r=y+i*8+z;
            int off=(r<rows?r:0)*2048+j*8+h;
            product(acc[i],a,x[off],x[off+4]);
        }
    }
    __shared__ float4 sh[GROUPS][WARPS][32];
    #pragma unroll
    for(int i=0;i<GROUPS;i++) sh[i][w][l]=acc[i];
    __syncthreads();
    if(w>=GROUPS)return;
    float4 q=sh[w][0][l];
    #pragma unroll
    for(int i=1;i<WARPS;i++){
        float4 v=sh[w][i][l];
        q.x+=v.x; q.y+=v.y; q.z+=v.z; q.w+=v.w;
    }
    int r=y+w*8+2*h;
    if(r>=rows)return;
    float* out=tmp+(slice*rows+r)*352+16*expert+z;
    out[0]=q.x;out[8]=q.z;out[352]=q.y;out[360]=q.w;
}
template<int S>
__global__ void reduce(const float4* __restrict__ partial,float4* __restrict__ final,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 a=partial[i];
    #pragma unroll
    for(int u=1;u<S;u++){
        float4 b=partial[u*n+i];
        a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w;
    }
    final[i]=a;
}
}
extern "C" int router(const uint4* w,const U* x,float* tmp,float* out,int m,int c,cudaStream_t s){
    if(m<=0||m%4||m>96)return int(cudaErrorInvalidValue);
    #define GEMM(G,S,W) {partial<G,S,W><<<dim3(22*S,(m+8*G-1)/(8*G)),W*32,0,s>>>(w,x,S==1?out:tmp,m); if(S!=1)reduce<S><<<(m*88+63)/64,64,0,s>>>((float4*)tmp,(float4*)out,m*88);}
    switch(c){
        case 0:GEMM(1,1,16);break;
        case 1:GEMM(1,2,8);break;
        case 2:GEMM(1,4,8);break;
        case 3:GEMM(1,8,4);break;
        case 4:GEMM(1,16,4);break;
        case 5:GEMM(2,1,16);break;
        case 6:GEMM(2,2,8);break;
        case 7:GEMM(2,4,8);break;
        case 8:GEMM(2,8,4);break;
        case 9:GEMM(2,16,4);break;
        case 10:GEMM(4,2,8);break;
        case 11:GEMM(4,4,8);break;
        case 12:GEMM(4,8,4);break;
        case 13:GEMM(4,16,4);break;
        case 14:GEMM(4,1,16);break;
        case 15:GEMM(2,1,8);break;
        default:return int(cudaErrorInvalidValue);
    }
    return int(cudaPeekAtLastError());
}

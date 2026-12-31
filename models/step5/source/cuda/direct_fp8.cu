// Small M per-channel FP8 projection for SM120.
// Warp K partitions are reduced inside the block. No second kernel.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using U=unsigned;
using BF=__nv_bfloat16;
namespace {

__device__ __forceinline__ void product(float4& acc, uint4 a, U b0, U b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc.x),"+f"(acc.y),"+f"(acc.z),"+f"(acc.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}

template<int WARPS,int GROUPS,int K>
__global__ void direct(const U* __restrict__ x,const uint4* __restrict__ weight,
                       const float* __restrict__ sx,const float* __restrict__ sw,
                       BF* __restrict__ output,int m,int n){
    static_assert(K%(32*WARPS)==0);
    int t=threadIdx.x,warp=t/32,lane=t%32;
    int c=lane%4,group=lane/4;
    __shared__ float4 partial[WARPS][GROUPS][32];
    float4 acc[GROUPS]={};
    #pragma unroll 4
    for(int step=0;step<K/(32*WARPS);++step){
        int k=step*WARPS+warp;
        uint4 a=weight[blockIdx.x*K+k*32+lane];
        #pragma unroll
        for(int j=0;j<GROUPS;j++){
            int r=j*8+group;
            int idx=(r<m?r:0)*(K/4)+k*8+c;
            U b0=x[idx],b1=x[idx+4];
            product(acc[j],a,b0,b1);
        }
    }
    #pragma unroll
    for(int j=0;j<GROUPS;++j)partial[warp][j][lane]=acc[j];
    __syncthreads();
    if(warp<GROUPS){
        int row=8*warp+2*c;
        if(row>=m)return;
        float4 v=partial[0][warp][lane];
        #pragma unroll
        for(int k=1;k<WARPS;k++){
            auto q=partial[k][warp][lane];
            v.x+=q.x;v.y+=q.y;v.z+=q.z;v.w+=q.w;
        }
        int col=blockIdx.x*16+2*group;
        float2 scal=((const float2*)sw)[col/2];
        float2 s=((const float2*)sx)[row/2];
        auto out=(__nv_bfloat162*)(output+row*n+col);
        out[0]=__floats2bfloat162_rn((v.x*s.x)*scal.x,(v.z*s.x)*scal.y);
        out[n/2]=__floats2bfloat162_rn((v.y*s.y)*scal.x,(v.w*s.y)*scal.y);
    }
}
template<int K,int G>
int dispatch(const U* x,const uint4* weight,const float* sx,const float* sw,
             BF* output,int m,int n,int warps,cudaStream_t stream){
    #define LAUNCH(W) direct<W,G,K><<<n/16,W*32,0,stream>>>(x,weight,sx,sw,output,m,n)
    if(warps==8){ LAUNCH(8); }
    else if constexpr(G<=4){
        if(warps==16){ LAUNCH(16); }
        else if(warps==4){ LAUNCH(4); }
        else return (int)cudaErrorInvalidValue;
    }else return (int)cudaErrorInvalidValue;
    return (int)cudaPeekAtLastError();
    #undef LAUNCH
}
}
extern "C" int projection(const U* x,const uint4* weight,const float* sx,const float* sw,
                         BF* output,int m,int n,int k,int warps,cudaStream_t stream){
    if(m<=0||m>64||m%4||n%16||!x||!weight||!sx||!sw||!output)return (int)cudaErrorInvalidValue;
    #define SEL(K,G) if(k==K&&m<=G*8)return dispatch<K,G>(x,weight,sx,sw,output,m,n,warps,stream)
    #define R(K) SEL(K,1); SEL(K,2); SEL(K,3); SEL(K,4); SEL(K,6); SEL(K,8)
    R(4096); R(1536);
    return (int)cudaErrorInvalidValue;
}

#pragma once
// SM120, 4 ranks, serialized launches on identical streams per rank.
// Each CTA owns a pair of slots across replays even if neighboring shapes change.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
using bf=__nv_bfloat16;
struct alignas(128) Box {
    unsigned tag[4][32];
    unsigned tick[32];
    unsigned char data[2][4][4608]; // 512 lanes x 9 bytes
};
struct Peers { Box* b[4]; };
struct Vec {float f[16];};
struct Bits {uint2 q; unsigned char s;};
__device__ __forceinline__ Vec read_x(const bf *x) {
    Vec y;
    uint4 t[2]={reinterpret_cast<const uint4*>(x)[0],reinterpret_cast<const uint4*>(x)[1]};
    #pragma unroll
    for(int i=0;i<8;i++){
        float2 v=__bfloat1622float2(reinterpret_cast<__nv_bfloat162*>(t)[i]);
        y.f[2*i]=v.x; y.f[2*i+1]=v.y;
    }
    return y;
}
__device__ __forceinline__ void write_y(bf *y,const Vec &v){
    uint4 t[2];
    #pragma unroll
    for(int i=0;i<8;i++)reinterpret_cast<__nv_bfloat162*>(t)[i]=__floats2bfloat162_rn(v.f[2*i],v.f[2*i+1]);
    reinterpret_cast<uint4*>(y)[0]=t[0];reinterpret_cast<uint4*>(y)[1]=t[1];
}
__device__ __forceinline__ Bits encode16(const Vec &v,float a,float peak){
    float g=peak>0 ? peak*(1.f/2688.f):1.f;
    unsigned s=__nv_cvt_float_to_fp8(a/(6.f*g),__NV_SATFINITE,__NV_E4M3);
    float sf=__half2float(__nv_cvt_fp8_to_halfraw(s,__NV_E4M3));
    float inv=sf>0?1.f/(g*sf):0.f;
#ifdef NVFP4_LOGIT_GAPS
    // Keep non-maximal logits distinct from the tile winner after rounding.
    Vec z;
    #pragma unroll
    for(int u=0;u<16;u++)z.f[u]=v.f[u]>0?fmaxf(.5f,v.f[u]*inv):v.f[u];
#endif
    // Bit lane i of the warp factor occupies the sign of positive E4M3 scale i.
    Bits r;
    r.s=s|(((__float_as_uint(g)>>(threadIdx.x&31))&1)<<7);
    #pragma unroll
    for(int i=0;i<2;i++){
        unsigned u;
        asm("{ .reg .b8 a,b,c,d; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;"
            " cvt.rn.satfinite.e2m1x2.f32 b,%4,%3; cvt.rn.satfinite.e2m1x2.f32 c,%6,%5;"
            " cvt.rn.satfinite.e2m1x2.f32 d,%8,%7; mov.b32 %0,{a,b,c,d}; }" :
#ifdef NVFP4_LOGIT_GAPS
            "=r"(u) : "f"(z.f[i*8]),"f"(z.f[i*8+1]),"f"(z.f[i*8+2]),"f"(z.f[i*8+3]),
            "f"(z.f[i*8+4]),"f"(z.f[i*8+5]),"f"(z.f[i*8+6]),"f"(z.f[i*8+7]));
#else
            "=r"(u) : "f"(v.f[i*8]*inv),"f"(v.f[i*8+1]*inv),"f"(v.f[i*8+2]*inv),"f"(v.f[i*8+3]*inv),
            "f"(v.f[i*8+4]*inv),"f"(v.f[i*8+5]*inv),"f"(v.f[i*8+6]*inv),"f"(v.f[i*8+7]*inv));
#endif
        if(i==0)r.q.x=u;else r.q.y=u;
    }
    return r;
}
__device__ __forceinline__ Bits pack(const Vec &v){
    float a=0;
    #pragma unroll
    for(int i=0;i<16;i++){
#ifdef NVFP4_LOGIT_GAPS
        // Negative logit tags are already E2M1 values, outside the scale domain.
        a=fmaxf(a,v.f[i]);
#else
        a=fmaxf(a,fabsf(v.f[i]));
#endif
    }
    float peak=a;
    #pragma unroll
    for(int j=16;j;j>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,j));
    return encode16(v,a,peak);
}
__device__ __forceinline__ void accumulate(Vec &r,Bits v){
    float g=__uint_as_float(__ballot_sync(0xffffffff,(v.s&128)!=0));
    float f=g*__half2float(__nv_cvt_fp8_to_halfraw(v.s&127,__NV_E4M3));
#ifdef NVFP4_LOGIT_GAPS
    if(!f)f=1.e-24f;
#endif
    #pragma unroll
    for(int i=0;i<2;i++){
        unsigned a[4];
        asm("{.reg .b8 a,b,c,d; mov.b32 {a,b,c,d},%4;"
            " cvt.rn.f16x2.e2m1x2 %0,a; cvt.rn.f16x2.e2m1x2 %1,b;"
            " cvt.rn.f16x2.e2m1x2 %2,c; cvt.rn.f16x2.e2m1x2 %3,d;}" :
            "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(i==0?v.q.x:v.q.y));
        #pragma unroll
        for(int j=0;j<4;j++){
            float2 pair=__half22float2(*reinterpret_cast<__half2*>(&a[j]));
#ifdef NVFP4_LOGIT_GAPS
            r.f[i*8+2*j]   = pair.x < 0 ? pair.x : pair.x*f;
            r.f[i*8+2*j+1] = pair.y < 0 ? pair.y : pair.y*f;
#else
            r.f[i*8+2*j]+=pair.x*f; r.f[i*8+2*j+1]+=pair.y*f;
#endif
        }
    }
}
__device__ __forceinline__ void send(unsigned char* p,int i,int lanes,Bits v){
    reinterpret_cast<uint2*>(p)[i]=v.q;
    p[lanes*8+i]=v.s;
}
__device__ __forceinline__ Bits load(const unsigned char* p,int i,int lanes){
    return {reinterpret_cast<const uint2*>(p)[i],p[lanes*8+i]};
}
template<class Group> __device__ __forceinline__ void sync(Group ptr,int rank,unsigned epoch) {
    __syncthreads();
    int t=threadIdx.x;
    if(t<4 && t!=rank){
        auto dst=&ptr.b[t][blockIdx.x].tag[rank][0];
        auto src=&ptr.b[rank][blockIdx.x].tag[t][0];
        asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(dst),"r"(epoch):"memory");
        unsigned val,round=0;
        do{
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(val):"l"(src):"memory");
            if(++round>100000000)asm volatile("trap;");
        }while(int(val-epoch)<0);
    }
    __syncthreads();
}

// Experiment for Step5 on SM120. The eight token columns in an MMA tile
// refer to different rows for *one* expert. All original gates are retained.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>

namespace {
using BF = __nv_bfloat16;
using B2 = __nv_bfloat162;
using U = unsigned;
using Byte = unsigned char;
constexpr int LAST=52, MAX_M=96, GROUPS=LAST+MAX_M;
struct Index {
    int nt;
    int owner[GROUPS];
    int token[GROUPS][8];
    int local[MAX_M*8];
};
struct alignas(128) Work {
    uint2 data[GROUPS*64*32];
    unsigned scales[GROUPS*64*8];
    uint2 mid[GROUPS*24*32];
    unsigned midscales[GROUPS*24*8];
    BF proj[GROUPS*8*4096];
    Index idx;
};

__global__ void make_index(Index *out,const int* __restrict__ ids,int count,int low,int width){
    __shared__ int counts[LAST],offset[LAST],nt;
    int i=threadIdx.x;
    if(i<LAST) counts[i]=0;
    if(i==0) nt=0;
    __syncthreads();
    unsigned e=i<count?unsigned(ids[i]-low):~0u;
    int offset_in_expert=e<unsigned(width)?atomicAdd(&counts[e],1):0;
    __syncthreads();
    if(i<width && counts[i]>0){
        const int n=(counts[i]+7)/8, base=atomicAdd(&nt,n);
        offset[i]=base;
        for(int j=0;j<n;++j) out->owner[base+j]=i;
        for(int j=counts[i];j<8*n;++j) out->token[base+j/8][j%8]=-1;
    }
    __syncthreads();
    if(i==0) out->nt=nt;
    if(i<count){
        int local=-1;
        if(e<unsigned(width)){
            local=offset[e]*8+offset_in_expert;
            out->token[local/8][local%8]=i/8;
        }
        out->local[i]=local;
    }
}

__device__ __forceinline__ float inv(float x){
    float t;
    asm("rcp.approx.ftz.f32 %0,%1;":"=f"(t):"f"(x));
    return t;
}
__device__ __forceinline__ float quant(float amax, float gs, Byte* sf,bool write){
    __nv_fp8_e4m3 s(gs*(amax*inv(6.f)));
    if(write) *sf=s.__x;
    return amax!=0.f? inv(float(s)*inv(gs)):0.f;
}
__device__ __forceinline__ U q2(float x,float y){
    return __nv_cvt_float2_to_fp4x2(make_float2(x,y),__NV_E2M1,cudaRoundNearest);
}
__device__ __forceinline__ float round_bf(float f){return __bfloat162float(__float2bfloat16_rn(f));}

// B for each expert tile as [8,4,2] uint32 per k64, plus four scales per row.
__global__ void expand(const BF* __restrict__ x,const float* __restrict__ gs,Work* w){
    const int t=threadIdx.x, sub=t%8, r=t/8%8, k=t/64;
    for(int it=blockIdx.x;it<w->idx.nt*16;it+=gridDim.x){
        int id=it/16, g=it*4+k;
        int token=w->idx.token[id][r];
        uint4 v=token<0?make_uint4(0,0,0,0):
            ((const uint4*)x)[token*512+(g%64)*8+sub];
        B2* a=(B2*)&v;
        B2 peak=__hmax2(__habs2(a[0]),__habs2(a[1]));
        peak=__hmax2(peak,__hmax2(__habs2(a[2]),__habs2(a[3])));
        float m=fmaxf(float(peak.x),float(peak.y));
        m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
        float factor=quant(m,gs[0],(Byte*)(w->scales+g*8+r)+sub/2,!(sub&1));
        U packed=0;
        #pragma unroll
        for(int j=0;j<4;++j){
            float2 f=__bfloat1622float2(a[j]);
            packed|=q2(f.x*factor,f.y*factor)<<(j*8);
        }
        ((unsigned*)(w->data+g*32))[r*8+(sub%4)*2+sub/4]=packed;
    }
}
__device__ __forceinline__ void dot4(float (&c)[4],uint4 a,uint2 b,U sa,U sb){
    asm volatile(
     "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
     : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(sa),"r"(sb));
}
__device__ __forceinline__ float activation(float up, float gate, float alpha, float limit){
    gate=round_bf(alpha*gate);
    up=round_bf(alpha*up);
    float swish=gate*inv(1.f+__expf(-gate));
    return round_bf(fminf(swish,limit)*fmaxf(-limit,fminf(up,limit)));
}
// Each lane writes two adjacent features for each of its two token rows.
// Feature order is prepared once when loading the checkpoint.
__device__ __forceinline__ void finish_fc1(Work* w,int tile,int nb,float f0,float f1,
                                             int row,int ch,float gs){
    float a=fmaxf(fabsf(f0),fabsf(f1));
    #pragma unroll
    for(int k=4;k<=16;k*=2) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,k));
    int g=tile*24+nb/4;
    float s=quant(a,gs,(Byte*)(w->midscales+g*8+row)+nb%4,ch==0);
    int f=nb%4*8+ch;
    ((Byte*)(w->mid+g*32+row*4))[(f%16)/4*8+(f/16)*4+f%4]=q2(f0*s,f1*s);
}

// The first projection uses one warp for a gate tile and its up tile.
// The second projection uses a variable number of adjoining output tiles.
template<bool FC1,int WARPS,int TILES,int UNROLL>
__global__ void projection(const uint4* __restrict__ wt,
                           const unsigned* __restrict__ sf,
                           const float* __restrict__ alpha,
                           const float* __restrict__ limit,
                           const float* __restrict__ gs,
                           Work* __restrict__ w){
    constexpr int NK=FC1?64:24, NB=FC1?96:256;
    constexpr int GROUP_SIZE=NB/(WARPS*TILES), ACCS=FC1?2*TILES:TILES;
    static_assert(NB%(WARPS*TILES)==0);
    const int lane=threadIdx.x%32, warp=threadIdx.x/32, ch=lane/4, row=lane%4*2;
    int nt=w->idx.nt;
    for(int pos=blockIdx.x;pos<nt*GROUP_SIZE;pos+=gridDim.x){
        int tile=pos/GROUP_SIZE;
        int e=w->idx.owner[tile];
        int nb=((pos%GROUP_SIZE)*WARPS+warp)*TILES;
        int a0=(e*(FC1?192:256)+nb)*NK;
        const uint2* xptr=(FC1?w->data:w->mid)+tile*NK*32;
        const U* sptr=(FC1?w->scales:w->midscales)+tile*NK*8;
        const float multiplier=alpha[e];
        float accum[ACCS][4]={};
        #pragma unroll UNROLL
        for(int k=0;k<NK;++k){
            uint2 b=xptr[k*32+lane];
            U sb=sptr[k*8+ch];
            #pragma unroll
            for(int z=0;z<ACCS;++z){
                int o=a0+k+(z%TILES+(z/TILES)*NB)*NK;
                uint4 a=wt[o*32+lane];
                U sa=sf[o*16+ch*2+(lane&1)];
                dot4(accum[z],a,b,sa,sb);
            }
        }
        #pragma unroll
        for(int j=0;j<TILES;++j){
            #pragma unroll
            for(int p=0;p<2;++p){
                if constexpr(FC1){
                    // CUTLASS Step5 consumes linear rows first and gate rows second.
                    float f0=activation(accum[j][p],accum[j+TILES][p],multiplier,limit[e]);
                    float f1=activation(accum[j][2+p],accum[j+TILES][2+p],multiplier,limit[e]);
                    finish_fc1(w,tile,nb+j,f0,f1,row+p,ch,gs[0]);
                }else{
                    ((B2*)w->proj)[(tile*8+row+p)*2048+(nb+j)*8+ch]=
                        __floats2bfloat162_rn(accum[j][p]*multiplier,accum[j][2+p]*multiplier);
                }
            }
        }
    }
}

__global__ void combine(const float* __restrict__ probs,const Work* __restrict__ w,
                        BF* __restrict__ y){
    const int m=blockIdx.x/2,c=(blockIdx.x%2)*256+threadIdx.x;
    float2 v[4]={};
    #pragma unroll 2
    for(int t=0;t<8;++t){
        int loc=w->idx.local[m*8+t];
        if(loc<0) continue;
        float a=probs[m*8+t];
        uint4 val=((const uint4*)w->proj)[loc*512+c];
        #pragma unroll
        for(int j=0;j<4;++j){
            float2 f=__bfloat1622float2(((B2*)&val)[j]);
            v[j].x=fmaf(a,f.x,v[j].x);
            v[j].y=fmaf(a,f.y,v[j].y);
        }
    }
    uint4 o;
    #pragma unroll
    for(int j=0;j<4;++j)((B2*)&o)[j]=__floats2bfloat162_rn(v[j].x,v[j].y);
    ((uint4*)y)[m*512+c]=o;
}
} // namespace

extern "C" int scratch_bytes(){return sizeof(Work);}
extern "C" int swarp(const BF* x, const int* ids, const float* probs,BF* y,
                    const uint4* w1,const uint4* w2,
                    const float* i1,const U* s1,const float* a1,
                    const float* i2,const U* s2,const float* a2,const float* lim,
                    void* workspace,int m,int first,int width,int mode,cudaStream_t stream){
    Work* w=static_cast<Work*>(workspace);
    if(m<1||m>MAX_M||width<1||width>LAST) return int(cudaErrorInvalidValue);
    make_index<<<1,m<=32?256:m<=64?512:768,0,stream>>>(&w->idx,ids,8*m,first,width);
    expand<<<312,256,0,stream>>>(x,i1,w);
    #define RUN1(W,T,U,G) projection<true,W,T,U><<<G,W*32,0,stream>>>(w1,s1,a1,lim,i2,w)
    #define RUN2(W,T,U,G) projection<false,W,T,U><<<G,W*32,0,stream>>>(w2,s2,a2,nullptr,nullptr,w)
    switch(mode & 15){
        case 0: RUN1(4,1,4,624); break;
        case 1: RUN1(2,1,8,1248); break;
        case 2: RUN1(4,1,8,936); break;
        case 3: RUN1(2,1,4,936); break;
        case 4: RUN1(1,1,4,1872); break;
        case 5: RUN1(2,2,4,936); break;
        case 6: RUN1(4,1,16,624); break;
        case 7: RUN1(1,1,8,1560); break;
        default:return int(cudaErrorInvalidValue);
    }
    switch(mode>>4){
        case 0: RUN2(4,2,4,624); break;
        case 1: RUN2(4,1,8,1248); break;
        case 2: RUN2(4,2,8,936); break;
        case 3: RUN2(2,2,4,936); break;
        case 4: RUN2(2,1,8,1560); break;
        case 5: RUN2(4,4,4,936); break;
        case 6: RUN2(4,1,24,1248); break;
        case 7: RUN2(2,2,8,1560); break;
        default:return int(cudaErrorInvalidValue);
    }
    combine<<<m*2,256,0,stream>>>(probs,w,y);
    return int(cudaPeekAtLastError());
}

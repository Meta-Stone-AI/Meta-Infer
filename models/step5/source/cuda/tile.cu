// Microkernel variant with 128-byte panels of weights and block scales.
// Share the original rounding, quantization, expansion and reduction code.
#define scratch_bytes old_scratch_bytes
#define swarp old_swarp
#include "warp_moe.cu"
#undef scratch_bytes
#undef swarp

namespace {
struct alignas(128) StreamWork {
    Work main;
    int nproject;
    int tile[GROUPS];
};

// A projection block may cover one or two adjacent groups from the same expert.
template<bool DUAL>
__global__ void index_stream(StreamWork* s,const int* __restrict__ ids,int count,int low,int width){
    Index* out=&s->main.idx;
    __shared__ int counts[LAST],offset[LAST],nt,nproject;
    int i=threadIdx.x;
    if(i<LAST) counts[i]=0;
    if(i==0){ nt=0; nproject=0; }
    __syncthreads();
    unsigned e=i<count?unsigned(ids[i]-low):~0u;
    int col=e<unsigned(width)?atomicAdd(&counts[e],1):0;
    __syncthreads();
    if(i<width && counts[i]>0){
        const int n=(counts[i]+7)/8, base=atomicAdd(&nt,n);
        offset[i]=base;
        if constexpr(DUAL){
            const int p=atomicAdd(&nproject,(n+1)/2);
            for(int j=0;j<n;j+=2)s->tile[p+j/2]=(i<<12)+2*(base+j)+int(j+1<n);
        }
        for(int j=0;j<n;++j)out->owner[base+j]=i;
        for(int j=counts[i];j<8*n;++j)out->token[base+j/8][j%8]=-1;
    }
    __syncthreads();
    if(i==0){
        out->nt=nt;
        s->nproject=DUAL?nproject:nt;
    }
    if(i<count){
        int local=-1;
        if(e<unsigned(width)){
            local=offset[e]*8+col;
            out->token[local/8][local%8]=i/8;
        }
        out->local[i]=local;
    }
}

template<bool UP,int WARPS,int SPLIT,int UNROLL,int PANELS>
__device__ __forceinline__ void calculate(Work* w,int e,int tile,int nb,bool again,
                           const uint4* __restrict__ panel,
                           const float* __restrict__ alpha,
                           const float* __restrict__ limit,
                           const float* __restrict__ gs){
    constexpr int NK=UP?64:24,NB=UP?96:256,ACCS=UP?2:1;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32, ch=lane/4, row=lane%4*2;
    const int part=warp%SPLIT;
    const uint2* xptr=(UP?w->data:w->mid)+tile*NK*32;
    const U* sptr=(UP?w->scales:w->midscales)+tile*NK*8;
    const float multiplier=alpha[e];
    const uint4* aptr=panel+((e*NB+nb)*NK+part*(NK/SPLIT))*ACCS*36;
    float acc[ACCS][PANELS][4]={};
    #pragma unroll UNROLL
    for(int q=0;q<NK/SPLIT;++q){
        uint4 a[ACCS];
        U sa[ACCS];
        const int k=q+part*(NK/SPLIT);
        #pragma unroll
        for(int j=0;j<ACCS;++j){
            a[j]=aptr[q*36*ACCS+j*32+lane];
            sa[j]=((const U*)(aptr+q*36*ACCS+32*ACCS))[j*16+ch*2+(lane&1)];
        }
        #pragma unroll
        for(int b=0;b<PANELS;++b){
            uint2 x=xptr[(k+b*NK)*32+lane];
            U sb=sptr[(k+b*NK)*8+ch];
            #pragma unroll
            for(int j=0;j<ACCS;++j)dot4(acc[j][b],a[j],x,sa[j],sb);
        }
    }
    if constexpr(SPLIT>1){
        __shared__ float4 tmp[ACCS][PANELS][WARPS][32];
        #pragma unroll
        for(int j=0;j<ACCS;++j){
            #pragma unroll
            for(int b=0;b<PANELS;++b){
                auto v=acc[j][b];
                if(part)tmp[j][b][warp][lane]=make_float4(v[0],v[1],v[2],v[3]);
            }
        }
        __syncthreads();
        if(part==0){
            #pragma unroll
            for(int j=0;j<ACCS;++j){
                #pragma unroll
                for(int b=0;b<PANELS;++b){
                    #pragma unroll
                    for(int r=1;r<SPLIT;++r){
                        auto q=tmp[j][b][warp+r][lane];
                        acc[j][b][0]+=q.x;
                        acc[j][b][1]+=q.y;
                        acc[j][b][2]+=q.z;
                        acc[j][b][3]+=q.w;
                    }
                }
            }
        }
        if(again)__syncthreads();
    }
    if(part==0){
        #pragma unroll
        for(int b=0;b<PANELS;++b){
            #pragma unroll
            for(int p=0;p<2;++p){
                if constexpr(UP){
                    float f0=activation(acc[0][b][p],acc[1][b][p],multiplier,limit[e]);
                    float f1=activation(acc[0][b][2+p],acc[1][b][2+p],multiplier,limit[e]);
                    finish_fc1(w,tile+b,nb,f0,f1,row+p,ch,gs[0]);
                }else{
                    ((B2*)w->proj)[((tile+b)*8+row+p)*2048+nb*8+ch]=
                        __floats2bfloat162_rn(acc[0][b][p]*multiplier,acc[0][b][2+p]*multiplier);
                }
            }
        }
    }
}

template<bool FC1,int WARPS,int SPLIT,int UNROLL,int MINIMUM>
__global__ __launch_bounds__(WARPS*32,MINIMUM) void stream_projection(const uint4* __restrict__ panel,
                           const float* __restrict__ alpha,
                           const float* __restrict__ limit,
                           const float* __restrict__ gs,StreamWork* __restrict__ s){
    constexpr int NB=FC1?96:256, GROUP_SIZE=NB*SPLIT/WARPS;
    static_assert(WARPS%SPLIT==0 && NB%(WARPS/SPLIT)==0);
    const int nt=s->nproject;
    for(int pos=blockIdx.x;pos<nt*GROUP_SIZE;pos+=gridDim.x){
        int slot=pos/GROUP_SIZE;
        int info=s->tile[slot];
        int e=info>>12, tile=(info>>1)&2047;
        bool again=pos+gridDim.x<nt*GROUP_SIZE;
        int nb=(pos%GROUP_SIZE)*(WARPS/SPLIT)+threadIdx.x/(32*SPLIT);
        if(info&1){
            calculate<FC1,WARPS,SPLIT,UNROLL,2>(&s->main,e,tile,nb,again,panel,alpha,limit,gs);
        }else{
            calculate<FC1,WARPS,SPLIT,UNROLL,1>(&s->main,e,tile,nb,again,panel,alpha,limit,gs);
        }
    }
}

template<bool DUAL>
int dispatch_stream(const BF* x,const int* ids,const float* probs,BF* y,
                    const uint4* w1,const uint4* w2,
                    const float* i1,const float* a1,
                    const float* i2,const float* a2,const float* lim,
                    StreamWork* s,int m,int first,int width,int mode,cudaStream_t stream){
    Work* w=&s->main;
    index_stream<DUAL><<<1,m<=32?256:m<=64?512:768,0,stream>>>(s,ids,8*m,first,width);
    expand<<<312,256,0,stream>>>(x,i1,w);

    #define ONE(W,U,G,L) stream_projection<true,W,4,U,L><<<G,W*32,0,stream>>>(w1,a1,lim,i2,s)
    #define TWO(W,U,G,L) stream_projection<false,W,2,U,L><<<G,W*32,0,stream>>>(w2,a2,nullptr,nullptr,s)
    switch(mode & 15){
        case 0: ONE(4,16,1560,1);break;
        case 1: ONE(4,16,1560,6);break;
        case 2: ONE(4,16,1560,8);break;
        case 3: ONE(4,8,1560,8);break;
        case 4: ONE(4,16,1872,1);break;
        case 5: ONE(4,16,2496,1);break;
        case 6: ONE(4,16,1248,1);break;
        case 7: ONE(4,16,3120,6);break;
        case 8: ONE(8,16,936,1);break;
        case 9: ONE(8,16,1248,3);break;
        case 10: ONE(8,8,1248,3);break;
        case 11: ONE(4,4,1872,8);break;
        default:return int(cudaErrorInvalidValue);
    }
    switch((mode>>4)&15){
        case 0: TWO(4,12,1872,1);break;
        case 1: TWO(4,12,1872,6);break;
        case 2: TWO(4,12,1872,8);break;
        case 3: TWO(4,6,1872,8);break;
        case 4: TWO(4,12,2496,1);break;
        case 5: TWO(4,12,3120,1);break;
        case 6: TWO(4,12,1560,1);break;
        case 7: TWO(4,12,3744,6);break;
        case 8: TWO(2,12,3744,1);break;
        case 9: TWO(2,12,4992,10);break;
        case 10: TWO(8,12,1248,1);break;
        case 11: TWO(8,6,1248,3);break;
        default:return int(cudaErrorInvalidValue);
    }
    combine<<<m*2,256,0,stream>>>(probs,w,y);
    return int(cudaPeekAtLastError());
}
}
extern "C" int scratch_bytes(){return sizeof(StreamWork);}
extern "C" int swarp(const BF* x,const int* ids,const float* probs,BF* y,
                    const uint4* w1,const uint4* w2,
                    const float* i1,const U* s1,const float* a1,
                    const float* i2,const U* s2,const float* a2,const float* lim,
                    void* workspace,int m,int first,int width,int mode,cudaStream_t stream){
    if(m<1||m>MAX_M||width<1||width>LAST||mode<0||mode>511||
       (const U*)w1+width*3072*512!=s1 || (const U*)w2+width*4096*192!=s2)
        return int(cudaErrorInvalidValue);
    auto* s=static_cast<StreamWork*>(workspace);
    return dispatch_stream<true>(x,ids,probs,y,w1,w2,i1,a1,i2,a2,lim,s,m,first,width,mode,stream);
}

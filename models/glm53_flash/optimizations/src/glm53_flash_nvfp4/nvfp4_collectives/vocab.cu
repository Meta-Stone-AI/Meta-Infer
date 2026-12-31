#define NVFP4_LOGIT_GAPS
#include "wire.cuh"
#include <math_constants.h>

// One warp encodes 512 logits. Four warps share a block epoch and
// consume their own 4 tiles from each sender, on a single serialized stream.
constexpr int NC=128,W=38720;
struct alignas(64) Tile {
    uint2 q[32];
    unsigned char s[32];
    float mx;
};
struct alignas(128) Slot {
    unsigned tag[4][32]; unsigned tick[32];
    Tile data[2][4][116];
};
static_assert(sizeof(Slot)*NC<=37*1024*1024);
struct Routes {Slot *b[4];};
__global__ void __launch_bounds__(128,1)
vocab(const bf* x,bf* y,Routes p,int rank,int m){
    int l=threadIdx.x%32,b=blockIdx.x,w=threadIdx.x/32;
    Slot &self=p.b[rank][b];
    __shared__ unsigned tick;
    if(!threadIdx.x){tick=self.tick[0]+1;self.tick[0]=tick;}
    __syncthreads();
    unsigned k=tick;
    for(int j=w,i=b*4+w;i<m*76;i+=NC*4,j+=4){
        int row=i/76,col=(i%76)*512+l*16;
        Vec v={};
        if(col<W)v=read_x(x+row*W+col);
        float mx=-CUDART_INF_F;
        #pragma unroll
        for(int u=0;u<16;u++)
            if(col<W && isfinite(v.f[u]))mx=fmaxf(mx,v.f[u]);
        #pragma unroll
        for(int d=16;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,d));
        // Padding and special values never participate in max or scale.
        // Match the reserved negative gap codes in the Triton path.
        if(mx == -CUDART_INF_F) mx=0.f;
        #pragma unroll
        for(int u=0;u<16;u++){
            float x=v.f[u];
            v.f[u]=col>=W ? 0.f : isfinite(x) ? mx-x :
                   x == -CUDART_INF_F ? -1.f : x == CUDART_INF_F ? -2.f : -3.f;
        }
        Bits q=pack(v);
        #pragma unroll
        for(int r=0;r<4;r++){
            Tile &dst=p.b[(b+r)&3][b].data[k&1][rank][j];
            dst.q[l]=q.q;
            dst.s[l]=q.s;
            if(!l)dst.mx=mx;
        }
    }
    sync(p,rank,k);
    for(int j=w,i=b*4+w;i<m*76;i+=NC*4,j+=4){
        int row=i/76,col=(i%76)*512+l*16;
        #pragma unroll 1
        for(int r=0;r<4;r++){
            Tile &src=self.data[k&1][r][j];
            Vec v={};
            float mx=src.mx;
            accumulate(v,Bits{src.q[l],src.s[l]});
            #pragma unroll
            for(int u=0;u<16;u++){
                float gap=v.f[u];
                float val=mx-(gap>0?fmaxf(gap,fmaxf(fabsf(mx)*.0078125f,1.e-20f)):0.f);
                v.f[u]=gap == -1.f ? -CUDART_INF_F : gap == -2.f ? CUDART_INF_F :
                       gap == -3.f ? CUDART_NAN_F : val;
            }
            if(col<W)write_y(y+((row*4+r)*W+col),v);
        }
    }
}
extern "C" int metainfer_nvfp4_exchange(void *x,void *unused,void *y,void *p0,void *p1,void *p2,void *p3,int rank,int m,int rs,void *stream){
    if(m<1 || m>192 || rank<0 || rank>=4 || rs || unused)return -1;
    Routes p={{(Slot*)p0,(Slot*)p1,(Slot*)p2,(Slot*)p3}};
    vocab<<<NC,128,0,(cudaStream_t)stream>>>((bf*)x,(bf*)y,p,rank,m);
    return int(cudaGetLastError());
}

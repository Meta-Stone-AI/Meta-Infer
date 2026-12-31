#include "wire.cuh"

// Each rank holds the same unpadded global token IDs. Exactly one vocab
// shard owns a given row. The host verifies the shard mapping before launch.
constexpr int NC=128;
struct alignas(128) Slot {
    unsigned tag[4][32]; unsigned tick[32];
    unsigned char data[2][128][1152];
};
struct Routes { Slot *b[4]; };
static_assert(sizeof(Slot)*NC<=37*1024*1024);
__global__ void __launch_bounds__(128,1)
owner_push(const bf* x,const int64_t* ids,bf* y,Routes p,int rank,int chunks){
    int l=threadIdx.x,b=blockIdx.x;
    Slot &self=p.b[rank][b];
    __shared__ unsigned tick;
    __shared__ float peaks[4];
    __shared__ __align__(16) unsigned char scales[128];
    if(!l){tick=self.tick[0]+1;self.tick[0]=tick;}
    __syncthreads();
    unsigned k=tick;
    for(int j=0,i=b;i<chunks;i+=NC,++j){
        if(ids[i/2]/38720!=rank)continue;
        Vec v=read_x(x+i*2048+l*16);
        float a=0;
        #pragma unroll
        for(int u=0;u<16;u++)a=fmaxf(a,fabsf(v.f[u]));
        float peak=a;
        #pragma unroll
        for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
        if(!(l&31))peaks[l/32]=peak;
        __syncthreads();
        peak=fmaxf(peaks[(l>>6)*2],peaks[(l>>6)*2+1]);
        Bits q=encode16(v,a,peak);
        scales[l]=q.s;
        __syncthreads();
        #pragma unroll
        for(int r=0;r<4;++r){
            auto ptr=p.b[(r+b)&3][b].data[k&1][j];
            reinterpret_cast<uint2*>(ptr)[l]=q.q;
            if(l<32)reinterpret_cast<unsigned*>(ptr+1024)[l]=reinterpret_cast<unsigned*>(scales)[l];
        }
        __syncthreads();
    }
    sync(p,rank,k);
    for(int j=0,i=b;i<chunks;i+=NC,++j){
        Vec z={};
        accumulate(z,load(self.data[k&1][j],l,128));
        write_y(y+i*2048+l*16,z);
    }
}
extern "C" int metainfer_nvfp4_exchange(void *x,void *ids,void *y,void *p0,void *p1,void *p2,void *p3,int rank,int m,int rs,void *stream){
    if(!ids || m<1 || m>8192 || rank<0 || rank>=4 || rs)return -1;
    Routes p={{(Slot*)p0,(Slot*)p1,(Slot*)p2,(Slot*)p3}};
    owner_push<<<NC,128,0,(cudaStream_t)stream>>>((bf*)x,(int64_t*)ids,(bf*)y,p,rank,m*2);
    return int(cudaGetLastError());
}

#include "wire.cuh"

// ABI mask 2 selects quantized local inputs and E4M3 return, 128 values per scale.
extern "C" int metainfer_nvfp4_return_mode(){return 2;}
struct Pack8 { uint4 q; float s; };
__device__ __forceinline__ Pack8 pack8(const Vec &v){
    float a=0;
    #pragma unroll
    for(int i=0;i<16;i++)a=fmaxf(a,fabsf(v.f[i]));
    #pragma unroll
    for(int d=4;d;d>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d,8));
    Pack8 z;
    z.s=a>0?a*(1.f/448.f):1.f;
    float inv=1.f/z.s;
    #pragma unroll
    for(int i=0;i<16;i++)reinterpret_cast<unsigned char*>(&z.q)[i]=__nv_cvt_float_to_fp8(v.f[i]*inv,__NV_SATFINITE,__NV_E4M3);
    return z;
}
__device__ __forceinline__ void send8(unsigned char *p,int i,int lanes,Pack8 v){
    reinterpret_cast<uint4*>(p)[i]=v.q;
    if((i&7)==0)reinterpret_cast<float*>(p+lanes*16)[i/8]=v.s;
}
__device__ __forceinline__ Vec load8(const unsigned char *p,int i,int lanes){
    uint4 q=reinterpret_cast<const uint4*>(p)[i];
    float s=reinterpret_cast<const float*>(p+lanes*16)[i/8];
    Vec z;
    #pragma unroll
    for(int j=0;j<16;j++)z.f[j]=__half2float(__nv_cvt_fp8_to_halfraw(reinterpret_cast<unsigned char*>(&q)[j],__NV_E4M3))*s;
    return z;
}
// One push per peer, or scatter-quantize then broadcast the re-encoded sum.
// For the two-stage mode, stages use consecutive ticks and opposite slots.
template<int N,bool TWO> __global__ void __launch_bounds__(N,1)
ar(const bf *__restrict__ x,bf *y,Peers p,int rank){
    int t=threadIdx.x, block=blockIdx.x;
    Box &self=p.b[rank][block];
    __shared__ unsigned serial;
    if(t==0){serial=self.tick[0]+1;self.tick[0]=serial+int(TWO);}
    __syncthreads();
    unsigned k=serial;
    int idx=block*N+t;
    if constexpr(!TWO){
        Bits q=pack(read_x(x+idx*16));
        #pragma unroll
        for(int i=0;i<4;i++){
            // Rotate destination order across CTAs.
            int peer=(i+block)&3;
            send(p.b[peer][block].data[k&1][rank],t,N,q);
        }
        sync(p,rank,k);
        Vec sum={};
        #pragma unroll
        for(int r=0;r<4;r++)accumulate(sum,load(self.data[k&1][r],t,N));
        write_y(y+idx*16,sum);
    }else{
        constexpr int L=N/4;
        int peer=t/L, off=t%L;
        static_assert(L%32==0 && L*16+(L/8)*4<=4608);
        send(p.b[peer][block].data[k&1][rank],off,L,pack(read_x(x+idx*16)));
        sync(p,rank,k);
        if(t<L){
            Vec sum={};
            #pragma unroll
            for(int r=0;r<4;r++){
                accumulate(sum,load(self.data[k&1][r],t,L));
            }
            Pack8 red=pack8(sum);
            #pragma unroll
            for(int r=0;r<4;r++)send8(p.b[r][block].data[(k+1)&1][rank],t,L,red);

        }
        sync(p,rank,k+1);
        Vec z=load8(self.data[(k+1)&1][peer],off,L);

        write_y(y+idx*16,z);
    }
}
extern "C" int metainfer_nvfp4_all_reduce(void *x,void *y,void *p0,void *p1,void *p2,void *p3,int rank,int rows,int n,int two,void *stream){
    if(rows<=0 || rank<0 || rank>=4 || (n!=128 && n!=256 && n!=512) || rows*256%n || rows*256/n>128)return -1;
    Peers p={{(Box*)p0,(Box*)p1,(Box*)p2,(Box*)p3}};
    auto st=(cudaStream_t)stream;
    #define RUN(T,B) ar<T,B><<<rows*256/T,T,0,st>>>((bf*)x,(bf*)y,p,rank)
    #define CHOICE(T) if(n==T){if(two){RUN(T,true);}else{RUN(T,false);}}
    CHOICE(128)else CHOICE(256)else CHOICE(512)
    return int(cudaGetLastError());
}

// CP4 bulk. Each CTA owns chunk b+128*j for every shape and role. A chunk is
// 2048 BF16s per destination. Each of the 4 groups handles a different peer.
// No asynchronous readers outside the CTA. No inter-CTA synchronization.
constexpr int NC=128, TILE=2048, CHUNKS=4096, PACKED=1152;
struct alignas(128) CPBox {
    unsigned tag[4][32];
    unsigned tick[32];
    unsigned char data[2][4][CHUNKS/NC][PACKED];
};
struct CPPeers { CPBox *b[4]; };
template<bool RS,bool ADD>
__global__ void __launch_bounds__(512,1) cpbulk(const bf *x, const bf *res, bf *y, CPPeers p,int rank,int chunks){
    int t=threadIdx.x,peer=t/128,l=t%128, b=blockIdx.x;
    CPBox &self=p.b[rank][b];
    __shared__ unsigned tick;
    __shared__ float peaks[16];
    __shared__ __align__(16) unsigned char scales[512];
    if(t==0){tick=self.tick[0]+1;self.tick[0]=tick;}
    __syncthreads();
    unsigned k=tick;
    // Compute the same per-1024 multiplier as D. Duplicate each of its 32
    // bits once in each warp's nonnegative 16-value E4M3 scale sign bits.
    for(int j=0,i=b;i<chunks;i+=NC,++j){
        Vec v;
        float a=0;
        if(RS || peer==0){
            const int index=(i+(RS?peer*chunks:0))*TILE+l*16;
            v=read_x(x+index);
            if constexpr(ADD){
                Vec u=read_x(res+index);
                #pragma unroll
                for(int z=0;z<16;z++)v.f[z]=__bfloat162float(__float2bfloat16_rn(v.f[z]+u.f[z]));
            }
            #pragma unroll
            for(int z=0;z<16;z++)a=fmaxf(a,fabsf(v.f[z]));
            float peak=a;
            #pragma unroll
            for(int d=16;d;d>>=1)peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
            if((t&31)==0)peaks[t/32]=peak;
        }
        __syncthreads();
        if(RS || peer==0){
            float peak=fmaxf(peaks[(t>>6)*2],peaks[(t>>6)*2+1]);
            Bits q=encode16(v,a,peak);
            scales[t]=q.s;
            #pragma unroll
            for(int r=0;r<(RS?1:4);++r){
                int dst=RS?peer:((b+r)&3);
                auto ptr=p.b[dst][b].data[k&1][rank][j];
                reinterpret_cast<uint2*>(ptr)[l]=q.q;
            }
        }
        __syncthreads();
        if(l<32){
            int dst=RS?peer:((b+peer)&3);
            auto ptr=p.b[dst][b].data[k&1][rank][j]+1024;
            reinterpret_cast<unsigned*>(ptr)[l]=reinterpret_cast<unsigned*>(scales)[(RS?peer*32:0)+l];
        }
        __syncthreads();
    }
    // The final synchronization is required even for CTAs with no payload,
    // since all ranks must finish consuming a slot before a later reuse.
    sync(p,rank,k);
    if(!RS || peer==0){
        for(int j=0,i=b;i<chunks;i+=NC,++j){
            Vec z={};
            #pragma unroll
            for(int r=0;r<(RS?4:1);r++){
                int src=RS?r:peer;
                // The caller permits disjoint outputs or an exact shard alias.
                accumulate(z,load(self.data[k&1][src][j],l,128));
            }
            write_y(y+(i+(RS?0:peer*chunks))*TILE+l*16,z);
        }
    }
}
extern "C" int metainfer_nvfp4_exchange(void *x,void *res,void *y,void *p0,void *p1,void *p2,void *p3,int rank,int m,int rs,void *stream){
    if(m<=0 || m>2048 || rank<0 || rank>=4 || (!rs && res))return -1;
    CPPeers p={{(CPBox*)p0,(CPBox*)p1,(CPBox*)p2,(CPBox*)p3}};
    static_assert(sizeof(CPBox)*NC<=37*1024*1024);
    auto st=(cudaStream_t)stream;
    #define CP(R,A) cpbulk<R,A><<<NC,512,0,st>>>((bf*)x,(bf*)res,(bf*)y,p,rank,m*2)
    if(!rs){CP(false,false);}else if(res){CP(true,true);}else{CP(true,false);}
    return int(cudaGetLastError());
}

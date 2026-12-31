// Step5 TP8 four-step verification. The on-device history length is read on
// each graph replay. A page has 8 E4M3 vectors of 256 bytes in SW128 order.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace {
using U=unsigned;
__device__ __forceinline__ int read_idx(const void *p, long long off, int wide) {
    return wide ? int(((const int64_t*)p)[off]) : ((const int*)p)[off];
}
__device__ __forceinline__ void mma(float4& a, U q0,U q1,U q2,U q3,U k0,U k1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(a.x),"+f"(a.y),"+f"(a.z),"+f"(a.w)
        : "r"(q0),"r"(q1),"r"(q2),"r"(q3),"r"(k0),"r"(k1));
}

template<int PANELS,int WARPS>
__global__ void paged_index(const U* __restrict__ q,const void* __restrict__ w,
                 const U* __restrict__ keys,const void* __restrict__ token,
                 const void* __restrict__ requests,const void* __restrict__ pos,
                 float* __restrict__ out,int stride,int regions,int flags,float weight_scale) {
    int row=4*blockIdx.y;
    int lane=threadIdx.x%32, sub=lane%4, h=lane/4;
    int start=(blockIdx.x*WARPS+threadIdx.x/32)*PANELS;
    int req=read_idx(requests,row,flags&1);
    int max_live=0, live[4];
    #pragma unroll
    for(int i=0;i<4;++i){
        int p=read_idx(pos,row+i,flags&2);
        int id=read_idx(requests,row+i,flags&1);
        live[i]=id>0?min(regions,max(p/8,0)):0;
        max_live=max(max_live,live[i]);
    }
    if(req<=0 || max_live<=512 || start*8>=max_live)return;
    // A fragment is a pair of query heads 8 logical head-rows apart.
    const U* q0=q+(row*4+h)*64+sub;
    int f=row*4+h;
    float w0=(flags&8?float(((const __nv_bfloat16*)w)[f]):((const float*)w)[f])*weight_scale;
    float w1=(flags&8?float(((const __nv_bfloat16*)w)[f+8]):((const float*)w)[f+8])*weight_scale;
    for (int base=start;base*8<max_live;base+=gridDim.x*WARPS*PANELS){
        const U* p[PANELS];
        int slot[PANELS];
        float4 acc[PANELS]={};
        #pragma unroll
        for(int j=0;j<PANELS;++j){
            // Follow the actual physical mapping of each historical region.
            // A short final page can leave unused rows at arbitrary offsets.
            int hist=(base+j)*8+h;
            int t=hist<max_live?read_idx(token,(long long)req*stride+hist*8,flags&4):0;
            slot[j]=(t&63)/8;
            p[j]=keys+(long long)(t/64)*512+slot[j]*32+sub;
        }
        #pragma unroll
        for(int i=0;i<8;++i){
            int a=8*i;
            U x=q0[a],y=q0[a+512],z=q0[a+4],t=q0[a+516];
            #pragma unroll
            for(int j=0;j<PANELS;++j){
                int off=(i/4)*256+(((i%4)*2)^slot[j])*4;
                mma(acc[j],x,y,z,t,p[j][off],p[j][off^4]);
            }
        }
        #pragma unroll
        for(int j=0;j<PANELS;++j){
            int col=(base+j)*8+sub*2;
            float4 v=acc[j];
            float x=fmaxf(v.x,0.f)*w0, y=fmaxf(v.y,0.f)*w0;
            float z=fmaxf(v.z,0.f)*w1, t=fmaxf(v.w,0.f)*w1;
            #pragma unroll
            for(int mask=8;mask>=4;mask/=2){
                x+=__shfl_xor_sync(0xffffffff,x,mask);
                y+=__shfl_xor_sync(0xffffffff,y,mask);
                z+=__shfl_xor_sync(0xffffffff,z,mask);
                t+=__shfl_xor_sync(0xffffffff,t,mask);
            }
            // Four lanes store one complete vector of scores per row.
            if((h&3)==0){
                int r=h/4;
                float* a=out+(row+r)*regions+col;
                if(col<live[r])a[0]=x;
                if(col+1<live[r])a[1]=y;
                if(col<live[r+2])a[2*regions]=z;
                if(col+1<live[r+2])a[2*regions+1]=t;
            }
        }
    }
}
}
extern "C" int index4(const U* q,const void* w,const U* keys,const void* token,
            const void* requests,const void* pos,float* out,
            int stride,int regions,int rows,int flags,float scale,int mode,cudaStream_t stream) {
    if(rows<4||rows>96||rows%4!=0||regions<=512||stride<64)return int(cudaErrorInvalidValue);
    #define RUN(P,W,G) paged_index<P,W><<<dim3(G,rows/4),W*32,0,stream>>>(q,w,keys,token,requests,pos,out,stride,regions,flags,scale)
    switch(mode){
        case 0: RUN(1,4,512); break;
        case 1: RUN(2,4,256); break;
        case 2: RUN(2,2,512); break;
        case 3: RUN(4,2,256); break;
        case 4: RUN(2,4,512); break;
        case 5: RUN(2,4,128); break;
        case 6: RUN(4,4,256); break;
        case 7: RUN(1,8,256); break;
        default:return int(cudaErrorInvalidValue);
    }
    return int(cudaPeekAtLastError());
}

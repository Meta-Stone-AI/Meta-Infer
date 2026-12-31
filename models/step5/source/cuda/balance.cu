// Step5 decode EP8, one CTA per top-8 tensor. All TP ranks see identical
// logical top-k, so the deterministic exchange requires no extra collective.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr unsigned kRanks=8, kLocal=44, kExperts=kLocal*kRanks;
constexpr unsigned kSlotMask=1023u;

// Table entry = original physical id | replica id << 10 | rank-local bit << 20.
// The first EXTRA bits are the slots with secondary homes, the other bits
// participate only in the initial count. Invalid/padding ids remain invalid.
template<int N, int EXTRA>
__global__ void step5_balance_routes(const int* __restrict__ input,
                                    int* __restrict__ output,
                                    const unsigned* __restrict__ table,
                                    int size) {
    __shared__ unsigned seen[16];
    __shared__ unsigned move[8];
    unsigned tid=threadIdx.x;
    if(tid<16) seen[tid]=0u;
    int id=tid<size ? input[tid] : -1;
    bool valid=static_cast<unsigned>(id)<kExperts;
    unsigned encoded=valid ? table[id] : 0;
    unsigned rank=valid ? unsigned(id)/kLocal : 0;
    unsigned bit=encoded>>20;
    __syncthreads();
    if(valid) atomicOr(seen + rank*2 + (bit>>5),1u<<(bit&31));
    __syncthreads();
    if(tid<8) {
        const unsigned present=seen[tid*2];
        int count=__popc(present)+__popc(seen[tid*2+1]);
        unsigned transfer=0;
        // Identical XOR schedule across ranks. A pair only moves an expert if
        // the larger count would stay >= the smaller count after the move.
        constexpr int offsets[8]={1,2,4,7,3,5,6,1};
        #pragma unroll
        for(int k=EXTRA-1;k>=0;--k) {
            int own=(present>>k)&1;
            int other=__shfl_xor_sync(0xffu,2*count+own,offsets[k],8);
            int gap=count-(other>>1);
            int give=(gap>1) & own;
            int take=(gap< -1) & (other&1);
            transfer|=unsigned(give)<<k;
            count+=take-give;
        }
        move[tid]=transfer;
    }
    __syncthreads();
    if(tid<size) {
        bool pick=(bit<EXTRA) && ((move[rank]>>(bit&31))&1);
        int physical=(encoded>>(pick ? 10 : 0)) & kSlotMask;
        output[tid]=valid ? physical : id;
    }
}

__global__ void step5_primary_routes(const int* ids,int* out,const unsigned* table,int size) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size) {
        int id=ids[i];
        out[i]=static_cast<unsigned>(id)<kExperts ? int(table[id]&kSlotMask) : id;
    }
}
template<int EXTRA>
void dispatch(const int* ids,int* out,const unsigned* table,int size,cudaStream_t stream) {
    if(size<=128) step5_balance_routes<128,EXTRA><<<1,128,0,stream>>>(ids,out,table,size);
    else if(size<=256) step5_balance_routes<256,EXTRA><<<1,256,0,stream>>>(ids,out,table,size);
    else if(size<=512) step5_balance_routes<512,EXTRA><<<1,512,0,stream>>>(ids,out,table,size);
    else step5_balance_routes<768,EXTRA><<<1,768,0,stream>>>(ids,out,table,size);
}
}
extern "C" int balance(const int* ids, int* out, const unsigned* table, int size,
                       int extra, int dynamic, cudaStream_t stream) {
    if(size==0) return 0;
    if(size<0 || (size%8)!=0 || !ids || !out || !table) return int(cudaErrorInvalidValue);
    if(!dynamic || size>768)
        step5_primary_routes<<<(size+255)/256,256,0,stream>>>(ids,out,table,size);
    else if(extra==8) dispatch<8>(ids,out,table,size,stream);
    else if(extra==4) dispatch<4>(ids,out,table,size,stream);
    else return int(cudaErrorInvalidValue);
    return int(cudaPeekAtLastError());
}

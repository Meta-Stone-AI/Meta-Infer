"""Specialize TP8 BF16 FlashInfer topology 0 on two PCIe islands.

Only for the selected 5120-wide rows on this server. Keep the original
sequential adds in each island, the charge of the final +0 versus -0
rewrite and the exact ownership of every element.
"""

from pathlib import Path
import ctypes, subprocess, tempfile, os, hashlib, time, fcntl
import torch, torch.distributed as dist
from ctypes import c_int, c_void_p

HEADER_HASH = "cf97334a49f79ff22f543a296ce1c712e28dc273d659da614543d2a5d9ef4357"
H = 5120
CAP = 256 * H // 32
SOURCE = r"""
#include <flashinfer/comm/pcie_ipc_all_reduce.cuh>

using namespace flashinfer::comm::pcie_ipc;
struct Links { uint4* peer[8]; };
struct Packet { uint4 x[4]; };
constexpr int CAP = 256 * 5120 / 32;
constexpr int PERIOD = 9 * CAP;
using T = nv_bfloat16;

__device__ __forceinline__ uint4 take(uint4* p, int offset) {
    // Same sentinel protocol as FlashInfer. Tick only on the slow path.
    uint4 v = load_u4_volatile(p,offset);
    int attempts=0;
    while (has_pos_zero_u4_16(v)) {
        if (++attempts==50000000) __trap();
        v=load_u4_volatile(p,offset);
    }
    store_u4_volatile(p,offset,make_uint4(0,0,0,0));
    return v;
}

__device__ __forceinline__ uint4 together(uint4 a, uint4 b) {
    return packed_add_u4<T>(a,b);
}

// Every lane sends all three non-local quarters before any lane waits.
// We need just one CTA position across ranks for forward progress. Each
// quarter at offset i is handled by the same CTA and lane on all GPUs.
// Each scratch word has one writer and one reader. A second use of an
// epoch slot cannot start until its neighbour completed the intervening
// exchange, including clearing all these locations on the previous call.
template<int Width,int Order>
__global__ __launch_bounds__(512,2) void grouped(
    Links const __grid_constant__ links,int* state,int rank,int n,
    uint4 const* __restrict__ x,uint4* __restrict__ y) {
    int page=advance_scratch_epoch(state,state+2+blockIdx.x)*PERIOD;
    int me=rank&3, island=rank&4;
    auto local=links.peer[rank];
    int stride=blockDim.x*gridDim.x;
    int lane=threadIdx.x+blockIdx.x*blockDim.x;
    int shift=(Order==0?0:(Order==1?blockIdx.x:threadIdx.x/32))%3;
    int peers[3];
    #pragma unroll
    for(int j=0;j<3;++j) peers[j]=(me+1+(j+shift)%3)&3;
    for (int start=lane;start<n;start+=Width*stride) {
        uint4 sums[Width];
        #pragma unroll
        for(int w=0;w<Width;++w) {
            int i=start+w*stride;
            if(i<n) {
                uint4 val[3];
                #pragma unroll
                for(int j=0;j<3;++j) val[j]=x[peers[j]*n+i];
                #pragma unroll
                for(int j=0;j<3;++j)
                    store_u4_volatile(links.peer[island+peers[j]],page+me*CAP+i,clear_pos_zero_u4_16(val[j]));
            }
        }
        #pragma unroll
        for(int w=0;w<Width;++w) {
            int i=start+w*stride;
            if(i<n) {
                uint4 v[4];
                uint4 self=clear_pos_zero_u4_16(x[me*n+i]);
                #pragma unroll
                for(int j=0;j<4;++j) v[j]=(j==me?self:take(local,page+j*CAP+i));
                sums[w]=together(together(together(v[0],v[1]),v[2]),v[3]);
                store_u4_volatile(links.peer[rank^4],page+4*CAP+i,clear_pos_zero_u4_16(sums[w]));
            }
        }
        #pragma unroll
        for(int w=0;w<Width;++w) {
            int i=start+w*stride;
            if(i<n) {
                uint4 result=together(sums[w],take(local,page+4*CAP+i));
                y[me*n+i]=result;
                uint4 wire=clear_pos_zero_u4_16(result);
                #pragma unroll
                for(int j=0;j<3;++j)
                    store_u4_volatile(links.peer[island+peers[j]],page+(5+me)*CAP+i,wire);
            }
        }
        #pragma unroll
        for(int w=0;w<Width;++w) {
            int i=start+w*stride;
            if(i<n) {
                #pragma unroll
                for(int j=0;j<4;++j) if(j!=me) y[j*n+i]=take(local,page+(5+j)*CAP+i);
            }
        }
    }
}
// Small requests use the FI FLAT_STAGED tree. Preserve the rank-ordered
// eight-term BF16 sum and the separate outgoing zero convention.
template<int Order,bool BatchLoad>
__global__ __launch_bounds__(512,2) void flat(
    Links const __grid_constant__ links,int* state,int rank,int n,
    uint4 const* __restrict__ x,uint4* __restrict__ y) {
    constexpr int F=CAP/2;
    int page=advance_scratch_epoch(state,state+2+blockIdx.x)*PERIOD;
    auto here=links.peer[rank];
    int shift=Order==0?0:(Order==1?blockIdx.x:threadIdx.x/32)%7;
    int peers[7];
    #pragma unroll
    for(int j=0;j<7;++j) peers[j]=(rank+1+(j+shift)%7)&7;
    int stride=blockDim.x*gridDim.x;
    for(int i=threadIdx.x+blockIdx.x*blockDim.x; i<n; i+=stride) {
        uint4 values[7];
        if constexpr(BatchLoad) {
            #pragma unroll
            for(int j=0;j<7;++j) values[j]=x[peers[j]*n+i];
        }
        #pragma unroll
        for(int j=0;j<7;++j) {
            uint4 value=BatchLoad?values[j]:x[peers[j]*n+i];
            store_u4_volatile(links.peer[peers[j]],page+rank*F+i,clear_pos_zero_u4_16(value));
        }
        uint4 mine=clear_pos_zero_u4_16(x[rank*n+i]);
        uint4 sum{};
        #pragma unroll
        for(int j=0;j<8;++j) {
            uint4 v=(j==rank?mine:take(here,page+j*F+i));
            sum=(j==0?v:together(sum,v));
        }
        y[rank*n+i]=sum;
        uint4 packet=clear_pos_zero_u4_16(sum);
        #pragma unroll
        for(int j=0;j<7;++j)
            store_u4_volatile(links.peer[peers[j]],page+(8+rank)*F+i,packet);
        #pragma unroll
        for(int j=0;j<8;++j) if(j!=rank) y[j*n+i]=take(here,page+(8+j)*F+i);
    }
}
extern "C" int invoke(const Links* p,int* state,int rank,int rows,uint4 const* x,uint4* y,
                      int grid,int block,int mode,cudaStream_t stream) {
    if(rows<1||rows>256 ||grid<1||grid>128||block<32||block>512||rank<0||rank>=8)
        return int(cudaErrorInvalidValue);
    if(mode>=5) {
        if (rows>=64) return int(cudaErrorInvalidValue);
        const int n=rows*80;
        switch(mode) {
            #define S(M,O,L) case M: flat<O,L><<<grid,block,0,stream>>>(*p,state,rank,n,x,y); break
            S(5,0,true); S(6,1,true); S(7,2,true); S(8,0,false);
            #undef S
            default:return int(cudaErrorInvalidValue);
        }
        return int(cudaPeekAtLastError());
    }
    const int n=rows*160;
    switch(mode) {
        #define K(M,W,O) case M: grouped<W,O><<<grid,block,0,stream>>>(*p,state,rank,n,x,y); break
        K(0,1,0); K(1,1,1); K(2,1,2); K(3,2,0); K(4,2,1);
        #undef K
        default:return int(cudaErrorInvalidValue);
    }
    return int(cudaPeekAtLastError());
}
"""


def build(folder):
    import flashinfer

    root = Path(flashinfer.__file__).resolve().parent / "data/include"
    header = root / "flashinfer/comm/pcie_ipc_all_reduce.cuh"
    assert hashlib.sha256(header.read_bytes()).hexdigest() == HEADER_HASH
    sha = hashlib.sha256((HEADER_HASH + SOURCE).encode()).hexdigest()
    folder.mkdir(exist_ok=True, parents=True)
    final = folder / (sha + ".so")
    with (folder / (sha + ".lock")).open("ab") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        if not final.is_file():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                tmp = Path(tmp)
                src = tmp / "grouped.cu"
                src.write_text(SOURCE)
                out = tmp / "grouped.so"
                subprocess.run(
                    [
                        "/usr/local/cuda/bin/nvcc",
                        "-I" + str(root),
                        "-std=c++17",
                        "-O3",
                        "-arch=sm_120",
                        "--shared",
                        "--cudart=shared",
                        "-Xcompiler=-fPIC",
                        str(src),
                        "-o",
                        str(out),
                    ],
                    check=True,
                    timeout=120,
                )
                out.rename(final)
    return final


class Workspace:
    def __init__(self, group, root=None):
        from flashinfer.comm.cuda_ipc import create_shared_buffer

        assert not torch.cuda.is_current_stream_capturing()
        device = torch.cuda.current_device()
        assert torch.cuda.get_device_capability(device) == (12, 0)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        assert self.sms >= 128
        if root is None:
            root = (
                Path(os.environ.get("SGLANG_CACHE_DIR", Path.home() / ".cache" / "sglang"))
                / "deepseek_group_all_reduce"
            )
        path = build(root)
        self.device = torch.device("cuda", device)
        self._lib = ctypes.CDLL(str(path))
        self.k = self._lib.invoke
        self.k.argtypes = [
            c_void_p,
            c_void_p,
            c_int,
            c_int,
            c_void_p,
            c_void_p,
            c_int,
            c_int,
            c_int,
            c_void_p,
        ]
        self.k.restype = c_int
        assert dist.get_world_size(group) == 8
        self.rank = dist.get_rank(group)
        self.group = group
        self.size = 2 * 9 * CAP * 16
        self.ptrs = create_shared_buffer(self.size, group)
        assert len(self.ptrs) == len(set(self.ptrs)) == 8 and all(p and not (p % 256) for p in self.ptrs)
        self.host = (c_void_p * 8)(*self.ptrs)
        self.addr = ctypes.addressof(self.host)

        class Slab:
            pass

        slab = Slab()
        slab.__cuda_array_interface__ = dict(
            shape=(self.size,), data=(self.ptrs[self.rank], False), typestr="|u1", version=2, strides=None
        )
        a = torch.as_tensor(slab, device=self.device)
        assert a.data_ptr() == self.ptrs[self.rank] and a.numel() == self.size
        a.zero_()
        self.state = torch.zeros(130, dtype=torch.int32, device=self.device)
        self.stream = torch.cuda.current_stream().cuda_stream
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def reduce(self, x, y, mode, grid, threads):
        assert x.ndim == 2 and y.shape == x.shape and x.shape[1] == H and 1 <= x.shape[0] <= 256
        assert x.device == self.device == y.device and x.dtype == y.dtype == torch.bfloat16
        assert x.is_contiguous() and y.is_contiguous()
        assert not ((x.data_ptr() | y.data_ptr()) & 15) and x.data_ptr() != y.data_ptr()
        stream = torch.cuda.current_stream().cuda_stream
        assert torch.cuda.is_current_stream_capturing() or stream == self.stream
        code = self.k(
            self.addr,
            self.state.data_ptr(),
            self.rank,
            x.shape[0],
            x.data_ptr(),
            y.data_ptr(),
            grid,
            threads,
            mode,
            stream,
        )
        if code:
            raise RuntimeError(f"grouped IPC launch error {code}")
        return y

    def close(self):
        from flashinfer.comm.cuda_ipc import free_shared_buffer

        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        free_shared_buffer(self.ptrs, self.group)
        self.ptrs = None

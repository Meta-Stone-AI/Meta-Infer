// Two-stage INT8 all-reduce with tail-safe warp shuffles.
//
// Fix: the original loops had per-thread trip counts (`o < size; o += stride`), so in the last
// iteration part of a warp exits the loop while the rest execute `shfl_max8()` - a
// `__shfl_xor_sync(0xffffffff, ...)` whose mask still names the exited lanes. On sm_90/sm_120
// that is undefined behaviour and in practice the shuffle never completes: the kernel spins
// forever (observed: n % 8192 != 0 hangs, n % 8192 == 0 fine; 8192 = kThreads*kVEC per iteration).
//
// Every loop is now `for (t = 0; t < tiles; ++t)` with `tiles` derived only from the element
// count, so all lanes of a warp always reach the shuffles together; out-of-range vector lanes
// zero-fill loads and fall back to element-wise stores. Host side gained the checks the
// original lacked (size <= maxn, size % ngpus == 0, size % kVEC == 0) - an oversized payload
// used to run past the symmetric buffer (Xid 31 MMU faults).
// Barrier semantics unchanged (copied verbatim from sglang sgl_kernel custom_all_reduce.cuh).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace metainfer {

// kMaxBlocks must stay SMALL: the per-block cross-rank spin barrier requires all
// blocks to be simultaneously resident, and other streams' kernels share the SMs.
// Measured on SM120 (156 SMs, RTX PRO 6000, TP4 prefill load): 36 blocks stable;
// 72 and 148 both deadlock mid-run (PP-stage GPUs spin at 100% until watchdog).
// Larger grids also buy nothing: at 100MB payloads the kernel already saturates
// the PCIe-only fabric (~150MB peer reads per call at ~57GB/s).
constexpr int kMaxBlocks = 36;
constexpr int kThreads = 512;
constexpr int kVEC = 16;             // elements per thread per iteration (int8: 16B)
constexpr int kSG_DEF = 16;          // default scale-group size (elements per scale)
// 16KB signal region: 3456B used at kMaxBlocks=36, headroom for tuning. The host
// wrapper must zero this whole region at init (signal_bytes()); a partial zero
// leaves garbage peer_counters and shows up as rel_err ~= (world-1)/world.
constexpr int kSigBytes = 16384;
constexpr long long kQOff = 16384;

struct Signal {
  alignas(128) uint32_t self_counter[kMaxBlocks][8];
  alignas(128) uint32_t peer_counter[2][kMaxBlocks][8];
};
static_assert(sizeof(Signal) <= kSigBytes, "signal region too small");

__device__ __forceinline__ void st_flag_volatile(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(v), "l"(p));
}
__device__ __forceinline__ uint32_t ld_flag_volatile(uint32_t* p) {
  uint32_t v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ void st_flag_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(v), "l"(p));
}
__device__ __forceinline__ uint32_t ld_flag_acquire(uint32_t* p) {
  uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}

template <int ngpus, bool is_start, bool need_fence = false>
__device__ __forceinline__ void multi_gpu_barrier(Signal* const* signals, Signal* self_sg, int rank) {
  if (!is_start) __syncthreads();
  if (threadIdx.x < ngpus) {
    uint32_t val = (self_sg->self_counter[blockIdx.x][threadIdx.x] += 1);
    uint32_t* peer_ptr = &signals[threadIdx.x]->peer_counter[val % 2][blockIdx.x][rank];
    uint32_t* self_ptr = &self_sg->peer_counter[val % 2][blockIdx.x][threadIdx.x];
    if (need_fence) {
      st_flag_release(peer_ptr, val);
      while (ld_flag_acquire(self_ptr) != val) {}
    } else {
      st_flag_volatile(peer_ptr, val);
      while (ld_flag_volatile(self_ptr) != val) {}
    }
  }
  if (is_start || need_fence) __syncthreads();
}

// ---- scale-group helpers: 8 consecutive lanes own one scale group ----
__device__ __forceinline__ float shfl_max8(float m) {
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  return m;
}

// ---- vector helpers (all 16B accesses) ----
__device__ __forceinline__ int i8_from_byte(uint32_t u, int b) {
  int v = (int)((u >> (8 * b)) & 0xFFu);
  return (v ^ 128) - 128;
}
__device__ __forceinline__ void load_i8x16(const int8_t* __restrict__ p, float* out) {
  uint4 a = *reinterpret_cast<const uint4*>(p);   // 16B = 16 int8
  uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
  for (int k = 0; k < 4; k++)
#pragma unroll
    for (int j = 0; j < 4; j++) out[k * 4 + j] = (float)i8_from_byte(w[k], j);
}
__device__ __forceinline__ void store_i8x16(int8_t* __restrict__ p, const float* v, float inv) {
  uint4 a;
  uint32_t* wa = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    uint32_t u = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float x = fminf(fmaxf(rintf(v[k * 4 + j] * inv), -127.f), 127.f);
      u |= ((uint32_t)((int)x & 0xFF)) << (8 * j);
    }
    wa[k] = u;
  }
  *reinterpret_cast<uint4*>(p) = a;
}
__device__ __forceinline__ float quant_i8(float x, float inv) {
  return fminf(fmaxf(rintf(x * inv), -127.f), 127.f);
}
__device__ __forceinline__ void load_bf16x32(const __nv_bfloat16* __restrict__ p, float* out) {
  const uint4* q = reinterpret_cast<const uint4*>(p);  // 2 x 16B = 32B = 16 bf16
#pragma unroll
  for (int k = 0; k < 2; k++) {
    uint4 a = q[k];
    uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      out[k * 8 + i * 2 + 0] = __bfloat162float(__ushort_as_bfloat16((unsigned short)(w[i] & 0xFFFFu)));
      out[k * 8 + i * 2 + 1] = __bfloat162float(__ushort_as_bfloat16((unsigned short)(w[i] >> 16)));
    }
  }
}
__device__ __forceinline__ void store_bf16x32(__nv_bfloat16* __restrict__ p, const float* v) {
  uint4* q = reinterpret_cast<uint4*>(p);
#pragma unroll
  for (int k = 0; k < 2; k++) {
    uint4 a;
    uint32_t* w = reinterpret_cast<uint32_t*>(&a);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      unsigned short lo = __bfloat16_as_ushort(__float2bfloat16(v[k * 8 + i * 2 + 0]));
      unsigned short hi = __bfloat16_as_ushort(__float2bfloat16(v[k * 8 + i * 2 + 1]));
      w[i] = ((uint32_t)hi << 16) | (uint32_t)lo;
    }
    q[k] = a;
  }
}

// ---- fused quantize+AR kernel: one thread owns kVEC elements per iteration ----
template <int ngpus, bool BATCH, bool PLAIN, int SG = kSG_DEF, bool NOSCALE = false>
__global__ void __launch_bounds__(kThreads, 1) fused_all_reduce_int8_kernel(
    const int64_t* __restrict__ bases, const __nv_bfloat16* __restrict__ inp,
    __nv_bfloat16* __restrict__ out, int rank, int size, int maxn, int mode) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int nthr = gridDim.x * blockDim.x;
  const long long stride = (long long)nthr * kVEC;
  const int part = size / ngpus;
  const long long start = (long long)rank * part;
  const long long end = start + part;                   // this rank's reduce-scatter chunk
  const int nsc_in = maxn / SG;                         // input scales count (per-SG)
  const long long sq_off = kQOff + (long long)maxn;
  const long long tq_off = sq_off + (long long)nsc_in * 2 + 4096;
  const long long stq_off = tq_off + (long long)(maxn / ngpus) + 4096;

  const char* b[8];
  const int8_t* q_p[8];
  const __nv_bfloat16* sq_p[8];
  const int8_t* tq_p[8];
  const __nv_bfloat16* stq_p[8];
  Signal* sg[8];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    b[i] = (const char*)bases[i];
    q_p[i] = (const int8_t*)(b[i] + kQOff);
    sq_p[i] = (const __nv_bfloat16*)(b[i] + sq_off);
    tq_p[i] = (const int8_t*)(b[i] + tq_off);
    stq_p[i] = (const __nv_bfloat16*)(b[i] + stq_off);
    sg[i] = (Signal*)(const_cast<char*>(b[i]));
  }
  const int8_t* q_local = q_p[rank];
  __nv_bfloat16* sq_local = const_cast<__nv_bfloat16*>(sq_p[rank]);
  int8_t* tq_local = const_cast<int8_t*>(tq_p[rank]);
  __nv_bfloat16* stq_local = const_cast<__nv_bfloat16*>(stq_p[rank]);

  // phase 0: local quantization (bf16 -> int8 + per-SG scales)
  // `tiles` depends only on `size` => every lane of a warp runs the same number of iterations,
  // so shfl_max8() is always reached by a full mask. Out-of-range lanes contribute zeros.
  if (mode >= 1) {
    const long long tiles = ((long long)size + stride - 1) / stride;
    for (long long t = 0; t < tiles; ++t) {
      const long long o = (long long)tid * kVEC + t * stride;
      const bool full = (o + kVEC) <= (long long)size;
      const bool leader = (SG == kVEC) || ((tid % (SG / kVEC)) == 0);
      float v[kVEC];
      if (full) {
        load_bf16x32(inp + o, v);
      } else {
#pragma unroll
        for (int j = 0; j < kVEC; j++)
          v[j] = (o + j) < (long long)size ? __bfloat162float(inp[o + j]) : 0.f;
      }
      float m = 0.f;
#pragma unroll
      for (int j = 0; j < kVEC; j++) m = fmaxf(m, fabsf(v[j]));
      if (SG > kVEC) m = shfl_max8(m);          // 8 lanes = one SG-element group
      const float sc = fmaxf(m / 127.0f, 1e-12f);
      if (full) {
        if (leader) sq_local[o / SG] = __float2bfloat16(sc);
        store_i8x16(const_cast<int8_t*>(q_local) + o, v, 1.0f / sc);
      } else {
        if (leader) sq_local[o / SG] = __float2bfloat16(sc);
#pragma unroll
        for (int j = 0; j < kVEC; j++) {
          if ((o + j) < (long long)size)
            const_cast<int8_t*>(q_local)[o + j] = (int8_t)((int)quant_i8(v[j], 1.0f / sc) & 0xFF);
        }
      }
    }
  }

  multi_gpu_barrier<ngpus, true, true>(sg, const_cast<Signal*>(sg[rank]), rank);

  // phase 1: reduce-scatter with dequant + requant of the reduced chunk (int8)
  if (mode >= 2) {
    const long long tiles = ((long long)part + stride - 1) / stride;
    for (long long t = 0; t < tiles; ++t) {
      const long long o = start + (long long)tid * kVEC + t * stride;
      const bool full = (o + kVEC) <= end;
      const bool leader = ((tid % (SG / kVEC)) == 0);
      float acc[kVEC];
#pragma unroll
      for (int j = 0; j < kVEC; j++) acc[j] = 0.f;
      if (full) {
        const long long g = (o / SG);
        if (BATCH) {
          uint4 raw[ngpus];
          float scs[ngpus];
#pragma unroll
          for (int i = 0; i < ngpus; i++) {
            raw[i] = *reinterpret_cast<const uint4*>(q_p[i] + o);
            scs[i] = NOSCALE ? 1.0f
                             : (PLAIN ? __bfloat162float(sq_p[i][g]) : __bfloat162float(__ldg(sq_p[i] + g)));
          }
#pragma unroll
          for (int i = 0; i < ngpus; i++) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(&raw[i]);
#pragma unroll
            for (int k = 0; k < 4; k++)
#pragma unroll
              for (int j = 0; j < 4; j++) acc[k * 4 + j] += (float)i8_from_byte(w[k], j) * scs[i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < ngpus; i++) {
            const float sc = NOSCALE ? 1.0f
                                     : (PLAIN ? __bfloat162float(sq_p[i][g]) : __bfloat162float(__ldg(sq_p[i] + g)));
            float v[kVEC];
            load_i8x16(q_p[i] + o, v);
#pragma unroll
            for (int j = 0; j < kVEC; j++) acc[j] += v[j] * sc;
          }
        }
      } else {
        // tail vector: element-wise, per-element scale group (SG boundaries may fall inside)
#pragma unroll
        for (int i = 0; i < ngpus; i++) {
#pragma unroll
          for (int j = 0; j < kVEC; j++) {
            const long long oo = o + j;
            if (oo < end) {
              const float sc = NOSCALE ? 1.0f : __bfloat162float(__ldg(sq_p[i] + oo / SG));
              acc[j] += (float)q_p[i][oo] * sc;
            }
          }
        }
      }
      float m = 0.f;
#pragma unroll
      for (int j = 0; j < kVEC; j++) m = fmaxf(m, fabsf(acc[j]));
      if (SG > kVEC) m = shfl_max8(m);
      const float sq = fmaxf(m / 127.0f, 1e-12f);
      const long long lo = o - start;
      if (full) {
        if (SG == kVEC || leader) stq_local[lo / SG] = __float2bfloat16(sq);
        store_i8x16(tq_local + lo, acc, 1.0f / sq);
      } else {
        if (leader) stq_local[lo / SG] = __float2bfloat16(sq);
#pragma unroll
        for (int j = 0; j < kVEC; j++) {
          if ((o + j) < end) tq_local[lo + j] = (int8_t)((int)quant_i8(acc[j], 1.0f / sq) & 0xFF);
        }
      }
    }
  }

  multi_gpu_barrier<ngpus, false, true>(sg, const_cast<Signal*>(sg[rank]), rank);

  // phase 2: all-gather of the int8 reduced chunks (dequant -> bf16 out)
  if (mode >= 3) {
    const long long tiles = ((long long)part + stride - 1) / stride;
    for (long long t = 0; t < tiles; ++t) {
      const long long j = (long long)tid * kVEC + t * stride;
      const bool full = (j + kVEC) <= (long long)part;
#pragma unroll
      for (int i = 0; i < ngpus; i++) {
        float v[kVEC];
        if (full) {
          const long long g = (j / SG);
          const float sc = NOSCALE ? 1.0f : __bfloat162float(__ldg(stq_p[i] + g));
          load_i8x16(tq_p[i] + j, v);
#pragma unroll
          for (int k = 0; k < kVEC; k++) v[k] *= sc;
          store_bf16x32(out + (long long)i * part + j, v);
        } else {
#pragma unroll
          for (int k = 0; k < kVEC; k++) {
            const long long jj = j + k;
            if (jj < (long long)part) {
              const float sc = NOSCALE ? 1.0f : __bfloat162float(__ldg(stq_p[i] + jj / SG));
              out[(long long)i * part + jj] = __float2bfloat16((float)tq_p[i][jj] * sc);
            }
          }
        }
      }
    }
  }
}

template <bool BATCH, bool PLAIN, int SG = kSG_DEF, bool NOSCALE = false>
void all_reduce_int8_impl(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
                  int64_t maxn, int64_t mode) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "cuda tensors required");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "contiguous required");
  TORCH_CHECK(bases.is_cuda() && bases.scalar_type() == torch::kInt64, "bases must be int64 cuda");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int ngpus = (int)bases.numel();
  const int64_t* bases_ptr = bases.data_ptr<int64_t>();
  TORCH_CHECK(ngpus == 2 || ngpus == 4 || ngpus == 8, "only world size 2/4/8 supported");
  TORCH_CHECK(rank >= 0 && rank < ngpus, "rank out of range");
  TORCH_CHECK(inp.numel() == out.numel(), "inp/out element count mismatch");
  // Guards the original kernel lacked: an oversized payload walks past the symmetric buffer
  // (Xid 31 MMU faults), and a size that is not a multiple of the world size leaves elements
  // un-reduced (part = size/ngpus truncates).
  TORCH_CHECK(size > 0, "size must be positive");
  TORCH_CHECK(size <= maxn, "size (", size, ") exceeds buffer capacity maxn (", maxn, ")");
  TORCH_CHECK(size % ngpus == 0, "size must be a multiple of the world size");
  TORCH_CHECK(size % kVEC == 0, "size must be a multiple of kVEC=", kVEC);
  TORCH_CHECK(mode >= 1 && mode <= 3, "mode must be 1..3");
#define LAUNCH_INT8_ALL_REDUCE(N) \
    fused_all_reduce_int8_kernel<N, BATCH, PLAIN, SG, NOSCALE><<<kMaxBlocks, kThreads, 0, stream>>>( \
        bases_ptr, reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr<at::BFloat16>()), \
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)rank, (int)size, (int)maxn, (int)mode)
  switch (ngpus) {
    case 2: LAUNCH_INT8_ALL_REDUCE(2); break;
    case 4: LAUNCH_INT8_ALL_REDUCE(4); break;
    default: LAUNCH_INT8_ALL_REDUCE(8); break;
  }
}

void all_reduce_int8(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
             int64_t maxn, int64_t mode) {
  all_reduce_int8_impl<false, false>(bases, inp, out, rank, size, maxn, mode);
}
void all_reduce_int8_batched(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
               int64_t maxn, int64_t mode) {
  all_reduce_int8_impl<true, false>(bases, inp, out, rank, size, maxn, mode);
}
void all_reduce_int8_batched_plain(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
                int64_t maxn, int64_t mode) {
  all_reduce_int8_impl<true, true>(bases, inp, out, rank, size, maxn, mode);
}
// Scale-group variants with batched loads.
void all_reduce_int8_g64(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
                 int64_t maxn, int64_t mode) {
  all_reduce_int8_impl<true, false, 64>(bases, inp, out, rank, size, maxn, mode);
}
void all_reduce_int8_g128(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
                  int64_t maxn, int64_t mode) {
  all_reduce_int8_impl<true, false, 128>(bases, inp, out, rank, size, maxn, mode);
}
void all_reduce_int8_g32(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
                 int64_t maxn, int64_t mode) {
  all_reduce_int8_impl<true, false, 32>(bases, inp, out, rank, size, maxn, mode);
}
// timing-only control: identical traffic, scale loads removed (numerically wrong)
void all_reduce_int8_no_scale_benchmark(torch::Tensor bases, torch::Tensor inp, torch::Tensor out, int64_t rank, int64_t size,
                int64_t maxn, int64_t mode) {
  all_reduce_int8_impl<true, false, 16, true>(bases, inp, out, rank, size, maxn, mode);
}

int64_t buffer_bytes(int64_t maxn) {
  // worst-case layout (world 2 => reduced chunk = maxn/2); world 4/8 kernels use
  // per-world offsets computed in-kernel and fit inside this allocation
  const int64_t nsc_in = maxn / kVEC;      // input scales
  const int64_t tq = maxn / 2;             // reduced chunk (int8), worst case
  const int64_t nsc_t = tq / kVEC;         // reduced-chunk scales
  return kQOff + maxn + nsc_in * 2 + 4096 + tq + 4096 + nsc_t * 2 + 4096;
}

int64_t signal_bytes() { return kSigBytes; }

}  // namespace metainfer

// Output tensors are supplied by the caller.
TORCH_LIBRARY_FRAGMENT(metainfer, m) {
  m.def("all_reduce_int8(Tensor bases, Tensor inp, Tensor(a!) out, int rank, int size, int maxn, int mode) -> ()");
  m.def("all_reduce_int8_batched(Tensor bases, Tensor inp, Tensor(a!) out, int rank, int size, int maxn, int mode) -> ()");
  m.def("all_reduce_int8_batched_plain(Tensor bases, Tensor inp, Tensor(a!) out, int rank, int size, int maxn, int mode) -> ()");
  m.def("all_reduce_int8_g32(Tensor bases, Tensor inp, Tensor(a!) out, int rank, int size, int maxn, int mode) -> ()");
  m.def("all_reduce_int8_g64(Tensor bases, Tensor inp, Tensor(a!) out, int rank, int size, int maxn, int mode) -> ()");
  m.def("all_reduce_int8_g128(Tensor bases, Tensor inp, Tensor(a!) out, int rank, int size, int maxn, int mode) -> ()");
  m.def("int8_all_reduce_buffer_bytes(int maxn) -> int");
}

TORCH_LIBRARY_IMPL(metainfer, CUDA, m) {
  m.impl("all_reduce_int8", &metainfer::all_reduce_int8);
  m.impl("all_reduce_int8_batched", &metainfer::all_reduce_int8_batched);
  m.impl("all_reduce_int8_batched_plain", &metainfer::all_reduce_int8_batched_plain);
  m.impl("all_reduce_int8_g32", &metainfer::all_reduce_int8_g32);
  m.impl("all_reduce_int8_g64", &metainfer::all_reduce_int8_g64);
  m.impl("all_reduce_int8_g128", &metainfer::all_reduce_int8_g128);
}

TORCH_LIBRARY_IMPL(metainfer, CatchAll, m) {
  m.impl("int8_all_reduce_buffer_bytes", &metainfer::buffer_bytes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("all_reduce_int8", &metainfer::all_reduce_int8, "INT8 quantized two-stage all-reduce");
  m.def("all_reduce_int8_batched", &metainfer::all_reduce_int8_batched, "Batched loads");
  m.def("all_reduce_int8_batched_plain", &metainfer::all_reduce_int8_batched_plain, "Batched loads and plain scales");
  m.def("all_reduce_int8_g32", &metainfer::all_reduce_int8_g32, "Scale group 32");
  m.def("all_reduce_int8_g64", &metainfer::all_reduce_int8_g64, "Scale group 64");
  m.def("all_reduce_int8_g128", &metainfer::all_reduce_int8_g128, "Scale group 128");
  m.def("buffer_bytes", &metainfer::buffer_bytes, "Buffer size in bytes");
  m.def("signal_bytes", &metainfer::signal_bytes, "Signal region to zero at initialization");

  m.def("all_reduce_int8_no_scale_benchmark", &metainfer::all_reduce_int8_no_scale_benchmark,
        "Timing control only. Skipping scales yields numerically incorrect results.");
}

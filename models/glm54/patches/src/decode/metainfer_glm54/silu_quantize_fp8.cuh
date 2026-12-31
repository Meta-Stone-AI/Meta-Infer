#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

namespace sglang {
// One warp per 256-wide down-projection input. Preserve the intermediate
// BF16 rounding performed by act_and_mul_kernel before CTA FP8 quantization.
template <typename T>
__global__ void silu_quantize_fp8_kernel(const T* x, fp8_e4m3_t* q, float* s) {
  using namespace device;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  AlignedVector<T,8> gate, up;
  AlignedVector<fp8_e4m3_t,8> out;
  gate.load(x + row*512, lane);
  up.load(x + row*512 + 256, lane);
  float val[8];
  float maxval = 0.0f;
#pragma unroll
  for (int j=0; j<8; ++j) {
    const float gate_v = device::cast<fp32_t>(gate[j]);
    const float up_v = device::cast<fp32_t>(up[j]);
    T rounded = device::cast<T>(device::activation::silu<true>(gate_v) * up_v);
    val[j] = device::cast<fp32_t>(rounded);
    maxval = math::max(maxval, math::abs(val[j]));
  }
  maxval = warp::reduce_max(maxval);
  const float scale = __shfl_sync(0xffffffff, maxval, 0) / math::FP8_E4M3_MAX;
  if (lane==0) s[row] = scale;
  // Matches the small-M CTA kernel, including its zero-scale clamp.
  const float inv = 1.0f / scale;
#pragma unroll
  for (int j=0; j<8; ++j) {
    float v = val[j] * inv;
    out[j] = static_cast<fp8_e4m3_t>(math::max(math::min(v, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
  }
  out.store(q + row*256, lane);
}

template <typename T>
void silu_quantize_fp8(tvm::ffi::TensorView input, tvm::ffi::TensorView q, tvm::ffi::TensorView s) {
  using namespace host;
  auto M = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  TensorMatcher({M, 512}).with_dtype<T>().with_device(device).verify(input);
  TensorMatcher({M, 256}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
  TensorMatcher({M, 1}).with_dtype<float>().with_device(device).verify(s);
  host::LaunchKernel(static_cast<uint32_t>(M.unwrap()), 32u, device.unwrap())(
      silu_quantize_fp8_kernel<T>, static_cast<const T*>(input.data_ptr()),
      static_cast<fp8_e4m3_t*>(q.data_ptr()), static_cast<float*>(s.data_ptr()));
}
} // namespace sglang

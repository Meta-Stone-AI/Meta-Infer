#if defined(MI_GLM53_KV)
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cuda_runtime.h>

namespace flashinfer::sparse_mla_sm120 {

constexpr int GLM_FP4_PACKED_BYTES = 256;
constexpr int GLM_FP4_BLOCK_SCALE_OFFSET = 256;
constexpr int GLM_FP4_MLA_SCALE_OFFSET = 320;
constexpr int GLM_FP4_ROPE_OFFSET = 336;
constexpr int GLM_FP4_ROW_BYTES = 464;

__device__ __forceinline__ uint32_t glm_fp4_quad_to_fp8(uint32_t packed, uint32_t scale) {
  uint32_t result;
  asm("{ .reg .b16 code, lo, hi; .reg .b8 pair, unused; .reg .b32 v; "
      "cvt.u16.u32 code,%1; mov.b16 {pair,unused},code; "
      "cvt.rn.f16x2.e2m1x2 v,pair; mul.rn.f16x2 v,v,%2; "
      "cvt.rn.satfinite.e4m3x2.f16x2 lo,v; "
      "shr.u16 code,code,8; mov.b16 {pair,unused},code; "
      "cvt.rn.f16x2.e2m1x2 v,pair; mul.rn.f16x2 v,v,%2; "
      "cvt.rn.satfinite.e4m3x2.f16x2 hi,v; mov.b32 %0,{lo,hi}; }"
      : "=r"(result) : "r"(packed), "r"(scale));
  return result;
}

// All packed data are first read from shared memory, then expanded in place.
// No expanded rows are written to global memory.
template <int Rows, int Threads, int RowStride, int Lanes = 8>
__device__ __forceinline__ void expand_glm_fp4_rows(uint8_t* tile, int thread_idx) {
  static_assert(Threads % 32 == 0 && 32 % Lanes == 0 && Lanes >= 4);
  static_assert(Rows % (32 / Lanes) == 0 && RowStride >= 528);
  constexpr int GROUPS = 32 / Lanes;
  const int lane_in_row = thread_idx % Lanes;
  for (int row = thread_idx / Lanes; row < Rows; row += Threads / Lanes) {
    uint8_t* storage = tile + row * RowStride;
    uint2 packed[GROUPS];
    uint16_t scales[GROUPS];
    uint32_t mla_scale = 0;
    if (lane_in_row < 4) {
      mla_scale = reinterpret_cast<const uint32_t*>(storage + GLM_FP4_MLA_SCALE_OFFSET)[lane_in_row];
    }
#pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
      const int index = group * Lanes + lane_in_row;
      packed[group] = reinterpret_cast<const uint2*>(storage)[index];
      scales[group] =
          reinterpret_cast<const uint16_t*>(storage + GLM_FP4_BLOCK_SCALE_OFFSET)[index];
    }
    __syncwarp();

    if (lane_in_row < 4) {
      reinterpret_cast<uint32_t*>(storage + 512)[lane_in_row] = mla_scale;
    }
#pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
      const int index = group * Lanes + lane_in_row;
      const uint32_t scale = uint32_t(scales[group]) * 0x00010001u;
      reinterpret_cast<uint4*>(storage)[index] = make_uint4(
          glm_fp4_quad_to_fp8(packed[group].x, scale),
          glm_fp4_quad_to_fp8(packed[group].x >> 16, scale),
          glm_fp4_quad_to_fp8(packed[group].y, scale),
          glm_fp4_quad_to_fp8(packed[group].y >> 16, scale));
    }
  }
}

}  // namespace flashinfer::sparse_mla_sm120

#else
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

namespace flashinfer::sparse_mla_sm120 {

constexpr int GLM_FP4_PACKED_BYTES = 256;
constexpr int GLM_FP4_BLOCK_SCALE_OFFSET = 256;
constexpr int GLM_FP4_MLA_SCALE_OFFSET = 288;
constexpr int GLM_FP4_ROPE_OFFSET = 304;
constexpr int GLM_FP4_ROW_BYTES = 432;

__device__ __forceinline__ uint32_t glm_fp4_quad_to_fp8(uint32_t packed, uint32_t scale) {
  uint32_t result;
  asm("{ .reg .b16 code, lo, hi; .reg .b8 pair, unused; .reg .b32 v; "
      "cvt.u16.u32 code,%1; mov.b16 {pair,unused},code; "
      "cvt.rn.f16x2.e2m1x2 v,pair; mul.rn.f16x2 v,v,%2; "
      "cvt.rn.satfinite.e4m3x2.f16x2 lo,v; "
      "shr.u16 code,code,8; mov.b16 {pair,unused},code; "
      "cvt.rn.f16x2.e2m1x2 v,pair; mul.rn.f16x2 v,v,%2; "
      "cvt.rn.satfinite.e4m3x2.f16x2 hi,v; mov.b32 %0,{lo,hi}; }"
      : "=r"(result) : "r"(packed), "r"(scale));
  return result;
}

// All packed data are first read from shared memory, then expanded in place.
// No expanded rows are written to global memory.
template <int Rows, int Threads, int RowStride, int Lanes = 8>
__device__ __forceinline__ void expand_glm_fp4_rows(uint8_t* tile, int thread_idx) {
  static_assert(Threads % 32 == 0 && 32 % Lanes == 0 && Lanes >= 4);
  static_assert(Rows % (32 / Lanes) == 0 && RowStride >= 528);
  constexpr int GROUPS = 32 / Lanes;
  const int lane_in_row = thread_idx % Lanes;
  for (int row = thread_idx / Lanes; row < Rows; row += Threads / Lanes) {
    uint8_t* storage = tile + row * RowStride;
    uint2 packed[GROUPS];
    uint16_t scales[GROUPS];
    uint32_t mla_scale = 0;
    if (lane_in_row < 4) {
      // Compensate for the power-of-two normalization below in both QK and PV.
      mla_scale = __float_as_uint(8.f * *reinterpret_cast<const float*>(storage + GLM_FP4_MLA_SCALE_OFFSET));
    }
#pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
      const int index = group * Lanes + lane_in_row;
      packed[group] = reinterpret_cast<const uint2*>(storage)[index];
      const __half scale = __nv_cvt_fp8_to_halfraw(storage[GLM_FP4_BLOCK_SCALE_OFFSET + index], __NV_E4M3);
      // E2M1 max is 6. Division by 8 keeps expanded E4M3 partials within range.
      scales[group] = __half_as_ushort(__hmul(scale, __float2half_rn(0.125f)));
    }
    __syncwarp();

    if (lane_in_row < 4) {
      reinterpret_cast<uint32_t*>(storage + 512)[lane_in_row] = mla_scale;
    }
#pragma unroll
    for (int group = 0; group < GROUPS; ++group) {
      const int index = group * Lanes + lane_in_row;
      const uint32_t scale = uint32_t(scales[group]) * 0x00010001u;
      reinterpret_cast<uint4*>(storage)[index] = make_uint4(
          glm_fp4_quad_to_fp8(packed[group].x, scale),
          glm_fp4_quad_to_fp8(packed[group].x >> 16, scale),
          glm_fp4_quad_to_fp8(packed[group].y, scale),
          glm_fp4_quad_to_fp8(packed[group].y >> 16, scale));
    }
  }
}

}  // namespace flashinfer::sparse_mla_sm120

#endif

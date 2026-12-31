"""CUDA helper for per-group E2M1 loads into TileLang's FP8 shared tiles."""

SM120_READER_SOURCE = r"""
// Quad conversion adapted from MetaInfer glm_fp4_staging.cuh (BSD-3-Clause).
#include <stdint.h>
__device__ __forceinline__ uint16_t flash_fp4_pair_to_fp8(uint32_t code, float scale) {
    uint32_t pair;
    asm("{ .reg .b8 code; cvt.u8.u32 code, %1; "
        "cvt.rn.f16x2.e2m1x2 %0, code; }"
        : "=r"(pair) : "r"(code));
    float lo;
    float hi;
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; "
        "cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }"
        : "=f"(lo), "=f"(hi) : "r"(pair));

    // Match the scalar implementation: FP32 multiply followed by one FP8 rounding.
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(out) : "f"(lo * scale), "f"(hi * scale));
    return out;
}

__device__ __forceinline__ uint32_t flash_fp4_four_to_fp8(uint32_t codes, float scale) {
    return uint32_t(flash_fp4_pair_to_fp8(codes, scale)) |
           (uint32_t(flash_fp4_pair_to_fp8(codes >> 8, scale)) << 16);
}

__device__ __forceinline__ uint32_t flash_fp4_four_to_fp8_packed(uint32_t packed, uint32_t scale) {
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


// Copy aligned 16-byte segments of 320-byte rows to shared memory.
__device__ __forceinline__ void flash_stage_rows(const unsigned char* cache,
    unsigned char* stage, const int* indices, int rows, int pages) {
    for (int k = threadIdx.x; k < rows * 20; k += blockDim.x) {
        int row = k / 20, offset = (k % 20) * 16;
        int page = indices[row];
        bool valid = unsigned(page) < unsigned(pages);
        const unsigned char* src = cache + (valid ? int64_t(page)*320 : 0) + offset;
        unsigned dst = __cvta_generic_to_shared(stage + k*16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
            "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

template <typename Output>
__device__ __forceinline__ void flash_fp4_load_group(
    const unsigned char* cache, Output* output, int page, int pages, int group) {
    // A 16-channel group is aligned to one swizzle segment of the FP8 tile.
    uint4 expanded = make_uint4(0, 0, 0, 0);
    if (page >= 0 && page < pages) {
        const unsigned char* row = cache + int64_t(page) * 320;
        uint2 codes = *reinterpret_cast<const uint2*>(row + group * 8);
        uint16_t bits = *reinterpret_cast<const uint16_t*>(row + 256 + group * 2);
        const float scale = __uint_as_float(uint32_t(bits) << 16);
        // Within this range BF16 scale times E2M1 is exact in FP16.
        // Out-of-range and exceptional values keep the original FP32 path.
        if (bits >= 0x3880 && bits <= 0x4600) {
            // Exact exponent rebias for a positive, normal BF16 scale in this branch.
            const uint32_t half_bits = (uint32_t(bits) << 3) - (112u << 10);
            const uint32_t packed_scale = half_bits * 0x00010001u;
            expanded = make_uint4(
                flash_fp4_four_to_fp8_packed(codes.x, packed_scale),
                flash_fp4_four_to_fp8_packed(codes.x >> 16, packed_scale),
                flash_fp4_four_to_fp8_packed(codes.y, packed_scale),
                flash_fp4_four_to_fp8_packed(codes.y >> 16, packed_scale));
        } else {
            expanded = make_uint4(
                flash_fp4_four_to_fp8(codes.x, scale),
                flash_fp4_four_to_fp8(codes.x >> 16, scale),
                flash_fp4_four_to_fp8(codes.y, scale),
                flash_fp4_four_to_fp8(codes.y >> 16, scale));
        }
    }
    *reinterpret_cast<uint4*>(output) = expanded;
}
"""

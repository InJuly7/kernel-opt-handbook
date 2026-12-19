#include "benchmark.cuh"
#include <cuda_fp8.h>
#include <cstdint>
constexpr int Groups = 1 << 20, Threads = 256;

__device__ __forceinline__ float e2m1(unsigned nibble) {
  unsigned m = nibble & 7;
  float value = m < 4 ? 0.5f * m : (m < 6 ? float(m - 2) : float(2 * (m - 4)));
  return nibble & 8 ? -value : value;
}

__global__ void scalar_decode(const unsigned* packed, const unsigned char* shifts, uint2* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned data = packed[i];
  float scale = ldexpf(1.0f, int(shifts[i]) - 4);
  uint2 value = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    unsigned nibble = (data >> (j * 4)) & 15;
    unsigned byte = __nv_cvt_float_to_fp8(e2m1(nibble) * scale, __NV_SATFINITE, __NV_E4M3);
    if (j < 4) value.x |= byte << (8 * j);
    else value.y |= byte << (8 * (j - 4));
  }
  output[i] = value;
}

__global__ void lut_decode(const unsigned* packed, const unsigned char* shifts, uint2* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned bits = packed[i], step = shifts[i];
  // E2M1 magnitudes are representable in E4M3 for scale 2^[-4,4].
  // Byte tables for scale 2^-4, then change the exponent of nonzero entries.
  unsigned table03 = 0x1c181000u + step * 0x08080800u;
  unsigned table47 = 0x2c282420u + step * 0x08080808u;
  unsigned selectors = bits & 0x77777777u;
  uint2 magnitude;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(magnitude.x)
      : "r"(table03), "r"(table47), "r"(selectors));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(magnitude.y)
      : "r"(table03), "r"(table47), "r"(selectors >> 16));
  // Spread the sign bit of each FP4 nibble to its corresponding output byte.
  unsigned low_signs = ((bits & 0x00000008u) << 4) | ((bits & 0x00000080u) << 8)
                     | ((bits & 0x00000800u) << 12) | ((bits & 0x00008000u) << 16);
  unsigned high_signs = ((bits & 0x00080000u) >> 12) | ((bits & 0x00800000u) >> 8)
                      | ((bits & 0x08000000u) >> 4) | (bits & 0x80000000u);
  output[i] = make_uint2(magnitude.x | low_signs, magnitude.y | high_signs);
}

int main(int argc, char** argv) {
  std::vector<unsigned> packed(Groups), expected(Groups * 2, 0);
  std::vector<unsigned char> shifts(Groups);
  const float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  unsigned seed = 921;
  for (int i = 0; i < Groups; ++i) {
    seed = 1664525u * seed + 1013904223u;
    packed[i] = seed;
    shifts[i] = i % 9;
    for (int j = 0; j < 8; ++j) {
      unsigned nibble = (seed >> (j * 4)) & 15;
      float mag = std::ldexp(magnitudes[nibble & 7], int(shifts[i]) - 4);
      // Build exact E4M3 normal encodings independently, preserving signed zero.
      unsigned quant = 0;
      if (mag != 0) {
        int exponent;
        float frac = std::frexp(mag, &exponent) * 2 - 1;
        quant = ((exponent - 1 + 7) << 3) | unsigned(frac * 8);
      }
      quant |= (nibble & 8) << 4;
      expected[i * 2 + j / 4] |= quant << (8 * (j % 4));
    }
  }
  bench::DeviceBuffer<unsigned> input(packed), out(expected.size());
  bench::DeviceBuffer<unsigned char> ds(shifts);
  auto result = reinterpret_cast<uint2*>(out.data());
  bench::compare("packed-fp4-software-decode", bench::options(argc, argv),
      [&] { scalar_decode<<<Groups / Threads, Threads>>>(input.data(), ds.data(), result); },
      [&] { lut_decode<<<Groups / Threads, Threads>>>(input.data(), ds.data(), result); },
      out, expected);
}

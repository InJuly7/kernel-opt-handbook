#include "benchmark.cuh"
#include <curand_kernel.h>
constexpr int Workers = 1 << 15, Draws = 128, Threads = 128;

template <bool Vector>
__global__ void draw_uniform(float* output, unsigned long long seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, i, 0, &state);
  float sum = 0;
  if constexpr (Vector) {
#pragma unroll 1
    for (int j = 0; j < Draws / 4; ++j) {
      float4 v = curand_uniform4(&state);
      sum += v.x;
      sum += v.y;
      sum += v.z;
      sum += v.w;
    }
  } else {
#pragma unroll 1
    for (int j = 0; j < Draws; ++j) sum += curand_uniform(&state);
  }
  output[i] = sum;
}

// Independent host implementation of Random123 Philox4x32-10.
std::vector<float> reference(unsigned long long seed) {
  std::vector<float> expected(Workers);
  for (unsigned worker = 0; worker < Workers; ++worker) {
    for (unsigned draw = 0; draw < Draws / 4; ++draw) {
      uint32_t x = draw, y = 0, z = worker, w = 0;
      uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
      for (int round = 0; round < 10; ++round) {
        uint64_t a = uint64_t(x) * 0xd2511f53u, b = uint64_t(z) * 0xcd9e8d57u;
        uint32_t nx = uint32_t(b >> 32) ^ y ^ k0, nz = uint32_t(a >> 32) ^ w ^ k1;
        x = nx; y = uint32_t(b); z = nz; w = uint32_t(a);
        k0 += 0x9e3779b9u; k1 += 0xbb67ae85u;
      }
      uint32_t result[] = {x, y, z, w};
      for (int j = 0; j < 4; ++j)
        expected[worker] += std::fma(float(result[j]), 0x1p-32f, 0x1p-33f);
    }
  }
  return expected;
}

int main(int argc, char** argv) {
  constexpr unsigned long long Seed = 0x13245768aabbccddull;
  auto expected = reference(Seed);
  bench::DeviceBuffer<float> out(expected.size());
  bench::compare("vectorized-philox-rng", bench::options(argc, argv),
      [&] { draw_uniform<false><<<Workers / Threads, Threads>>>(out.data(), Seed); },
      [&] { draw_uniform<true><<<Workers / Threads, Threads>>>(out.data(), Seed); },
      out, expected, 1e-10, 1e-7);
}

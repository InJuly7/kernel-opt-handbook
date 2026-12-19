#include "benchmark.cuh"
#include <cstdint>
constexpr int Blocks = 512, Rounds = 128, Lanes = 32, Matrices = 4, Area = 64;

__host__ __device__ unsigned pack_value(unsigned seed, int matrix, int round) {
  unsigned lo = (seed + matrix * 19 + round * 3) & 65535u;
  unsigned hi = (seed * 3 + matrix * 41 + round * 7) & 65535u;
  return lo | (hi << 16);
}

template <bool Matrix>
__global__ void store_fragment(const unsigned* input, unsigned* output) {
  __shared__ __align__(128) uint16_t stage[Matrices * Area];
  int lane = threadIdx.x;
  unsigned seed = input[blockIdx.x * Lanes + lane];
  unsigned total = 0;
  for (int round = 0; round < Rounds; ++round) {
    unsigned v[4];
#pragma unroll
    for (int m = 0; m < Matrices; ++m) v[m] = pack_value(seed, m, round);
    if constexpr (Matrix) {
      // Each lane supplies the row address of one of four 8x8 matrices.
      // .trans places its two packed halves in different output rows.
      unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(stage + lane / 8 * Area + lane % 8 * 8));
      asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16.trans [%0], {%1,%2,%3,%4};"
                   :: "r"(address), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
    } else {
      int column = lane / 4, row = (lane % 4) * 2;
#pragma unroll
      for (int m = 0; m < Matrices; ++m) {
        stage[m * Area + row * 8 + column] = uint16_t(v[m]);
        stage[m * Area + (row + 1) * 8 + column] = uint16_t(v[m] >> 16);
      }
    }
    __syncwarp();
    // The coalesced consumers observe every element before shared reuse.
    auto read = reinterpret_cast<const uint4*>(stage)[lane];
    total += read.x ^ read.y ^ read.z ^ read.w;
    __syncwarp();
  }
  output[blockIdx.x * Lanes + lane] = total;
}

int main(int argc, char** argv) {
  std::vector<unsigned> input(Blocks * Lanes), expected(input.size());
  for (size_t i = 0; i < input.size(); ++i) input[i] = unsigned(i * 19 + 11);
  for (int block = 0; block < Blocks; ++block) for (int round = 0; round < Rounds; ++round) {
    uint16_t stage[Matrices * Area];
    for (int m = 0; m < Matrices; ++m) for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c) {
      unsigned value = pack_value(input[block * Lanes + c * 4 + r / 2], m, round);
      stage[m * Area + r * 8 + c] = (r & 1) ? uint16_t(value >> 16) : uint16_t(value);
    }
    for (int lane = 0; lane < Lanes; ++lane) {
      unsigned result = 0;
      for (int j = 0; j < 4; ++j)
        result ^= unsigned(stage[lane * 8 + j * 2]) | (unsigned(stage[lane * 8 + j * 2 + 1]) << 16);
      expected[block * Lanes + lane] += result;
    }
  }
  bench::DeviceBuffer<unsigned> data(input), out(expected.size());
  bench::compare("matrix-fragment-store", bench::options(argc, argv),
      [&] { store_fragment<false><<<Blocks, Lanes>>>(data.data(), out.data()); },
      [&] { store_fragment<true><<<Blocks, Lanes>>>(data.data(), out.data()); },
      out, expected);
}

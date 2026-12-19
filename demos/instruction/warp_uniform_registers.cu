#include "benchmark.cuh"
constexpr int Blocks = 624, Threads = 128, Rounds = 256;

template <bool Uniform>
__global__ void address_work(const unsigned* seeds, const unsigned* data, unsigned* output) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned common = seeds[tid / 32];
  if constexpr (Uniform) common = __shfl_sync(0xffffffffu, common, 0);
  unsigned varying = data[tid];
#pragma unroll 1
  for (int i = 0; i < Rounds; ++i) {
    // Separate warp-invariant and lane-specific arithmetic. A broadcast can
    // allow the compiler to keep the former in the uniform register/ALU path.
    common = common * 1664525u + 1013904223u;
    varying = varying * 22695477u + 1u;
  }
  output[tid] = common ^ varying;
}

int main(int argc, char** argv) {
  constexpr int Count = Blocks * Threads;
  std::vector<unsigned> seeds(Count / 32), data(Count), expected(Count);
  for (size_t i = 0; i < seeds.size(); ++i) seeds[i] = unsigned(i) * 733u + 117u;
  for (int i = 0; i < Count; ++i) {
    data[i] = unsigned(i) * 13u + 17u;
    unsigned common = seeds[i / 32], varying = data[i];
    for (int r = 0; r < Rounds; ++r) {
      common = common * 1664525u + 1013904223u;
      varying = varying * 22695477u + 1u;
    }
    expected[i] = common ^ varying;
  }
  bench::DeviceBuffer<unsigned> ds(seeds), input(data), out(Count);
  bench::compare("warp-uniform-registers", bench::options(argc, argv),
      [&] { address_work<false><<<Blocks, Threads>>>(ds.data(), input.data(), out.data()); },
      [&] { address_work<true><<<Blocks, Threads>>>(ds.data(), input.data(), out.data()); },
      out, expected);
}

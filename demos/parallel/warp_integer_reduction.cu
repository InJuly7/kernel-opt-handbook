#include "benchmark.cuh"
constexpr int Warps = 1024, Steps = 256, Threads = 128;

template <bool Native>
__global__ void reduce(const int* input, int* output) {
  int warp = (blockIdx.x * Threads + threadIdx.x) / 32, lane = threadIdx.x & 31;
  int total = 0, key = input[warp * 32 + lane];
  // Repeated boundary-count reductions; the previous count determines the
  // next local statistic, so a chain cannot be optimized into a single sum.
  for (int step = 0; step < Steps; ++step) {
    key = (key + ((total ^ (lane * 13 + step)) & 31)) & 127;
    int value = key;
    if constexpr (Native) {
      value = __reduce_add_sync(0xffffffffu, value);
    } else {
#pragma unroll
      for (int mask = 16; mask; mask /= 2) value += __shfl_xor_sync(0xffffffffu, value, mask);
    }
    total = (total + value) & 0xffff;
  }
  if (lane == 0) output[warp] = total;
}

int main(int argc, char** argv) {
  std::vector<int> input(Warps * 32), expected(Warps);
  for (int warp = 0; warp < Warps; ++warp) {
    int keys[32];
    for (int lane = 0; lane < 32; ++lane)
      keys[lane] = input[warp * 32 + lane] = (warp * 3 + lane * 11) % 19;
    for (int step = 0; step < Steps; ++step) {
      int sum = 0;
      for (int lane = 0; lane < 32; ++lane) {
        keys[lane] = (keys[lane] + ((expected[warp] ^ (lane * 13 + step)) & 31)) & 127;
        sum += keys[lane];
      }
      expected[warp] = (expected[warp] + sum) & 0xffff;
    }
  }
  bench::DeviceBuffer<int> data(input), out(Warps);
  bench::compare("warp-integer-reduction", bench::options(argc, argv),
      [&] { reduce<false><<<Warps * 32 / Threads, Threads>>>(data.data(), out.data()); },
      [&] { reduce<true><<<Warps * 32 / Threads, Threads>>>(data.data(), out.data()); },
      out, expected);
}

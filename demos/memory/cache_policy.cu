#include "benchmark.cuh"
#include <cstdint>
constexpr int Blocks = 132, Threads = 128, Steps = 257;

// Dependent lookup chain. The next address is a result of the previous load,
// so warp scheduling cannot hide all lookup latency. The footprint is CTA-local.
template <bool CacheL1>
__global__ void lookup(const uint32_t* table, uint32_t* output) {
  uint32_t i = blockIdx.x * Threads + threadIdx.x, next = i;
#pragma unroll 1
  for (int step = 0; step < Steps; ++step) {
    uint32_t value;
    if constexpr (CacheL1) asm volatile("ld.global.ca.u32 %0,[%1];" : "=r"(value) : "l"(table + next) : "memory");
    else asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(value) : "l"(table + next) : "memory");
    next = value;
  }
  output[i] = next;
}

int main(int argc, char** argv) {
  std::vector<uint32_t> host(Blocks * Threads), expected(host.size());
  for (uint32_t i = 0; i < host.size(); ++i)
    host[i] = (i & ~(Threads - 1)) + ((i + 17) & (Threads - 1));
  for (uint32_t i = 0; i < host.size(); ++i) {
    uint32_t next = i;
    for (int j = 0; j < Steps; ++j) next = host[next];
    expected[i] = next;
  }
  bench::DeviceBuffer<uint32_t> input(host), output(host.size());
  bench::compare("cache-policy", bench::options(argc, argv),
      [&] { lookup<false><<<Blocks, Threads>>>(input.data(), output.data()); },
      [&] { lookup<true><<<Blocks, Threads>>>(input.data(), output.data()); }, output, expected);
}

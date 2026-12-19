#include "benchmark.cuh"
#include <cstdint>
constexpr int N = 1 << 22, Threads = 256;

__global__ void baseline(const uint16_t* input, uint16_t* output) {
  int base = 8 * (blockIdx.x * blockDim.x + threadIdx.x);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint16_t v;
    asm volatile("ld.global.u16 %0,[%1];" : "=h"(v) : "l"(input + base + j) : "memory");
    asm volatile("st.global.u16 [%0],%1;" :: "l"(output + base + j), "h"(v) : "memory");
  }
}
__global__ void optimized(const uint4* input, uint4* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = input[i];
}

int main(int argc, char** argv) {
  std::vector<uint16_t> host(N);
  for (int i = 0; i < N; ++i) host[i] = uint16_t(i * 19 + 13);
  bench::DeviceBuffer<uint16_t> input(host), output(N);
  bench::compare("packed-load-store", bench::options(argc, argv),
      [&] { baseline<<<N / 8 / Threads, Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<N / 8 / Threads, Threads>>>(reinterpret_cast<const uint4*>(input.data()), reinterpret_cast<uint4*>(output.data())); }, output, host);
}

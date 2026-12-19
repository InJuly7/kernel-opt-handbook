#include "benchmark.cuh"
#include <cstdint>
constexpr int N = 1 << 22, Threads = 256;

__global__ void baseline(const int* input, int16_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  output[i] = int16_t(max(-32768, min(32767, input[i])));
}
__global__ void optimized(const int2* input, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int2 x = input[i];
  uint32_t value;
  asm volatile("cvt.pack.sat.s16.s32 %0,%1,%2;" : "=r"(value) : "r"(x.y), "r"(x.x));
  output[i] = value;
}

int main(int argc, char** argv) {
  std::vector<int> host(N);
  std::vector<int16_t> expected(N);
  for (int i = 0; i < N; ++i) {
    host[i] = (i * 19 % 131071) - 65536;
    expected[i] = int16_t(std::clamp(host[i], -32768, 32767));
  }
  bench::DeviceBuffer<int> input(host);
  bench::DeviceBuffer<int16_t> output(N);
  bench::compare("packed-int-convert", bench::options(argc, argv),
      [&] { baseline<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<N / 2 / Threads, Threads>>>(reinterpret_cast<const int2*>(input.data()), reinterpret_cast<uint32_t*>(output.data())); }, output, expected);
}

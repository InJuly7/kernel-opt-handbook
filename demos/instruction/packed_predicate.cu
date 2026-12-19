#include "benchmark.cuh"
#include <cstdint>
constexpr int N = 1 << 23, Threads = 256;

__global__ void baseline(const float* input, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (input[i] > 0) atomicOr(output + i / 32, 1u << (i & 31));
}
__global__ void optimized(const float* input, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t mask = __ballot_sync(0xffffffff, input[i] > 0);
  if ((i & 31) == 0) output[i / 32] = mask;
}

int main(int argc, char** argv) {
  auto host = bench::input(N);
  std::vector<uint32_t> expected(N / 32, 0);
  for (int i = 0; i < N; ++i) if (host[i] > 0) expected[i / 32] |= 1u << (i & 31);
  bench::DeviceBuffer<float> input(host);
  bench::DeviceBuffer<uint32_t> output(N / 32);
  bench::compare("packed-predicate", bench::options(argc, argv),
      [&] { output.clear(); baseline<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { output.clear(); optimized<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&](const char* variant) { bench::verify(output.download(), expected, variant); });
}

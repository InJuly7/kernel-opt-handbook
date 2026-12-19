#include "packed_math.cuh"
constexpr int N = 1 << 22, Threads = 256;

__global__ void baseline(const float* input, uint16_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  uint16_t value;
  asm volatile("cvt.rn." PACK_SUFFIX ".f32 %0,%1;" : "=h"(value) : "f"(input[i]));
  output[i] = value;
}
__global__ void optimized(const float2* input, uint32_t* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float2 x = input[i];
  uint32_t value;
  asm volatile("cvt.rn." PACK_PAIR_SUFFIX ".f32 %0,%1,%2;" : "=r"(value) : "f"(x.y), "f"(x.x));
  output[i] = value;
}

int main(int argc, char** argv) {
  auto host = bench::input(N);
  std::vector<uint16_t> expected(N);
  for (int i = 0; i < N; ++i) expected[i] = packed_math::encode(host[i] + (i % 31) * 0.000123f);
  for (int i = 0; i < N; ++i) host[i] += (i % 31) * 0.000123f;
  bench::DeviceBuffer<float> input(host);
  bench::DeviceBuffer<uint16_t> output(N);
  const char* id = PACK_BF16 ? "packed-fp-convert-bf16" : "packed-fp-convert";
  bench::compare(id, bench::options(argc, argv),
      [&] { baseline<<<N / Threads, Threads>>>(input.data(), output.data()); },
      [&] { optimized<<<N / 2 / Threads, Threads>>>(reinterpret_cast<const float2*>(input.data()), reinterpret_cast<uint32_t*>(output.data())); }, output, expected);
}
